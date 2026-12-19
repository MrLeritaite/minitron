from contextlib import contextmanager
from typing import Literal

import torch
import torch.distributed as dist
import torch.nn as nn

from minitron import comm


class NaiveDDP(nn.Module):
    def __init__(self, model, allreduce: Literal["torch", "ring"] = "torch"):
        super().__init__()
        for param in model.parameters():
            dist.broadcast(param.data, src=0)
        self.allreduce = allreduce
        self.model = model

    def forward(self, *args, **kwargs):
        output = self.model(*args, **kwargs)
        return output

    def all_reduce_grads(self):
        world_size = dist.get_world_size()
        for param in self.model.parameters():
            if self.allreduce == "torch":
                dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            else:
                comm.ring_all_reduce(param.grad)
            param.grad /= world_size


class OverlapDDP(nn.Module):
    def __init__(self, model) -> None:
        super().__init__()

        for param in model.parameters():
            dist.broadcast(param.data, src=0)
            if param.requires_grad is True:
                param.register_post_accumulate_grad_hook(self.hook)

        self.model = model
        self.world_size = dist.get_world_size()
        self._handles = []
        self._names = {id(p): n for n, p in model.named_parameters()}
        self.last_hook_order: list[str] = []

    def forward(self, *args, **kwargs):
        output = self.model(*args, **kwargs)
        return output

    def hook(self, p):
        handle = dist.all_reduce(p.grad, async_op=True)
        self._handles.append((handle, p))

    def finish_grad_sync(self):
        if not self._handles:
            raise RuntimeError("The handles can't be empty")
        self.last_hook_order = [self._names[id(p)] for _, p in self._handles]
        for handle, p in self._handles:
            handle.wait()
            p.grad /= self.world_size
        self._handles.clear()


class BucketDDP(nn.Module):
    def __init__(self, model, bucket_cap_mb: float = 1.0) -> None:
        super().__init__()

        trainable = []
        for param in model.parameters():
            dist.broadcast(param.data, src=0)
            if param.requires_grad is True:
                param.register_post_accumulate_grad_hook(self.hook)
                trainable.append(param)

        cap_bytes = bucket_cap_mb * 2**20
        self._buckets = [[]]
        bucket_bytes = 0
        for param in reversed(trainable):
            param_bytes = param.numel() * param.element_size()
            if self._buckets[-1] and bucket_bytes + param_bytes > cap_bytes:
                self._buckets.append([])
                bucket_bytes = 0
            self._buckets[-1].append(param)
            bucket_bytes += param_bytes
        if not trainable:
            self._buckets = []

        self.grad_buffers = []
        self._views = {}
        self._bucket_of = {}
        for i, bucket in enumerate(self._buckets):
            buffer = torch.zeros(
                sum(p.numel() for p in bucket),
                dtype=bucket[0].dtype,
                device=bucket[0].device,
            )
            offset = 0
            for param in bucket:
                view = buffer[offset : offset + param.numel()].view_as(param)
                param.grad = view
                self._views[id(param)] = view
                self._bucket_of[id(param)] = i
                offset += param.numel()
            self.grad_buffers.append(buffer)

        self.model = model
        self.world_size = dist.get_world_size()
        self.n_buckets = len(self._buckets)
        self._pending = [len(bucket) for bucket in self._buckets]
        self._sync = True
        self._handles = []
        self._names = {id(p): n for n, p in model.named_parameters()}

    def forward(self, *args, **kwargs):
        output = self.model(*args, **kwargs)
        return output

    def hook(self, p):
        if p.grad is None or p.grad.data_ptr() != self._views[id(p)].data_ptr():
            raise RuntimeError(
                f"{self._names[id(p)]}.grad is not a view into its bucket anymore"
            )
        if not self._sync:
            return
        i = self._bucket_of[id(p)]
        self._pending[i] -= 1
        if self._pending[i] == 0:
            handle = dist.all_reduce(self.grad_buffers[i], async_op=True)
            self._handles.append((handle, i))

    def finish_grad_sync(self):
        if not self._handles:
            raise RuntimeError("The handles can't be empty")
        if any(n != 0 for n in self._pending):
            raise RuntimeError("Some buckets never became ready")
        for handle, i in self._handles:
            handle.wait()
            self.grad_buffers[i] /= self.world_size
        self._handles.clear()
        self._pending = [len(bucket) for bucket in self._buckets]

    @contextmanager
    def no_sync(self):
        # grads keep accumulating into the buffers, but no all-reduce is launched
        self._sync = False
        try:
            yield
        finally:
            self._sync = True

    def zero_grad(self):
        for buffer in self.grad_buffers:
            buffer.zero_()
        for bucket in self._buckets:
            for param in bucket:
                param.grad = self._views[id(param)]
