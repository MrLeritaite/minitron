from typing import Literal

import torch.distributed as dist
import torch.nn as nn

from minitron.comm import ring_all_reduce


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
                ring_all_reduce(param.grad)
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
