import math
from contextlib import contextmanager
from functools import partial

import torch
import torch.distributed as dist
import torch.nn as nn

from minitron import comm
from minitron.mixed_precision import cast_params


def _dist_info(group):
    if dist.is_initialized():
        return dist.get_rank(group), dist.get_world_size(group)
    return 0, 1


class FlatAdamW:
    def __init__(self, param: torch.Tensor, betas=(0.9, 0.999), eps=1e-8) -> None:
        self.param = param
        self.betas = betas
        self.eps = eps
        self.exp_avg = torch.zeros_like(param)
        self.exp_avg_sq = torch.zeros_like(param)
        self.t = 0

    @torch.no_grad()
    def step(self, grad: torch.Tensor, lr, weight_decay) -> None:
        beta1, beta2 = self.betas
        self.t += 1
        self.param.mul_(1 - lr * weight_decay)
        self.exp_avg.lerp_(grad, 1 - beta1)
        self.exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        bias_correction1 = 1 - beta1**self.t
        bias_correction2_sqrt = math.sqrt(1 - beta2**self.t)
        denom = (self.exp_avg_sq.sqrt() / bias_correction2_sqrt).add_(self.eps)
        self.param.sub_((lr / bias_correction1) * self.exp_avg / denom)

    def numel(self) -> int:
        return self.exp_avg.numel() + self.exp_avg_sq.numel()


def default_units(model: nn.Module) -> list[list[nn.Module]]:
    """ZeRO-3 units. GPT: [wte], one per Block, [ln_f, lm_head]. Anything else: one unit."""
    t = getattr(model, "transformer", None)
    if t is not None and hasattr(t, "h") and hasattr(model, "lm_head"):
        return [[t.wte], *[[b] for b in t.h], [t.ln_f, model.lm_head]]
    return [[model]]


class _Unit:
    """One ZeRO-3 unit: its params live as views into one padded flat buffer `full`.

    Between uses `full` has a 0-byte storage (only `shard`, my 1/N slice, exists). The
    params keep pointing at that storage, and so do the tensors autograd saved for backward:
    re-gathering into the *same* storage brings all of them back at once.
    """

    def __init__(self, name: str, modules: list[nn.Module]) -> None:
        self.name = name
        self.modules = modules
        self.params: list[nn.Parameter] = []  # the params this unit owns (shards + grads)
        self.deps: list["_Unit"] = []  # units whose params my modules also use (tied weights)
        self.refs = 0
        self.handle = None  # in-flight async (prefetch) all-gather
        self.in_backward = False
        self.grad_shard: torch.Tensor | None = None

    def layout(self, world_size: int) -> None:
        self.offsets, o = [], 0
        for p in self.params:
            self.offsets.append(o)
            o += p.numel()
        self.numel = o
        self.shard_size = math.ceil(o / world_size)
        self.padded = self.shard_size * world_size
        self.pending = len(self.params)

    def flat(self, tensors, dtype) -> torch.Tensor:
        out = torch.zeros(self.padded, dtype=dtype, device=self.params[0].device)
        for t, o in zip(tensors, self.offsets):
            out[o : o + t.numel()] = t.reshape(-1)
        return out

    def shard_params(self, rank: int) -> None:
        # after the dtype cast: `full` (and the shard) are in the params' dtype
        full = self.flat([p.detach() for p in self.params], self.params[0].dtype)
        self.shard = full[rank * self.shard_size : (rank + 1) * self.shard_size].clone()
        for p, o in zip(self.params, self.offsets):
            p.data = full[o : o + p.numel()].view_as(p)
        self.full = full
        self.free()

    @property
    def materialized(self) -> bool:
        return self.full.untyped_storage().nbytes() > 0

    def _alloc(self) -> None:
        self.full.untyped_storage().resize_(self.padded * self.full.element_size())

    @torch.no_grad()
    def gather(self, world_size: int) -> None:
        self._alloc()
        if world_size > 1:
            comm.ring_all_gather(self.shard, out=self.full)
        else:
            self.full.copy_(self.shard)

    @torch.no_grad()
    def gather_async(self, world_size: int, group=None) -> None:
        self._alloc()
        if world_size > 1:
            self.handle = dist.all_gather_into_tensor(
                self.full, self.shard, group=group, async_op=True
            )
        else:
            self.full.copy_(self.shard)

    def wait(self) -> None:
        if self.handle is not None:
            self.handle.wait()
            self.handle = None

    def free(self) -> None:
        self.full.untyped_storage().resize_(0)


class ZeroOptimizer:
    def __init__(
        self,
        model: nn.Module,
        param_groups: list[dict] | None = None,
        stage: int = 1,
        dp_group=None,
        dtype: torch.dtype | None = None,
        grad_clip: float | None = None,
        lr: float = 1e-3,
        betas=(0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        bucket_cap_mb: float = 1.0,
        units: list[list[nn.Module]] | None = None,
        prefetch: bool = False,
    ) -> None:

        cap_bytes = bucket_cap_mb * 2**20
        if stage not in [1, 2, 3]:
            raise ValueError(f"ZeRO stage must be 1, 2 or 3, got {stage}")
        if param_groups is None:
            param_groups = [
                {"params": [p for p in model.parameters() if p.requires_grad]}
            ]
        self.group = dp_group
        self.rank, self.world_size = _dist_info(dp_group)
        if self.world_size > 1:
            src = dist.get_global_rank(dp_group, 0) if dp_group is not None else 0
            for p in model.parameters():
                dist.broadcast(p.data, src=src, group=dp_group)
        self.param_groups = []
        self._params: list[nn.Parameter] = []
        self._offsets: list[int] = []
        group_of_elem = []
        group_of_param = {}
        seen = set()
        offset = 0
        for gi, group in enumerate(param_groups):
            g = {k: v for k, v in group.items() if k != "params"}
            g.setdefault("lr", lr)
            g.setdefault("weight_decay", weight_decay)
            g["params"] = []
            for p in group["params"]:
                if id(p) in seen or not p.requires_grad:
                    continue
                seen.add(id(p))
                group_of_param[id(p)] = gi
                g["params"].append(p)
                self._params.append(p)
                self._offsets.append(offset)
                group_of_elem.append(torch.full((p.numel(),), gi, dtype=torch.long))
                offset += p.numel()
            self.param_groups.append(g)
        self.numel = offset

        self.stage = stage
        self.model = model
        self.grad_clip = grad_clip
        if stage == 3:
            self._init_stage3(model, units, group_of_param, dtype, betas, eps, prefetch)
            return
        self._sync = True
        self._buckets = []
        self._bucket_of = {}
        if stage == 2:
            self._buckets = [[]]
            bucket_bytes = 0
            for param in reversed(list(model.parameters())):
                if id(param) not in seen:
                    continue
                param_bytes = param.numel() * param.element_size()
                if self._buckets[-1] and bucket_bytes + param_bytes > cap_bytes:
                    self._buckets.append([])
                    bucket_bytes = 0
                self._buckets[-1].append(param)
                bucket_bytes += param_bytes
            if not self._params:
                self._buckets = []

            for i, bucket in enumerate(self._buckets):
                for param in bucket:
                    self._bucket_of[id(param)] = i
                    param.register_post_accumulate_grad_hook(self.hook)
        self.n_buckets = len(self._buckets)
        self._pending = [len(bucket) for bucket in self._buckets]
        self._grad_chunks = [None] * self.n_buckets

        self.shard_size = math.ceil(self.numel / self.world_size) if self.numel else 0
        self.padded_numel = self.shard_size * self.world_size
        self.shard_start = self.rank * self.shard_size
        self.shard_end = self.shard_start + self.shard_size

        device = self._params[0].device if self._params else torch.device("cpu")
        flat = torch.zeros(self.padded_numel, dtype=torch.float32, device=device)
        for p, o in zip(self._params, self._offsets):
            flat[o : o + p.numel()] = p.detach().reshape(-1).float()
        groups = (
            torch.cat(group_of_elem)
            if group_of_elem
            else torch.zeros(0, dtype=torch.long)
        )
        groups = torch.cat(
            [groups, torch.zeros(self.padded_numel - self.numel, dtype=torch.long)]
        )

        if stage == 2:
            # master = my piece of every bucket, in bucket order: the same layout as
            # torch.cat(self._grad_chunks), so element k of the master <-> element k of the grads.
            # _shard_group: which param group (lr / weight decay) each of those elements is in.
            pieces, group_pieces = [], []
            self._piece_sizes = []
            for bucket in self._buckets:
                flat_bucket = torch.cat(
                    [q.detach().reshape(-1).float() for q in bucket]
                )
                group_bucket = torch.cat(
                    [torch.full((q.numel(),), group_of_param[id(q)], dtype=torch.long)
                     for q in bucket]
                )
                mine = torch.tensor_split(flat_bucket, self.world_size)[self.rank]
                pieces.append(mine)
                group_pieces.append(torch.tensor_split(group_bucket, self.world_size)[self.rank])
                self._piece_sizes.append(mine.numel())
            if pieces:
                self.master = torch.cat(pieces).clone()
                self._shard_group = torch.cat(group_pieces).to(device)
            else:
                self.master = torch.zeros(0, dtype=torch.float32, device=device)
                self._shard_group = torch.zeros(0, dtype=torch.long, device=device)
        else:
            self.master = flat[self.shard_start : self.shard_end].clone()
            self._shard_group = groups[self.shard_start : self.shard_end].to(device)
        del flat
        self.adam = FlatAdamW(self.master, betas=betas, eps=eps)

        if dtype is not None:
            cast_params(model, dtype)

    # ------------------------------------------------------------------ ZeRO-3
    def _init_stage3(self, model, units, group_of_param, dtype, betas, eps, prefetch):
        if units is None:
            units = default_units(model)
        names = {id(m): n or "model" for n, m in model.named_modules()}
        trainable = {id(p) for p in self._params}
        self._owner: dict[int, _Unit] = {}
        self.units: list[_Unit] = []
        for modules in units:
            u = _Unit("+".join(names.get(id(m), "?") for m in modules), modules)
            for m in modules:
                for p in m.parameters():
                    if id(p) not in trainable:
                        continue
                    owner = self._owner.get(id(p))
                    if owner is None:
                        self._owner[id(p)] = u
                        u.params.append(p)
                    elif owner is not u and owner not in u.deps:
                        u.deps.append(owner)  # tied weight: gathered by its owner unit
            if not u.params:
                raise ValueError(f"ZeRO-3 unit {u.name} owns no trainable params")
            u.layout(self.world_size)
            self.units.append(u)
        missing = [p for p in self._params if id(p) not in self._owner]
        if missing:
            raise ValueError(f"{len(missing)} trainable params are in no ZeRO-3 unit")

        # fp32 masters (my slice of every unit, in unit order) BEFORE the bf16 cast
        masters, groups = [], []
        lo, hi = self.rank, self.rank + 1
        for u in self.units:
            s = slice(lo * u.shard_size, hi * u.shard_size)
            masters.append(u.flat([p.detach().float() for p in u.params], torch.float32)[s])
            g = [torch.full((p.numel(),), group_of_param[id(p)], dtype=torch.long)
                 for p in u.params]
            groups.append(u.flat(g, torch.long)[s])
        self.master = torch.cat(masters).clone()
        self._shard_group = torch.cat(groups)
        self.adam = FlatAdamW(self.master, betas=betas, eps=eps)

        if dtype is not None:
            cast_params(model, dtype)
        for u in self.units:
            u.shard_params(self.rank)

        self.prefetch = prefetch
        self.trace: list[tuple[str, str, int]] = []  # (event, unit, full numel alive)
        self.n_buckets = 0
        self._grad_chunks = []
        for i, u in enumerate(self.units):
            u.modules[0].register_forward_pre_hook(partial(self._pre_forward, i))
            u.modules[-1].register_forward_hook(partial(self._post_forward, i))
            u.modules[-1].register_full_backward_pre_hook(partial(self._pre_backward, i))
            for p in u.params:
                p.register_post_accumulate_grad_hook(self._grad_ready)

    def live_numel(self) -> int:
        """Elements of full (gathered) unit buffers that currently have storage."""
        return sum(u.padded for u in self.units if u.materialized)

    def shards_numel(self) -> int:
        return sum(u.shard_size for u in self.units)

    def _log(self, event, u):
        self.trace.append((event, u.name, self.live_numel()))

    def _acquire(self, u: _Unit) -> None:
        for x in (u, *u.deps):
            x.refs += 1
            if x.refs == 1:
                if x.handle is not None:
                    x.wait()  # prefetched: the gather is already in flight
                elif not x.materialized:
                    x.gather(self.world_size)
                    self._log("gather", x)

    def _release(self, u: _Unit) -> None:
        for x in (u, *u.deps):
            x.refs -= 1
            if x.refs == 0:
                x.wait()
                x.free()
                self._log("free", x)

    def _prefetch(self, i: int) -> None:
        if not (self.prefetch and 0 <= i < len(self.units)):
            return
        u = self.units[i]
        if u.refs == 0 and u.handle is None and not u.materialized:
            u.gather_async(self.world_size, self.group)
            self._log("prefetch", u)

    def _pre_forward(self, i, module, args):
        self._acquire(self.units[i])
        self._prefetch(i + 1)

    def _post_forward(self, i, module, args, output):
        self._release(self.units[i])

    def _pre_backward(self, i, module, grad_output):
        u = self.units[i]
        if not u.in_backward:
            u.in_backward = True
            self._acquire(u)
            self._prefetch(i - 1)

    def _grad_ready(self, p) -> None:
        u = self._owner[id(p)]
        u.pending -= 1
        if u.pending > 0:
            return
        # every param of the unit has its full grad: reduce-scatter, keep my slice, free
        flat = u.flat([q.grad for q in u.params], u.params[0].grad.dtype)
        for q in u.params:
            q.grad = None
        if self.world_size > 1:
            chunk = comm.ring_reduce_scatter(flat).clone()
        else:
            chunk = flat
        # grad accumulation: every micro-batch reduce-scatters, the shards add up
        u.grad_shard = chunk if u.grad_shard is None else u.grad_shard.add_(chunk)
        u.pending = len(u.params)
        if u.in_backward:
            u.in_backward = False
            self._release(u)

    def _finish_stage3(self) -> None:
        for u in self.units:
            if u.grad_shard is None or u.pending != len(u.params):
                raise RuntimeError(f"unit {u.name} never got all its grads")
            if u.refs or u.in_backward:
                raise RuntimeError(f"unit {u.name} still gathered after backward")
            u.grad_shard /= self.world_size

    @torch.no_grad()
    def _step_stage3(self) -> torch.Tensor:
        if any(u.grad_shard is None for u in self.units):
            raise RuntimeError("step() before backward + finish_grad_sync()")
        shard_grad = torch.cat([u.grad_shard.float() for u in self.units])
        sq = shard_grad.pow(2).sum()
        if self.world_size > 1:
            dist.all_reduce(sq, group=self.group)
        grad_norm = sq.sqrt()
        if self.grad_clip is not None:
            shard_grad.mul_(torch.clamp(self.grad_clip / (grad_norm + 1e-6), max=1.0))
        self.adam.step(
            shard_grad, self._per_element("lr"), self._per_element("weight_decay")
        )
        # no all-gather here: the next forward gathers each unit when it needs it
        o = 0
        for u in self.units:
            u.shard.copy_(self.master[o : o + u.shard_size])
            o += u.shard_size
        return grad_norm

    @contextmanager
    def summon_full_params(self):
        """All units gathered inside the block (to read or compare the full params)."""
        if self.stage != 3:
            yield
            return
        for u in self.units:
            self._acquire(u)
        try:
            yield
        finally:
            for u in self.units:
                self._release(u)

    @torch.no_grad()
    def full_grads(self) -> dict[int, torch.Tensor]:
        """id(param) -> full averaged grad, re-gathered from the shards (stage 2/3, after
        finish_grad_sync). For checks only: it all-gathers every grad."""
        out = {}
        if self.stage == 3:
            for u in self.units:
                full = torch.empty(u.padded, dtype=u.grad_shard.dtype, device=u.grad_shard.device)
                if self.world_size > 1:
                    comm.ring_all_gather(u.grad_shard, out=full)
                else:
                    full.copy_(u.grad_shard)
                for p, o in zip(u.params, u.offsets):
                    out[id(p)] = full[o : o + p.numel()].view(p.shape).clone()
        elif self.stage == 2:
            for bucket, chunk in zip(self._buckets, self._grad_chunks):
                full = torch.empty(sum(q.numel() for q in bucket), dtype=chunk.dtype,
                                   device=chunk.device)
                if self.world_size > 1:
                    comm.ring_all_gather(chunk, out=full)
                else:
                    full.copy_(chunk)
                o = 0
                for q in bucket:
                    out[id(q)] = full[o : o + q.numel()].view(q.shape).clone()
                    o += q.numel()
        else:
            for p in self._params:
                if p.grad is not None:
                    out[id(p)] = p.grad.detach().clone()
        return out

    def _per_element(self, key: str):
        values = [g[key] for g in self.param_groups]
        if all(v == values[0] for v in values):
            return values[0]
        table = torch.tensor(values, dtype=torch.float32, device=self.master.device)
        return table[self._shard_group]

    def _overlaps(self):
        for p, o in zip(self._params, self._offsets):
            lo, hi = max(o, self.shard_start), min(o + p.numel(), self.shard_end)
            if lo < hi:
                yield p, slice(lo - o, hi - o), slice(
                    lo - self.shard_start, hi - self.shard_start
                )

    def state_numel(self) -> int:
        return self.master.numel() + self.adam.numel()

    def state_dict(self):
        return {
            "t": self.adam.t,
            "master": self.master,
            "exp_avg": self.adam.exp_avg,
            "exp_avg_sq": self.adam.exp_avg_sq,
        }

    def hook(self, p):
        if not self._sync:
            return  # inside no_sync(): grads keep accumulating in p.grad
        i = self._bucket_of[id(p)]
        self._pending[i] -= 1
        if self._pending[i] == 0:
            t = torch.cat(
                [q.grad.reshape(-1) if q.grad is not None
                 else torch.zeros(q.numel(), dtype=q.dtype, device=q.device)
                 for q in self._buckets[i]]
            )
            if self.world_size > 1:
                # .clone(): the returned chunk is a view, keeping it would keep all of t alive
                self._grad_chunks[i] = comm.ring_reduce_scatter(t).clone()
            else:
                self._grad_chunks[i] = t
            for q in self._buckets[i]:
                q.grad = None  # the full grads are gone, only my chunk is kept

    def finish_grad_sync(self):
        if self.stage == 3:
            return self._finish_stage3()
        if any(n != 0 for n in self._pending):
            raise RuntimeError("Some buckets never became ready")
        for chunk in self._grad_chunks:
            chunk /= self.world_size  # sum -> mean, like DDP
        self._pending = [len(bucket) for bucket in self._buckets]

    @contextmanager
    def no_sync(self):
        # grad accumulation: no reduce-scatter until the last micro-batch.
        # ZeRO-3 has no full grads to keep between micro-batches: it reduce-scatters every
        # micro-batch and sums the shards, so no_sync() changes nothing there.
        if self.stage == 3:
            yield
            return
        self._sync = False
        try:
            yield
        finally:
            self._sync = True

    def grad_shard_numel(self):
        if self.stage == 3:
            return sum(u.grad_shard.numel() for u in self.units if u.grad_shard is not None)
        return sum(c.numel() for c in self._grad_chunks if c is not None)

    @torch.no_grad()
    def _step_stage2(self) -> torch.Tensor:
        device = self.master.device
        if self._grad_chunks and all(c is not None for c in self._grad_chunks):
            shard_grad = torch.cat([c.float() for c in self._grad_chunks])
        else:
            raise RuntimeError("step() before finish_grad_sync(): no grad chunks")

        # global norm: each rank only has its shard, so sum the squares, not the norms
        sq = shard_grad.pow(2).sum()
        if self.world_size > 1:
            dist.all_reduce(sq, group=self.group)
        grad_norm = sq.sqrt()
        if self.grad_clip is not None:
            shard_grad.mul_(torch.clamp(self.grad_clip / (grad_norm + 1e-6), max=1.0))

        self.adam.step(
            shard_grad, self._per_element("lr"), self._per_element("weight_decay")
        )

        # every rank needs the full params again: all-gather each bucket from the pieces
        offset = 0
        for bucket, size in zip(self._buckets, self._piece_sizes):
            mine = self.master[offset : offset + size]
            offset += size
            flat_bucket = torch.empty(
                sum(q.numel() for q in bucket), dtype=torch.float32, device=device
            )
            if self.world_size > 1:
                comm.ring_all_gather(mine, out=flat_bucket)
            else:
                flat_bucket.copy_(mine)
            o = 0
            for q in bucket:
                q.copy_(flat_bucket[o : o + q.numel()].view_as(q))
                o += q.numel()
        return grad_norm

    @torch.no_grad()
    def step(self) -> torch.Tensor:
        if self.stage == 2:
            return self._step_stage2()
        if self.stage == 3:
            return self._step_stage3()
        grads = [p.grad for p in self._params if p.grad is not None]
        device = self.master.device
        if grads:
            grad_norm = torch.linalg.vector_norm(
                torch.stack([torch.linalg.vector_norm(g.float()) for g in grads])
            )
        else:
            grad_norm = torch.zeros((), device=device)
        coef = 1.0
        if self.grad_clip is not None:
            coef = torch.clamp(self.grad_clip / (grad_norm + 1e-6), max=1.0)

        shard_grad = torch.zeros(self.shard_size, dtype=torch.float32, device=device)
        for p, src, dst in self._overlaps():
            if p.grad is not None:
                shard_grad[dst] = p.grad.reshape(-1)[src].float()
        shard_grad.mul_(coef)

        self.adam.step(
            shard_grad, self._per_element("lr"), self._per_element("weight_decay")
        )
        full = torch.empty(self.padded_numel, dtype=torch.float32, device=device)
        if self.world_size > 1:
            outs = list(full.split(self.shard_size))
            dist.all_gather(outs, self.master, group=self.group)
        else:
            full.copy_(self.master)
        for p, o in zip(self._params, self._offsets):
            p.copy_(full[o : o + p.numel()].view_as(p))
        return grad_norm

    def zero_grad(self, set_to_none: bool = True) -> None:
        if self.stage == 3:
            for u in self.units:
                u.grad_shard = None
            return
        self._grad_chunks = [None] * self.n_buckets
        for p in self._params:
            if p.grad is None:
                continue
            if set_to_none:
                p.grad = None
            else:
                p.grad.zero_()
