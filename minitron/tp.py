import torch
import torch.distributed as dist


def _info(group):
    """(my rank inside the TP group, TP size)"""
    if not dist.is_initialized():
        return 0, 1
    return dist.get_rank(group), dist.get_world_size(group)


# All three helpers return a new tensor: the collectives are in place, and autograd (or a
# sibling branch of the graph) may still hold the tensor we were given.
def _all_reduce(t, group):
    out = t.clone(memory_format=torch.contiguous_format)
    dist.all_reduce(out, group=group)
    return out


def _all_gather(t, dim, group):
    _, n = _info(group)
    t = t.contiguous()
    parts = [torch.empty_like(t) for _ in range(n)]
    dist.all_gather(parts, t, group=group)
    return torch.cat(parts, dim=dim)


def _my_slice(t, dim, group):
    rank, n = _info(group)
    if t.size(dim) % n != 0:
        raise ValueError(f"dim {dim} of size {t.size(dim)} is not divisible by tp={n}")
    return t.chunk(n, dim=dim)[rank].clone()


class _CopyToTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        ctx.group = group
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return _all_reduce(grad, ctx.group), None


class _ReduceFromTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, group):
        return _all_reduce(x, group)

    @staticmethod
    def backward(ctx, grad):
        return grad, None


class _GatherFromTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dim, group):
        ctx.dim, ctx.group = dim, group
        return _all_gather(x, dim, group)

    @staticmethod
    def backward(ctx, grad):
        return _my_slice(grad, ctx.dim, ctx.group), None, None


class _ScatterToTP(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, dim, group):
        ctx.dim, ctx.group = dim, group
        return _my_slice(x, dim, group)

    @staticmethod
    def backward(ctx, grad):
        return _all_gather(grad, ctx.dim, ctx.group), None, None


def copy_to_tp(x, group=None):
    """f: identity forward, all-reduce backward. Enters a TP region."""
    return x if _info(group)[1] == 1 else _CopyToTP.apply(x, group)


def reduce_from_tp(x, group=None):
    """g: all-reduce forward, identity backward. Leaves a TP region."""
    return x if _info(group)[1] == 1 else _ReduceFromTP.apply(x, group)


def gather_from_tp(x, dim=-1, group=None):
    """All-gather + cat along dim forward, take my slice backward."""
    return x if _info(group)[1] == 1 else _GatherFromTP.apply(x, dim, group)


def scatter_to_tp(x, dim=-1, group=None):
    """Take my slice along dim forward, all-gather + cat backward."""
    return x if _info(group)[1] == 1 else _ScatterToTP.apply(x, dim, group)
