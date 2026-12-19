import os
import socket
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

DTYPES = [(torch.float64, 1e-12), (torch.float32, 1e-5)]
SHAPE = (2, 3, 8)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init(rank, world_size, port):
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )


def _spawn(fn, world_size, *args):
    mp.spawn(fn, args=(world_size, _free_port(), *args), nprocs=world_size, join=True)


def _t(seed, shape, dtype):
    """Deterministic tensor any rank can rebuild locally (so references need no comm)."""
    g = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=g, dtype=torch.float64).to(dtype)


def _close(actual, expected, tol, what):
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol, msg=lambda m: f"{what}: {m}")


def _leaf(t):
    return t.clone().requires_grad_(True)


# ============================================================ f: copy_to_tp
def _copy_worker(rank, world_size, port):
    _init(rank, world_size, port)
    try:
        from minitron.tp import copy_to_tp

        for dtype, tol in DTYPES:
            x_val = _t(1, SHAPE, dtype)  # same input on every rank (it's the replicated activation)
            x = _leaf(x_val)
            y = copy_to_tp(x)
            assert y.requires_grad, "copy_to_tp output must be part of the graph"
            _close(y, x_val, tol, f"[{dtype}] copy_to_tp forward")
            _close(x.detach(), x_val, 0, f"[{dtype}] copy_to_tp mutated its input")

            grads = [_t(100 + r, SHAPE, dtype) for r in range(world_size)]
            y.backward(grads[rank])
            _close(x.grad, sum(grads), tol, f"[{dtype}] copy_to_tp backward (rank {rank})")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_copy_to_tp_forward_and_backward(world_size):
    _spawn(_copy_worker, world_size)


# ============================================================ g: reduce_from_tp
def _reduce_worker(rank, world_size, port):
    _init(rank, world_size, port)
    try:
        from minitron.tp import reduce_from_tp

        for dtype, tol in DTYPES:
            xs = [_t(200 + r, SHAPE, dtype) for r in range(world_size)]  # partial sums, differ per rank
            x = _leaf(xs[rank])
            y = reduce_from_tp(x)
            assert y.requires_grad, "reduce_from_tp output must be part of the graph"
            _close(y, sum(xs), tol, f"[{dtype}] reduce_from_tp forward (rank {rank})")
            _close(x.detach(), xs[rank], 0, f"[{dtype}] reduce_from_tp mutated its input")

            grads = [_t(300 + r, SHAPE, dtype) for r in range(world_size)]
            y.backward(grads[rank])
            _close(x.grad, grads[rank], tol, f"[{dtype}] reduce_from_tp backward (rank {rank})")

            # non-leaf input: the tensor handed to reduce_from_tp must survive untouched
            a = _leaf(xs[rank])
            h = a * 1.0
            h_before = h.detach().clone()
            reduce_from_tp(h)
            _close(h.detach(), h_before, 0, f"[{dtype}] reduce_from_tp mutated a non-leaf input")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_reduce_from_tp_forward_and_backward(world_size):
    _spawn(_reduce_worker, world_size)


# ============================================================ gather_from_tp
def _gather_worker(rank, world_size, port):
    _init(rank, world_size, port)
    try:
        from minitron.tp import gather_from_tp

        for dtype, tol in DTYPES:
            for dim in (-1, 0, 2):
                xs = [_t(400 + r, SHAPE, dtype) for r in range(world_size)]
                x = _leaf(xs[rank])
                y = gather_from_tp(x, dim=dim)
                assert y.requires_grad, "gather_from_tp output must be part of the graph"
                _close(y, torch.cat(xs, dim=dim), tol, f"[{dtype}] gather_from_tp(dim={dim}) forward")

                full_shape = list(SHAPE)
                full_shape[dim] *= world_size
                grads = [_t(500 + r, full_shape, dtype) for r in range(world_size)]
                y.backward(grads[rank])
                mine = grads[rank].chunk(world_size, dim=dim)[rank]
                _close(x.grad, mine, tol, f"[{dtype}] gather_from_tp(dim={dim}) backward (rank {rank})")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_gather_from_tp_forward_and_backward(world_size):
    _spawn(_gather_worker, world_size)


# ============================================================ scatter_to_tp
def _scatter_worker(rank, world_size, port):
    _init(rank, world_size, port)
    try:
        from minitron.tp import scatter_to_tp

        for dtype, tol in DTYPES:
            for dim in (-1, 0, 2):
                full_shape = list(SHAPE)
                full_shape[dim] *= world_size
                x_val = _t(600, full_shape, dtype)  # same full tensor on every rank
                x = _leaf(x_val)
                y = scatter_to_tp(x, dim=dim)
                assert y.requires_grad, "scatter_to_tp output must be part of the graph"
                assert y.shape[dim] == SHAPE[dim], f"scatter_to_tp(dim={dim}) shape {tuple(y.shape)}"
                mine = x_val.chunk(world_size, dim=dim)[rank]
                _close(y, mine, tol, f"[{dtype}] scatter_to_tp(dim={dim}) forward (rank {rank})")

                grads = [_t(700 + r, SHAPE, dtype) for r in range(world_size)]
                y.backward(grads[rank])
                _close(x.grad, torch.cat(grads, dim=dim), tol,
                       f"[{dtype}] scatter_to_tp(dim={dim}) backward (rank {rank})")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_scatter_to_tp_forward_and_backward(world_size):
    _spawn(_scatter_worker, world_size)


def _scatter_indivisible_worker(rank, world_size, port):
    _init(rank, world_size, port)
    try:
        from minitron.tp import scatter_to_tp

        x = torch.randn(2, 3, requires_grad=True)  # 3 is not divisible by 2 or 4
        with pytest.raises((ValueError, AssertionError)):
            scatter_to_tp(x, dim=-1)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_scatter_to_tp_rejects_indivisible_dim(world_size):
    _spawn(_scatter_indivisible_worker, world_size)


# ============================================================ round trips + f/g sandwich
def _roundtrip_worker(rank, world_size, port):
    _init(rank, world_size, port)
    try:
        from minitron.tp import gather_from_tp, scatter_to_tp

        for dtype, tol in DTYPES:
            full_shape = (2, 3, 8 * world_size)
            x_val = _t(800, full_shape, dtype)
            g_val = _t(801, full_shape, dtype)  # same upstream grad everywhere, as after a replicated op
            x = _leaf(x_val)
            y = gather_from_tp(scatter_to_tp(x))
            _close(y, x_val, tol, f"[{dtype}] gather(scatter(x)) != x")
            y.backward(g_val)
            _close(x.grad, g_val, tol, f"[{dtype}] gather(scatter(x)) grad != upstream grad")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_scatter_then_gather_is_identity(world_size):
    _spawn(_roundtrip_worker, world_size)


def _sandwich_worker(rank, world_size, port):
    """Column-shard then row-shard between f and g reproduces the unsharded two-matmul chain."""
    _init(rank, world_size, port)
    try:
        from minitron.tp import copy_to_tp, reduce_from_tp

        h, ffn = 6, 4 * world_size
        for dtype, tol in DTYPES:
            x_val = _t(900, (2, 3, h), dtype)
            A = _t(901, (h, ffn), dtype)
            B = _t(902, (ffn, h), dtype)
            g_val = _t(903, (2, 3, h), dtype)

            x_ref = _leaf(x_val)
            ((x_ref @ A) @ B).backward(g_val)

            A_r = _leaf(A.chunk(world_size, dim=1)[rank])
            B_r = _leaf(B.chunk(world_size, dim=0)[rank])
            x = _leaf(x_val)
            y = reduce_from_tp((copy_to_tp(x) @ A_r) @ B_r)
            _close(y, x_val @ A @ B, tol, f"[{dtype}] f/g sandwich forward")
            y.backward(g_val)
            _close(x.grad, x_ref.grad, tol, f"[{dtype}] f/g sandwich grad wrt input (rank {rank})")
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_f_and_g_around_column_then_row_matmuls(world_size):
    _spawn(_sandwich_worker, world_size)


# ============================================================ sub-groups (TP=2 inside a world of 4)
def _subgroup_worker(rank, world_size, port):
    _init(rank, world_size, port)
    try:
        from minitron.tp import copy_to_tp, gather_from_tp, reduce_from_tp, scatter_to_tp

        groups = [dist.new_group([0, 1]), dist.new_group([2, 3])]
        gid, tp_rank, tp = rank // 2, rank % 2, 2
        group = groups[gid]
        members = [2 * gid, 2 * gid + 1]
        dtype, tol = torch.float64, 1e-12

        # f
        x = _leaf(_t(1000 + gid, SHAPE, dtype))
        grads = {r: _t(1100 + r, SHAPE, dtype) for r in range(world_size)}
        copy_to_tp(x, group=group).backward(grads[rank])
        _close(x.grad, sum(grads[r] for r in members), tol, f"subgroup copy_to_tp backward (rank {rank})")

        # g
        xs = {r: _t(1200 + r, SHAPE, dtype) for r in range(world_size)}
        x = _leaf(xs[rank])
        y = reduce_from_tp(x, group=group)
        _close(y, sum(xs[r] for r in members), tol, f"subgroup reduce_from_tp forward (rank {rank})")

        # gather
        x = _leaf(xs[rank])
        y = gather_from_tp(x, dim=-1, group=group)
        _close(y, torch.cat([xs[r] for r in members], dim=-1), tol,
               f"subgroup gather_from_tp forward (rank {rank})")
        g_full = _t(1300 + rank, y.shape, dtype)
        y.backward(g_full)
        _close(x.grad, g_full.chunk(tp, dim=-1)[tp_rank], tol,
               f"subgroup gather_from_tp backward (rank {rank})")

        # scatter: must slice by rank *within the group*
        x_val = _t(1400 + gid, (2, 3, 8), dtype)
        x = _leaf(x_val)
        y = scatter_to_tp(x, dim=-1, group=group)
        _close(y, x_val.chunk(tp, dim=-1)[tp_rank], tol, f"subgroup scatter_to_tp forward (rank {rank})")
        gs = {r: _t(1500 + r, y.shape, dtype) for r in range(world_size)}
        y.backward(gs[rank])
        _close(x.grad, torch.cat([gs[r] for r in members], dim=-1), tol,
               f"subgroup scatter_to_tp backward (rank {rank})")
    finally:
        dist.destroy_process_group()


def test_ops_respect_tp_subgroup():
    _spawn(_subgroup_worker, 4)
