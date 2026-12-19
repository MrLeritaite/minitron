import os
import socket
import sys

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

WORLD_SIZES = [1, 2, 3, 4]
FUNCS = ["ring_all_reduce", "naive_all_reduce"]

# (shape, dtype, kind) cases run inside every spawned group
#   kind "exact":  integers or dyadic floats -> must be bit-identical to dist.all_reduce
#   kind "close":  generic random floats     -> must be allclose
CASES = [
    ((16,), torch.float64, "exact"),     # divisible by 1, 2, 4
    ((12,), torch.float64, "exact"),     # divisible by 1, 2, 3, 4
    ((13,), torch.float64, "exact"),     # prime: never divisible
    ((1,), torch.float64, "exact"),      # fewer elements than ranks
    ((2,), torch.float64, "exact"),
    ((3, 5), torch.float64, "exact"),    # multi-dim
    ((4, 3, 7), torch.float64, "exact"),
    ((1000,), torch.float64, "exact"),
    ((1001,), torch.float32, "exact"),
    ((1001,), torch.int64, "exact"),
    ((257,), torch.int32, "exact"),
    ((1000,), torch.float64, "close"),
    ((1023,), torch.float32, "close"),
]

FORBIDDEN = [
    "all_reduce", "reduce", "broadcast", "reduce_scatter", "reduce_scatter_tensor",
    "all_gather", "all_gather_into_tensor", "all_to_all", "all_to_all_single",
    "gather", "scatter",
]


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _make_input(shape, dtype, kind, rank):
    g = torch.Generator().manual_seed(1234 + 17 * rank)
    if not dtype.is_floating_point:
        return torch.randint(-1000, 1000, shape, generator=g, dtype=dtype)
    if kind == "exact":
        # k / 1024 with |k| < 2^14: every partial sum of <= 4 of these is representable,
        # so the result is the same in any summation order
        k = torch.randint(-(2**14) + 1, 2**14, shape, generator=g, dtype=torch.int64)
        return (k.to(torch.float64) / 1024).to(dtype)
    return torch.randn(shape, generator=g, dtype=torch.float64).to(dtype)


class _NoCollectives:
    """Within this block, built-in collectives raise (point-to-point still works)."""

    def __enter__(self):
        self.saved = {}
        for name in FORBIDDEN:
            if hasattr(dist, name):
                self.saved[name] = getattr(dist, name)

                def boom(*a, _n=name, **k):
                    raise AssertionError(f"dist.{_n} called inside a hand-written all-reduce")

                setattr(dist, name, boom)
        return self

    def __exit__(self, *exc):
        for name, fn in self.saved.items():
            setattr(dist, name, fn)
        return False


def _worker(rank, world_size, port, func_name, cases):
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    try:
        import minitron.comm as comm

        fn = getattr(comm, func_name)
        for shape, dtype, kind in cases:
            mine = _make_input(shape, dtype, kind, rank)
            ref = mine.clone()
            dist.all_reduce(ref)

            ptr = mine.data_ptr()
            with _NoCollectives():
                out = fn(mine)
            dist.barrier()

            tag = f"{func_name} world={world_size} rank={rank} shape={shape} dtype={dtype} {kind}"
            assert mine.data_ptr() == ptr, f"{tag}: result must be written into the input tensor"
            assert mine.shape == torch.Size(shape) and mine.dtype == dtype, tag
            if out is not None:
                assert out is mine or out.data_ptr() == ptr, f"{tag}: returned a different tensor"
            if kind == "close":
                tol = 1e-12 if dtype == torch.float64 else 1e-5
                torch.testing.assert_close(mine, ref, rtol=tol, atol=tol, msg=tag)
            else:
                assert torch.equal(mine, ref), (
                    f"{tag}: max abs diff {(mine.double() - ref.double()).abs().max().item()}"
                )
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", WORLD_SIZES)
@pytest.mark.parametrize("func_name", FUNCS)
def test_matches_dist_all_reduce(func_name, world_size):
    mp.spawn(
        _worker,
        args=(world_size, _free_port(), func_name, CASES),
        nprocs=world_size,
        join=True,
    )


def test_module_exposes_functions():
    import minitron.comm as comm

    for name in FUNCS:
        assert callable(getattr(comm, name, None)), f"minitron.comm.{name} missing"


# ============================================================ W2D8: reduce-scatter + all-gather
def _rs_ag_worker(rank, world_size, port, cases):
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )
    try:
        from minitron.comm import ring_all_gather, ring_reduce_scatter

        for shape, dtype, kind in cases:
            tag = f"world={world_size} rank={rank} shape={shape} dtype={dtype} {kind}"
            numel = torch.Size(shape).numel()

            # reduce-scatter: my chunk == chunk `rank` of the full sum
            mine = _make_input(shape, dtype, kind, rank)
            ref = mine.clone()
            dist.all_reduce(ref)
            ref_chunk = torch.tensor_split(ref.view(-1), world_size)[rank]
            with _NoCollectives():
                out = ring_reduce_scatter(mine)
            dist.barrier()
            assert out.shape == ref_chunk.shape, f"RS {tag}: {out.shape} != {ref_chunk.shape}"
            assert out.dtype == dtype, f"RS {tag}"
            if kind == "close":
                tol = 1e-12 if dtype == torch.float64 else 1e-5
                torch.testing.assert_close(out, ref_chunk, rtol=tol, atol=tol, msg=f"RS {tag}")
            else:
                assert torch.equal(out, ref_chunk), f"RS {tag}"

            # all-gather (uneven chunks): out = concat of every rank's tensor_split chunk
            full = _make_input((numel,), dtype, kind, 99)  # same on every rank
            chunks = torch.tensor_split(full, world_size)
            my_chunk = chunks[rank].clone()
            dest = torch.zeros(numel, dtype=dtype)
            ptr = dest.data_ptr()
            with _NoCollectives():
                got = ring_all_gather(my_chunk, out=dest)
            dist.barrier()
            assert dest.data_ptr() == ptr, f"AG {tag}: must write into out"
            assert got is None or got.data_ptr() == ptr, f"AG {tag}: returned a different tensor"
            assert torch.equal(dest, full), f"AG {tag}"

            # all-gather (equal chunks, no out): checked against dist.all_gather
            eq = _make_input((numel,), dtype, kind, rank)
            ref_list = [torch.empty_like(eq) for _ in range(world_size)]
            dist.all_gather(ref_list, eq)
            with _NoCollectives():
                got = ring_all_gather(eq.clone())
            dist.barrier()
            assert torch.equal(got, torch.cat(ref_list)), f"AG equal-chunks {tag}"

            # RS then AG into the same buffer == all-reduce (what ring_all_reduce is built from)
            x = _make_input(shape, dtype, kind, rank)
            with _NoCollectives():
                ring_all_gather(ring_reduce_scatter(x), out=x.view(-1))
            dist.barrier()
            if kind == "close":
                torch.testing.assert_close(x, ref, rtol=tol, atol=tol, msg=f"RS+AG {tag}")
            else:
                assert torch.equal(x, ref), f"RS+AG {tag}"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [1, 2, 3, 4])
def test_reduce_scatter_and_all_gather(world_size):
    mp.spawn(
        _rs_ag_worker,
        args=(world_size, _free_port(), CASES),
        nprocs=world_size,
        join=True,
    )


def test_module_exposes_rs_ag():
    import minitron.comm as comm

    for name in ["ring_reduce_scatter", "ring_all_gather"]:
        assert callable(getattr(comm, name, None)), f"minitron.comm.{name} missing"
