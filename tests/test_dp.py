"""W2D1 tests: naive data parallelism (minitron/dp.py + the DP path in scripts/train.py).

Run:  pytest tests/test_dp.py -v
      (each test spawns its own gloo process group on 127.0.0.1, so no torchrun / run.sh needed;
       the full-training tests take ~10-30 s each on CPU)

Only the INTERFACE is fixed here; the implementation is yours.

    minitron/dp.py
        NaiveDDP(model: nn.Module, allreduce: str = "torch")      allreduce in {"torch", "ring"}
            __init__: makes every parameter of `model` equal to rank 0's, IN PLACE
                      (the wrapped model's own Parameters are updated; no copies)
            forward(*args, **kwargs) -> whatever model(*args, **kwargs) returns
            all_reduce_grads()
                call after loss.backward(): afterwards every p.grad holds the AVERAGE of
                that grad over all ranks, identical on every rank
                allreduce="torch" -> dist.all_reduce
                allreduce="ring"  -> your minitron.comm.ring_all_reduce
                                     (calling dist.all_reduce in ring mode fails the test)

    scripts/train.py
        train(mc, tc, ds, profile_steps=False, allreduce="torch") -> (losses, grads_step1)
            - no process group initialised  -> plain single-device run (DP=1)
            - default process group initialised -> DP over dist.get_world_size() ranks
            - tc.batch_size is the GLOBAL batch; a world size that doesn't divide it must raise
              (AssertionError or ValueError) on every rank
            - each step, rank r runs ONE forward on its contiguous block of rows of
              ds.get_batch(step, tc.batch_size, ...): blocks in rank order == the global batch
            - losses: list[float], one per step, the loss of the GLOBAL batch, identical on all ranks
            - grads_step1: {name: grad} after step 0's all-reduce (before clipping), keyed by the
              SAME names as tests/golden/grads_step1.pt (no wrapper prefix like "module.")

Tolerances (why only "close" for DP>1? -> Derivations section of the W2D1 note):
    DP=1:          losses and step-1 grads bit-identical to golden
    DP=2, 4:       step-1 grads atol 1e-6, losses max |diff| < 1e-5
    ring vs torch: same tolerances as above
"""
import json
import os
import socket
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "tests" / "golden"
sys.path.insert(0, str(ROOT / "scripts"))

GRAD_ATOL = 1e-6
LOSS_TOL = 1e-5


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init(rank, world_size, port):
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    if world_size > 1:
        # avoid N processes x all cores fighting each other (doesn't affect DP=1 bit-exactness)
        torch.set_num_threads(max(1, (os.cpu_count() or 1) // world_size))
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )


def _spawn(fn, world_size, *args):
    mp.spawn(fn, args=(world_size, _free_port(), *args), nprocs=world_size, join=True)


def _gather(t: torch.Tensor) -> list[torch.Tensor]:
    out = [torch.empty_like(t) for _ in range(dist.get_world_size())]
    dist.all_gather(out, t.contiguous())
    return out


class _NoBuiltinAllReduce:
    """Within this block, dist.all_reduce raises (point-to-point still works)."""

    def __enter__(self):
        self.saved = dist.all_reduce

        def boom(*a, **k):
            raise AssertionError('dist.all_reduce called in NaiveDDP(allreduce="ring")')

        dist.all_reduce = boom
        return self

    def __exit__(self, *exc):
        dist.all_reduce = self.saved
        return False


def _tiny_gpt(seed):
    from minitron.config import ModelConfig
    from minitron.model import GPT

    torch.manual_seed(seed)
    cfg = ModelConfig(
        vocab_size=17, hidden=32, n_layers=2, n_heads=4, n_kv_heads=2,
        ffn_hidden=64, max_seq_len=16,
    )
    return GPT(cfg)


def _load_ds_and_config():
    from minitron.config import tiny_preset
    from minitron.data import CharDataset

    cwd = os.getcwd()
    os.chdir(ROOT)  # TrainConfig.data_path is relative to the repo root
    try:
        ds = CharDataset("data/input.txt")
    finally:
        os.chdir(cwd)
    mc, tc = tiny_preset(ds.vocab_size)
    return ds, mc, tc


def _golden():
    with open(GOLDEN / "losses.json") as f:
        losses = json.load(f)
    grads = torch.load(GOLDEN / "grads_step1.pt")
    return losses, grads


def _run_train(allreduce):
    """Call the user's train() quietly; returns (losses, grads_step1)."""
    import contextlib
    import io

    from train import train

    ds, mc, tc = _load_ds_and_config()
    with contextlib.redirect_stdout(io.StringIO()):
        return train(mc, tc, ds, allreduce=allreduce)


# ============================================================ NaiveDDP unit tests
def _broadcast_worker(rank, world_size, port, allreduce):
    _init(rank, world_size, port)
    try:
        from minitron.dp import NaiveDDP

        model = _tiny_gpt(seed=100 + rank)  # deliberately different init on every rank
        params_before = [p for p in model.parameters()]
        ptrs = [p.data_ptr() for p in params_before]

        ddp = NaiveDDP(model, allreduce=allreduce)

        params_after = [p for p in model.parameters()]
        assert all(a is b for a, b in zip(params_before, params_after)), (
            "NaiveDDP must keep the model's own Parameters (no copies)"
        )
        assert [p.data_ptr() for p in params_after] == ptrs, "parameters must be updated in place"

        reference = _tiny_gpt(seed=100)  # what rank 0 started with
        for (n, p), r in zip(model.named_parameters(), reference.parameters()):
            assert torch.equal(p.detach(), r.detach()), f"rank {rank}: {n} != rank 0's after __init__"

        # forward is a pure pass-through
        g = torch.Generator().manual_seed(7)
        tok = torch.randint(0, 17, (2, 16), generator=g)
        tgt = torch.randint(0, 17, (2, 16), generator=g)
        logits_ddp, loss_ddp = ddp(tok, tgt)
        logits_ref, loss_ref = model(tok, tgt)
        assert torch.equal(logits_ddp, logits_ref) and torch.equal(loss_ddp, loss_ref)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("allreduce", ["torch", "ring"])
@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_init_syncs_params_from_rank0_and_forward_passes_through(world_size, allreduce):
    _spawn(_broadcast_worker, world_size, allreduce)


def _grad_avg_worker(rank, world_size, port, allreduce):
    _init(rank, world_size, port)
    try:
        from minitron.dp import NaiveDDP

        model = _tiny_gpt(seed=0)
        ddp = NaiveDDP(model, allreduce=allreduce)

        # rank-dependent grads, small multiples of 1/256: the SUM is exact in any order,
        # so the only rounding left is the final averaging step
        expected = {}
        for i, (n, p) in enumerate(model.named_parameters()):
            per_rank = []
            for r in range(world_size):
                g = torch.Generator().manual_seed(1000 * i + r)
                k = torch.randint(-(2**10), 2**10, p.shape, generator=g, dtype=torch.int64)
                per_rank.append(k.to(torch.float32) * 4 / 1024)
            p.grad = per_rank[rank].clone()
            expected[n] = torch.stack(per_rank).double().mean(0).float()

        ctx = _NoBuiltinAllReduce() if allreduce == "ring" else None
        if ctx:
            with ctx:
                ddp.all_reduce_grads()
        else:
            ddp.all_reduce_grads()

        for n, p in model.named_parameters():
            torch.testing.assert_close(
                p.grad, expected[n], rtol=1e-6, atol=1e-7,
                msg=lambda m, n=n: f"rank {rank} {allreduce}: {n} is not the average over ranks\n{m}",
            )
            for other in _gather(p.grad):
                assert torch.equal(other, p.grad), f"{n}: grads differ across ranks"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("allreduce", ["torch", "ring"])
@pytest.mark.parametrize("world_size", [1, 2, 3, 4])
def test_all_reduce_grads_averages(world_size, allreduce):
    _spawn(_grad_avg_worker, world_size, allreduce)


# ============================================================ full training vs golden
def test_dp1_without_process_group_is_bit_identical_to_golden():
    assert not dist.is_initialized()
    losses, grads = _run_train("torch")
    g_losses, g_grads = _golden()

    assert set(grads) == set(g_grads), "grads_step1 keys must match the golden names"
    for n in g_grads:
        assert torch.equal(grads[n], g_grads[n]), f"{n}: step-1 grad not bit-identical"
    assert losses == g_losses, "losses not bit-identical to golden"


def _train_worker(rank, world_size, port, allreduce, out_path):
    _init(rank, world_size, port)
    try:
        # record the tokens every forward call sees (to check each rank trains on its slice only)
        from minitron.model import GPT

        seen = []
        orig_forward = GPT.forward

        def spy(self, tokens, *a, **k):
            seen.append(tokens.detach().clone())
            return orig_forward(self, tokens, *a, **k)

        GPT.forward = spy
        try:
            losses, grads = _run_train(allreduce)
        finally:
            GPT.forward = orig_forward

        # data: one forward per step, each rank sees its own rows, the union is the global batch
        ds, _, tc = _load_ds_and_config()
        assert len(seen) == tc.max_steps, f"rank {rank}: {len(seen)} forward calls for {tc.max_steps} steps"
        for step in (0, 1, tc.max_steps - 1):
            full_x, _ = ds.get_batch(step, tc.batch_size, tc.seq_len, tc.seed)
            mine = seen[step]
            assert mine.shape == (tc.batch_size // world_size, tc.seq_len), (
                f"rank {rank} step {step}: local batch shape {tuple(mine.shape)}"
            )
            union = torch.cat(_gather(mine))
            assert torch.equal(union, full_x), (
                f"step {step}: ranks' local batches (in rank order) don't make up the global batch"
            )

        # replicas must agree exactly: the loss is the global one, the grads are all-reduced
        lt = torch.tensor(losses, dtype=torch.float64)
        for other in _gather(lt):
            assert torch.equal(other, lt), f"rank {rank}: losses differ across ranks"
        for n, g in grads.items():
            for other in _gather(g):
                assert torch.equal(other, g), f"rank {rank}: step-1 grad {n} differs across ranks"

        if rank == 0:
            torch.save({"losses": losses, "grads": grads}, out_path)
    finally:
        dist.destroy_process_group()


def _train_spawned(world_size, allreduce, tmp_path):
    out = tmp_path / f"dp{world_size}_{allreduce}.pt"
    _spawn(_train_worker, world_size, allreduce, str(out))
    res = torch.load(out)
    return res["losses"], res["grads"]


def _assert_grads_close(grads, ref, tag):
    assert set(grads) == set(ref), f"{tag}: grads_step1 keys must match the golden names"
    for n in ref:
        diff = (grads[n] - ref[n]).abs().max().item()
        assert diff <= GRAD_ATOL, f"{tag}: step-1 grad {n} max |diff| {diff:.3e} > {GRAD_ATOL}"


def _assert_losses_close(losses, ref, tag):
    assert len(losses) == len(ref), f"{tag}: {len(losses)} losses, expected {len(ref)}"
    diffs = [abs(a - b) for a, b in zip(losses, ref)]
    worst = max(range(len(diffs)), key=diffs.__getitem__)
    assert diffs[worst] < LOSS_TOL, (
        f"{tag}: step {worst} loss {losses[worst]:.8f} vs {ref[worst]:.8f} "
        f"(|diff| {diffs[worst]:.3e} >= {LOSS_TOL})"
    )


def test_dp1_with_process_group_is_bit_identical_to_golden(tmp_path):
    losses, grads = _train_spawned(1, "torch", tmp_path)
    g_losses, g_grads = _golden()
    for n in g_grads:
        assert torch.equal(grads[n], g_grads[n]), f"{n}: step-1 grad not bit-identical"
    assert losses == g_losses, "losses not bit-identical to golden"


@pytest.mark.parametrize("world_size", [2, 4])
def test_dp_matches_golden_and_ring_matches_torch(world_size, tmp_path):
    g_losses, g_grads = _golden()
    results = {}
    for allreduce in ["torch", "ring"]:
        losses, grads = _train_spawned(world_size, allreduce, tmp_path)
        tag = f"DP={world_size} {allreduce}"
        _assert_grads_close(grads, g_grads, tag)
        _assert_losses_close(losses, g_losses, tag)
        results[allreduce] = (losses, grads)

    (l_t, g_t), (l_r, g_r) = results["torch"], results["ring"]
    _assert_grads_close(g_r, g_t, f"DP={world_size} ring vs torch")
    _assert_losses_close(l_r, l_t, f"DP={world_size} ring vs torch")


def _bad_world_worker(rank, world_size, port):
    _init(rank, world_size, port)
    try:
        with pytest.raises((AssertionError, ValueError)):
            _run_train("torch")
    finally:
        dist.destroy_process_group()


def test_world_size_must_divide_global_batch():
    _spawn(_bad_world_worker, 3)  # 8 % 3 != 0
