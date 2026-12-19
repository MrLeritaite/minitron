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


# ============================================================ W2D3: OverlapDDP
def _tiny_gpt_cfg(seed, tie=False):
    from minitron.config import ModelConfig
    from minitron.model import GPT

    torch.manual_seed(seed)
    cfg = ModelConfig(
        vocab_size=17, hidden=32, n_layers=2, n_heads=4, n_kv_heads=2,
        ffn_hidden=64, max_seq_len=16, tie_embeddings=tie,
    )
    return GPT(cfg)


def _local_batch(step, rank):
    g = torch.Generator().manual_seed(10_000 * step + rank)  # different data on every rank
    tok = torch.randint(0, 17, (2, 16), generator=g)
    tgt = torch.randint(0, 17, (2, 16), generator=g)
    return tok, tgt


class _AllReduceSpy:
    """Records every dist.all_reduce call: (tensor, async_op). Still performs the real call."""

    def __enter__(self):
        self.saved = dist.all_reduce
        self.calls = []

        def spy(tensor, *a, **k):
            async_op = k.get("async_op", a[2] if len(a) > 2 else False)
            self.calls.append((tensor, bool(async_op)))
            return self.saved(tensor, *a, **k)

        dist.all_reduce = spy
        return self

    def __exit__(self, *exc):
        dist.all_reduce = self.saved
        return False


def _names_of(calls, model):
    """Map each all-reduced tensor to the name of the parameter whose .grad it is."""
    by_ptr = {p.grad.data_ptr(): n for n, p in model.named_parameters() if p.grad is not None}
    return [by_ptr.get(t.data_ptr(), "<not a param grad>") for t, _ in calls]


def _overlap_init_worker(rank, world_size, port):
    _init(rank, world_size, port)
    try:
        from minitron.dp import OverlapDDP

        model = _tiny_gpt_cfg(seed=100 + rank)
        params_before = list(model.parameters())
        ptrs = [p.data_ptr() for p in params_before]
        ddp = OverlapDDP(model)
        assert all(a is b for a, b in zip(params_before, model.parameters())), "no param copies"
        assert [p.data_ptr() for p in model.parameters()] == ptrs, "params updated in place"
        reference = _tiny_gpt_cfg(seed=100)
        for (n, p), r in zip(model.named_parameters(), reference.parameters()):
            assert torch.equal(p.detach(), r.detach()), f"rank {rank}: {n} != rank 0's after __init__"

        tok, tgt = _local_batch(0, 0)
        logits_ddp, loss_ddp = ddp(tok, tgt)
        logits_ref, loss_ref = model(tok, tgt)
        assert torch.equal(logits_ddp, logits_ref) and torch.equal(loss_ddp, loss_ref)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [1, 2])
def test_overlap_init_syncs_params_and_forward_passes_through(world_size):
    _spawn(_overlap_init_worker, world_size)


def _overlap_vs_naive_worker(rank, world_size, port, tie):
    _init(rank, world_size, port)
    try:
        from minitron.dp import NaiveDDP, OverlapDDP

        m_naive, m_over = _tiny_gpt_cfg(seed=0, tie=tie), _tiny_gpt_cfg(seed=0, tie=tie)
        naive, over = NaiveDDP(m_naive), OverlapDDP(m_over)
        opt_naive = torch.optim.AdamW(m_naive.parameters(), lr=1e-2)
        opt_over = torch.optim.AdamW(m_over.parameters(), lr=1e-2)

        for step in range(4):
            tok, tgt = _local_batch(step, rank)

            _, loss_n = naive(tok, tgt)
            loss_n.backward()
            naive.all_reduce_grads()

            _, loss_o = over(tok, tgt)
            loss_o.backward()
            over.finish_grad_sync()

            assert torch.equal(loss_n, loss_o), f"rank {rank} step {step}: local losses differ"
            for (n, pn), po in zip(m_naive.named_parameters(), m_over.parameters()):
                assert torch.equal(pn.grad, po.grad), (
                    f"rank {rank} step {step} tie={tie}: {n} grad differs from NaiveDDP "
                    f"(max |diff| {(pn.grad - po.grad).abs().max().item():.3e})"
                )

            for opt in (opt_naive, opt_over):
                opt.step()
                opt.zero_grad(set_to_none=True)

        for (n, pn), po in zip(m_naive.named_parameters(), m_over.parameters()):
            assert torch.equal(pn, po), f"rank {rank}: {n} differs from NaiveDDP after 4 steps"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_overlap_grads_bit_identical_to_naive(world_size, tie):
    _spawn(_overlap_vs_naive_worker, world_size, tie)


def _overlap_launch_worker(rank, world_size, port, tie):
    _init(rank, world_size, port)
    try:
        from minitron.dp import OverlapDDP

        model = _tiny_gpt_cfg(seed=0, tie=tie)
        ddp = OverlapDDP(model)
        trainable = [n for n, p in model.named_parameters() if p.requires_grad]

        for step in range(3):
            tok, tgt = _local_batch(step, rank)
            with _AllReduceSpy() as spy:
                _, loss = ddp(tok, tgt)
                assert spy.calls == [], f"step {step}: all-reduce issued during forward"

                loss.backward()
                names = _names_of(spy.calls, model)
                n_after_backward = len(spy.calls)

                ddp.finish_grad_sync()
                assert len(spy.calls) == n_after_backward, (
                    "finish_grad_sync() must only wait, not issue all-reduces"
                )

            assert "<not a param grad>" not in names, (
                f"step {step}: an all-reduce was not on a param's .grad: {names}"
            )
            assert all(a for _, a in spy.calls), f"step {step}: all-reduces must be async_op=True"
            dupes = sorted({n for n in names if names.count(n) > 1})
            assert not dupes, f"step {step} tie={tie}: all-reduced more than once: {dupes}"
            assert sorted(names) == sorted(trainable), (
                f"step {step}: missing all-reduce for {sorted(set(trainable) - set(names))}"
            )
            # the embedding is the first op of forward -> its grad is the last one ready
            assert names[-1] == "transformer.wte.weight", f"last launched: {names[-1]}"
            if not tie:
                assert names[0] in ("lm_head.weight", "transformer.ln_f.weight"), (
                    f"first launched: {names[0]} (expected the end of the network)"
                )

            model.zero_grad(set_to_none=True)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tie", [False, True])
def test_overlap_launches_each_allreduce_once_during_backward(tie):
    _spawn(_overlap_launch_worker, 2, tie)


def _overlap_frozen_worker(rank, world_size, port):
    _init(rank, world_size, port)
    try:
        from minitron.dp import NaiveDDP, OverlapDDP

        model = _tiny_gpt_cfg(seed=0)
        model.transformer.ln_f.weight.requires_grad_(False)
        ddp = OverlapDDP(model)

        ref = _tiny_gpt_cfg(seed=0)
        ref_ddp = NaiveDDP(ref)

        tok, tgt = _local_batch(0, rank)
        with _AllReduceSpy() as spy:
            ddp(tok, tgt)[1].backward()
            names = _names_of(spy.calls, model)
            ddp.finish_grad_sync()
        assert "transformer.ln_f.weight" not in names
        assert model.transformer.ln_f.weight.grad is None

        ref_ddp(tok, tgt)[1].backward()
        ref_ddp.all_reduce_grads()
        for (n, p), r in zip(model.named_parameters(), ref.parameters()):
            if p.requires_grad:
                assert torch.equal(p.grad, r.grad), f"{n}: differs from NaiveDDP with a frozen param"
    finally:
        dist.destroy_process_group()


def test_overlap_skips_frozen_params():
    _spawn(_overlap_frozen_worker, 2)


def _overlap_misuse_worker(rank, world_size, port):
    _init(rank, world_size, port)
    try:
        from minitron.dp import OverlapDDP

        model = _tiny_gpt_cfg(seed=0)
        ddp = OverlapDDP(model)

        # "forgot backward"
        with pytest.raises((RuntimeError, AssertionError)):
            ddp.finish_grad_sync()

        tok, tgt = _local_batch(0, rank)
        ddp(tok, tgt)[1].backward()
        ddp.finish_grad_sync()

        # called twice for one backward: the pending list must have been cleared
        with pytest.raises((RuntimeError, AssertionError)):
            ddp.finish_grad_sync()

        # and it keeps working on the next step
        model.zero_grad(set_to_none=True)
        ddp(tok, tgt)[1].backward()
        ddp.finish_grad_sync()
    finally:
        dist.destroy_process_group()


def test_overlap_finish_without_backward_raises():
    _spawn(_overlap_misuse_worker, 2)


def _train_ddp_worker(rank, world_size, port, ddp, out_path):
    _init(rank, world_size, port)
    try:
        import contextlib
        import io

        from train import train

        ds, mc, tc = _load_ds_and_config()
        with contextlib.redirect_stdout(io.StringIO()):
            losses, grads = train(mc, tc, ds, ddp=ddp)
        if rank == 0:
            torch.save({"losses": losses, "grads": grads}, out_path)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_train_overlap_bit_identical_to_naive(world_size, tmp_path):
    res = {}
    for ddp in ("naive", "overlap"):
        out = tmp_path / f"dp{world_size}_{ddp}.pt"
        _spawn(_train_ddp_worker, world_size, ddp, str(out))
        res[ddp] = torch.load(out)

    naive, over = res["naive"], res["overlap"]
    assert set(over["grads"]) == set(naive["grads"])
    for n in naive["grads"]:
        assert torch.equal(over["grads"][n], naive["grads"][n]), f"DP={world_size}: step-1 grad {n}"
    assert over["losses"] == naive["losses"], f"DP={world_size}: losses not bit-identical to naive"
    if world_size == 1:
        g_losses, _ = _golden()
        assert over["losses"] == g_losses, "DP=1 overlap must be bit-identical to golden"


# ============================================================ W2D4: BucketDDP
TINY_CAP = 1e-9  # smaller than any param -> one param per bucket
INF_CAP = float("inf")  # everything in one bucket


def _buffer_index(ddp, t):
    """Index of the bucket buffer whose storage contains tensor t, else None."""
    for i, buf in enumerate(ddp.grad_buffers):
        lo = buf.data_ptr()
        hi = lo + buf.numel() * buf.element_size()
        if lo <= t.data_ptr() and t.data_ptr() + t.numel() * t.element_size() <= hi:
            return i
    return None


def _assert_grads_in_buffers(ddp, model, tag):
    for n, p in model.named_parameters():
        if not p.requires_grad:
            continue
        assert p.grad is not None, f"{tag}: {n}.grad is None"
        assert _buffer_index(ddp, p.grad) is not None, f"{tag}: {n}.grad is not inside a bucket buffer"


def _bucket_layout_worker(rank, world_size, port, cap, tie):
    _init(rank, world_size, port)
    try:
        from minitron.dp import BucketDDP

        model = _tiny_gpt_cfg(seed=100 + rank, tie=tie)
        params_before = list(model.parameters())
        ptrs = [p.data_ptr() for p in params_before]
        ddp = BucketDDP(model, bucket_cap_mb=cap)

        assert all(a is b for a, b in zip(params_before, model.parameters())), "no param copies"
        assert [p.data_ptr() for p in model.parameters()] == ptrs, "params updated in place"
        reference = _tiny_gpt_cfg(seed=100, tie=tie)
        for (n, p), r in zip(model.named_parameters(), reference.parameters()):
            assert torch.equal(p.detach(), r.detach()), f"rank {rank}: {n} != rank 0's after __init__"

        # p.grad must already be a (zero) view into a buffer, before any backward
        _assert_grads_in_buffers(ddp, model, "after __init__")
        for n, p in model.named_parameters():
            assert torch.count_nonzero(p.grad) == 0, f"{n}: grad not zero after __init__"

        trainable = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        assert ddp.n_buckets == len(ddp.grad_buffers)
        assert sum(b.numel() for b in ddp.grad_buffers) == sum(p.numel() for _, p in trainable), (
            "buffers must hold exactly the trainable params' grads (no extra, no missing)"
        )

        # reverse registration order: walking params backwards, the bucket index never decreases
        # and the grads are laid out back to back inside each buffer
        idx = [_buffer_index(ddp, p.grad) for _, p in reversed(trainable)]
        assert idx == sorted(idx), f"buckets not packed in reverse registration order: {idx}"
        assert idx[0] == 0 and idx[-1] == ddp.n_buckets - 1
        for b, buf in enumerate(ddp.grad_buffers):
            members = [p for (_, p), i in zip(reversed(trainable), idx) if i == b]
            off = 0
            for p in members:
                assert p.grad.data_ptr() == buf.data_ptr() + off * buf.element_size()
                off += p.numel()
            nbytes = buf.numel() * buf.element_size()
            assert len(members) == 1 or nbytes <= cap * 2**20, (
                f"bucket {b} holds {len(members)} params / {nbytes} B > cap {cap} MB"
            )

        if cap == TINY_CAP:
            assert ddp.n_buckets == len(trainable)
        if cap == INF_CAP:
            assert ddp.n_buckets == 1

        tok, tgt = _local_batch(0, 0)
        logits_ddp, loss_ddp = ddp(tok, tgt)
        logits_ref, loss_ref = model(tok, tgt)
        assert torch.equal(logits_ddp, logits_ref) and torch.equal(loss_ddp, loss_ref)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("cap", [TINY_CAP, 0.01, INF_CAP])
@pytest.mark.parametrize("world_size", [1, 2])
def test_bucket_layout(world_size, cap, tie):
    _spawn(_bucket_layout_worker, world_size, cap, tie)


def _bucket_vs_naive_worker(rank, world_size, port, cap, tie):
    _init(rank, world_size, port)
    try:
        from minitron.dp import BucketDDP, NaiveDDP

        m_naive, m_buck = _tiny_gpt_cfg(seed=0, tie=tie), _tiny_gpt_cfg(seed=0, tie=tie)
        naive, buck = NaiveDDP(m_naive), BucketDDP(m_buck, bucket_cap_mb=cap)
        opt_naive = torch.optim.AdamW(m_naive.parameters(), lr=1e-2)
        opt_buck = torch.optim.AdamW(m_buck.parameters(), lr=1e-2)
        buf_ptrs = [b.data_ptr() for b in buck.grad_buffers]

        for step in range(4):
            tok, tgt = _local_batch(step, rank)

            _, loss_n = naive(tok, tgt)
            loss_n.backward()
            naive.all_reduce_grads()

            _, loss_b = buck(tok, tgt)
            loss_b.backward()
            _assert_grads_in_buffers(buck, m_buck, f"step {step} after backward")
            buck.finish_grad_sync()

            # DP>2: gloo may sum a big buffer in a different order than per-param tensors,
            # so the last bits can differ; DP<=2 (a+b commutes) must stay exact
            if world_size <= 2:
                assert torch.equal(loss_n, loss_b), f"rank {rank} step {step}: local losses differ"
            else:
                torch.testing.assert_close(loss_b, loss_n, rtol=0, atol=1e-5)
            for (n, pn), pb in zip(m_naive.named_parameters(), m_buck.parameters()):
                torch.testing.assert_close(
                    pb.grad, pn.grad, rtol=0, atol=1e-5,
                    msg=lambda m, n=n: f"rank {rank} step {step} cap={cap} tie={tie}: {n}\n{m}",
                )
                if world_size == 1:
                    assert torch.equal(pb.grad, pn.grad), f"DP=1 step {step}: {n} not bit-identical"

            opt_naive.step()
            opt_naive.zero_grad(set_to_none=True)
            opt_buck.step()
            buck.zero_grad()

            _assert_grads_in_buffers(buck, m_buck, f"step {step} after zero_grad")
            assert [b.data_ptr() for b in buck.grad_buffers] == buf_ptrs, "buffers were reallocated"
            for b in buck.grad_buffers:
                assert torch.count_nonzero(b) == 0, "zero_grad() must zero the buffers"
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("cap", [TINY_CAP, 0.01, INF_CAP])
@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_bucket_grads_match_naive(world_size, cap, tie):
    _spawn(_bucket_vs_naive_worker, world_size, cap, tie)


def _bucket_launch_worker(rank, world_size, port, cap):
    _init(rank, world_size, port)
    try:
        from minitron.dp import BucketDDP

        model = _tiny_gpt_cfg(seed=0)
        ddp = BucketDDP(model, bucket_cap_mb=cap)
        buf_ptrs = [b.data_ptr() for b in ddp.grad_buffers]

        for step in range(3):
            tok, tgt = _local_batch(step, rank)
            with _AllReduceSpy() as spy:
                _, loss = ddp(tok, tgt)
                assert spy.calls == [], f"step {step}: all-reduce issued during forward"
                loss.backward()
                n_after_backward = len(spy.calls)
                ddp.finish_grad_sync()
                assert len(spy.calls) == n_after_backward, (
                    "finish_grad_sync() must only wait, not issue all-reduces"
                )

            launched = [t.data_ptr() for t, _ in spy.calls]
            assert all(a for _, a in spy.calls), "bucket all-reduces must be async_op=True"
            assert len(launched) == ddp.n_buckets, (
                f"step {step}: {len(launched)} all-reduces for {ddp.n_buckets} buckets"
            )
            assert sorted(launched) == sorted(buf_ptrs), "each all-reduce must be on a whole bucket buffer"
            for t, _ in spy.calls:
                assert t.numel() == ddp.grad_buffers[buf_ptrs.index(t.data_ptr())].numel()
            # collectives must be issued in the same bucket order on every rank
            order = torch.tensor([buf_ptrs.index(ptr) for ptr in launched])
            for other in _gather(order):
                assert torch.equal(other, order), f"step {step}: ranks launched buckets in different orders"
            ddp.zero_grad()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("cap", [TINY_CAP, 0.01, INF_CAP])
def test_bucket_one_async_allreduce_per_bucket(cap):
    _spawn(_bucket_launch_worker, 2, cap)


def _bucket_frozen_worker(rank, world_size, port):
    _init(rank, world_size, port)
    try:
        from minitron.dp import BucketDDP, NaiveDDP

        model = _tiny_gpt_cfg(seed=0)
        model.transformer.ln_f.weight.requires_grad_(False)
        ddp = BucketDDP(model, bucket_cap_mb=INF_CAP)
        assert model.transformer.ln_f.weight.grad is None, "frozen params get no bucket slot"

        ref = _tiny_gpt_cfg(seed=0)
        ref_ddp = NaiveDDP(ref)

        tok, tgt = _local_batch(0, rank)
        ddp(tok, tgt)[1].backward()
        ddp.finish_grad_sync()  # must not hang waiting for the frozen param
        assert model.transformer.ln_f.weight.grad is None

        ref_ddp(tok, tgt)[1].backward()
        ref_ddp.all_reduce_grads()
        for (n, p), r in zip(model.named_parameters(), ref.parameters()):
            if p.requires_grad:
                torch.testing.assert_close(p.grad, r.grad, rtol=0, atol=1e-6)
    finally:
        dist.destroy_process_group()


def test_bucket_skips_frozen_params():
    _spawn(_bucket_frozen_worker, 2)


def _bucket_misuse_worker(rank, world_size, port):
    _init(rank, world_size, port)
    try:
        from minitron.dp import BucketDDP

        model = _tiny_gpt_cfg(seed=0)
        ddp = BucketDDP(model, bucket_cap_mb=0.01)
        tok, tgt = _local_batch(0, rank)

        with pytest.raises((RuntimeError, AssertionError)):
            ddp.finish_grad_sync()  # forgot backward

        ddp(tok, tgt)[1].backward()
        ddp.finish_grad_sync()
        with pytest.raises((RuntimeError, AssertionError)):
            ddp.finish_grad_sync()  # twice for one backward

        # grads set to None break the views: must fail loudly, not silently skip the sync
        for p in model.parameters():
            p.grad = None
        with pytest.raises((RuntimeError, AssertionError)):
            ddp(tok, tgt)[1].backward()
    finally:
        dist.destroy_process_group()


def test_bucket_misuse_raises():
    _spawn(_bucket_misuse_worker, 2)


def _train_bucket_worker(rank, world_size, port, cap, out_path):
    _init(rank, world_size, port)
    try:
        import contextlib
        import io

        from train import train

        ds, mc, tc = _load_ds_and_config()
        with contextlib.redirect_stdout(io.StringIO()):
            losses, grads = train(mc, tc, ds, ddp="bucket", bucket_cap_mb=cap)
        if rank == 0:
            torch.save({"losses": losses, "grads": grads}, out_path)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("cap", [TINY_CAP, 1.0, INF_CAP])
@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_train_bucket_matches_golden(world_size, cap, tmp_path):
    out = tmp_path / f"dp{world_size}_bucket_{cap}.pt"
    _spawn(_train_bucket_worker, world_size, cap, str(out))
    res = torch.load(out)
    g_losses, g_grads = _golden()
    tag = f"DP={world_size} bucket cap={cap}"
    if world_size == 1:
        for n in g_grads:
            assert torch.equal(res["grads"][n], g_grads[n]), f"{tag}: step-1 grad {n} not bit-identical"
        assert res["losses"] == g_losses, f"{tag}: losses not bit-identical to golden"
    _assert_grads_close(res["grads"], g_grads, tag)
    _assert_losses_close(res["losses"], g_losses, tag)


# ============================================================ W2D5: no_sync + grad accumulation
def _no_sync_worker(rank, world_size, port, cap, accum):
    _init(rank, world_size, port)
    try:
        from minitron.dp import BucketDDP, NaiveDDP

        m_ref, m_acc = _tiny_gpt_cfg(seed=0), _tiny_gpt_cfg(seed=0)
        ref, acc = NaiveDDP(m_ref), BucketDDP(m_acc, bucket_cap_mb=cap)
        opt_ref = torch.optim.AdamW(m_ref.parameters(), lr=1e-2)
        opt_acc = torch.optim.AdamW(m_acc.parameters(), lr=1e-2)
        mbs = 4 // accum

        for step in range(3):
            g = torch.Generator().manual_seed(10_000 * step + rank)
            tok = torch.randint(0, 17, (4, 16), generator=g)
            tgt = torch.randint(0, 17, (4, 16), generator=g)

            # reference: the whole local batch in one backward
            ref(tok, tgt)[1].backward()
            ref.all_reduce_grads()

            with _AllReduceSpy() as spy:
                for k in range(accum):
                    sl = slice(k * mbs, (k + 1) * mbs)
                    if k < accum - 1:
                        with acc.no_sync():
                            (acc(tok[sl], tgt[sl])[1] / accum).backward()
                        assert spy.calls == [], f"step {step} micro {k}: all-reduce inside no_sync"
                        _assert_grads_in_buffers(acc, m_acc, f"step {step} micro {k}")
                    else:
                        (acc(tok[sl], tgt[sl])[1] / accum).backward()
                acc.finish_grad_sync()

            assert len(spy.calls) == acc.n_buckets, (
                f"step {step}: {len(spy.calls)} all-reduces per optimizer step, "
                f"expected n_buckets={acc.n_buckets}"
            )
            assert all(a for _, a in spy.calls)

            for (n, pr), pa in zip(m_ref.named_parameters(), m_acc.parameters()):
                torch.testing.assert_close(
                    pa.grad, pr.grad, rtol=0, atol=1e-5,
                    msg=lambda m, n=n: f"rank {rank} step {step} accum={accum}: {n}\n{m}",
                )

            opt_ref.step()
            opt_ref.zero_grad(set_to_none=True)
            opt_acc.step()
            acc.zero_grad()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("accum", [1, 2, 4])
@pytest.mark.parametrize("cap", [TINY_CAP, 0.01, INF_CAP])
@pytest.mark.parametrize("world_size", [1, 2])
def test_no_sync_accumulates_and_syncs_once_per_step(world_size, cap, accum):
    _spawn(_no_sync_worker, world_size, cap, accum)


def _no_sync_restores_worker(rank, world_size, port):
    _init(rank, world_size, port)
    try:
        from minitron.dp import BucketDDP

        model = _tiny_gpt_cfg(seed=0)
        ddp = BucketDDP(model, bucket_cap_mb=0.01)
        tok, tgt = _local_batch(0, rank)

        # an exception inside no_sync must not leave sync switched off
        with pytest.raises(ZeroDivisionError):
            with ddp.no_sync():
                1 / 0
        with _AllReduceSpy() as spy:
            ddp(tok, tgt)[1].backward()
        assert len(spy.calls) == ddp.n_buckets
        ddp.finish_grad_sync()

        # only no_sync micro-steps and no final synced backward: nothing to finish
        ddp.zero_grad()
        with ddp.no_sync():
            ddp(tok, tgt)[1].backward()
        with pytest.raises((RuntimeError, AssertionError)):
            ddp.finish_grad_sync()
    finally:
        dist.destroy_process_group()


def test_no_sync_restores_sync_and_needs_a_synced_backward():
    _spawn(_no_sync_restores_worker, 2)


def _train_accum_worker(rank, world_size, port, ddp, accum, out_path):
    _init(rank, world_size, port)
    try:
        import contextlib
        import io

        from minitron.model import GPT
        from train import train

        seen = []
        orig_forward = GPT.forward

        def spy(self, tokens, *a, **k):
            seen.append(tokens.detach().clone())
            return orig_forward(self, tokens, *a, **k)

        ds, mc, tc = _load_ds_and_config()
        GPT.forward = spy
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                with _AllReduceSpy() as ar:
                    losses, grads = train(mc, tc, ds, ddp=ddp, grad_accum=accum)
        finally:
            GPT.forward = orig_forward

        mbs = tc.batch_size // (world_size * accum)
        assert len(seen) == tc.max_steps * accum, f"{len(seen)} forwards for {tc.max_steps}x{accum}"
        for step in (0, 1, tc.max_steps - 1):
            full_x, _ = ds.get_batch(step, tc.batch_size, tc.seq_len, tc.seed)
            micro = seen[step * accum : (step + 1) * accum]
            for k, mk in enumerate(micro):
                assert mk.shape == (mbs, tc.seq_len), f"step {step} micro {k}: shape {tuple(mk.shape)}"
            mine = torch.cat(micro)
            union = torch.cat(_gather(mine))
            assert torch.equal(union, full_x), (
                f"step {step}: (rank, micro-batch) slices don't make up the global batch in order"
            )

        if ddp == "bucket":
            # grads: n_buckets per optimizer step; + 1 loss all-reduce per step from train()
            grad_calls = [t for t, a in ar.calls if a]
            loss_calls = [t for t, a in ar.calls if not a]
            assert len(loss_calls) == tc.max_steps, f"{len(loss_calls)} sync all-reduces (loss)"
            assert len(grad_calls) % tc.max_steps == 0
            per_step = len(grad_calls) // tc.max_steps
            buffers_seen = {t.data_ptr() for t in grad_calls}
            assert per_step == len(buffers_seen), (
                f"{per_step} grad all-reduces per optimizer step for {len(buffers_seen)} buckets "
                f"(accum={accum}: no_sync micro-steps must not communicate)"
            )

        if rank == 0:
            torch.save({"losses": losses, "grads": grads}, out_path)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "world_size,accum,ddp",
    [
        (2, 4, "bucket"),  # DP=2, mbs=1, accum=4
        (1, 4, "bucket"),  # DP=1, mbs=2, accum=4
        (4, 2, "bucket"),  # DP=4, mbs=1, accum=2
        (2, 2, "naive"),
        (1, 8, "naive"),
    ],
)
def test_train_grad_accum_matches_golden(world_size, accum, ddp, tmp_path):
    out = tmp_path / f"dp{world_size}_{ddp}_acc{accum}.pt"
    _spawn(_train_accum_worker, world_size, ddp, accum, str(out))
    res = torch.load(out)
    g_losses, g_grads = _golden()
    tag = f"DP={world_size} {ddp} accum={accum}"
    _assert_grads_close(res["grads"], g_grads, tag)
    _assert_losses_close(res["losses"], g_losses, tag)


def test_grad_accum_without_process_group_matches_golden():
    import contextlib
    import io

    from train import train

    ds, mc, tc = _load_ds_and_config()
    with contextlib.redirect_stdout(io.StringIO()):
        losses, grads = train(mc, tc, ds, grad_accum=4)
    g_losses, g_grads = _golden()
    _assert_grads_close(grads, g_grads, "no PG accum=4")
    _assert_losses_close(losses, g_losses, "no PG accum=4")


def _bad_accum_worker(rank, world_size, port):
    _init(rank, world_size, port)
    try:
        with pytest.raises((AssertionError, ValueError)):
            _run_train_kw(grad_accum=3)  # 8 / 2 ranks = 4 rows, 4 % 3 != 0
        with pytest.raises((AssertionError, ValueError)):
            _run_train_kw(ddp="overlap", grad_accum=2)  # OverlapDDP has no no_sync
    finally:
        dist.destroy_process_group()


def _run_train_kw(**kw):
    import contextlib
    import io

    from train import train

    ds, mc, tc = _load_ds_and_config()
    with contextlib.redirect_stdout(io.StringIO()):
        return train(mc, tc, ds, **kw)


def test_grad_accum_must_divide_local_batch():
    _spawn(_bad_accum_worker, 2)
