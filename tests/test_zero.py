import contextlib
import io
import math
import os
import socket
import sys
from pathlib import Path

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

ADAM_TOL = 1e-6
LOSS_TOL = 1e-5
BF16_TOL = 5e-3


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _init(rank, world_size, port):
    os.environ.setdefault("GLOO_SOCKET_IFNAME", "lo0" if sys.platform == "darwin" else "lo")
    if world_size > 1:
        torch.set_num_threads(max(1, (os.cpu_count() or 1) // world_size))
    dist.init_process_group(
        "gloo", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world_size
    )


def _spawn(fn, world_size, *args):
    mp.spawn(fn, args=(world_size, _free_port(), *args), nprocs=world_size, join=True)


def _tiny_gpt(seed, tie=False):
    from minitron.config import ModelConfig
    from minitron.model import GPT

    torch.manual_seed(seed)
    cfg = ModelConfig(
        vocab_size=17, hidden=32, n_layers=2, n_heads=4, n_kv_heads=2,
        ffn_hidden=64, max_seq_len=16, tie_embeddings=tie,
    )
    return GPT(cfg)


def _groups(model, wd=0.1):
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def _batch(step, b=4, t=16, v=17):
    g = torch.Generator().manual_seed(1000 + step)
    x = torch.randint(0, v, (b, t), generator=g)
    y = torch.randint(0, v, (b, t), generator=g)
    return x, y


class _Odd(nn.Module):
    """Ψ = 5*3 + 3 + 1 = 19: prime, so never divisible by N = 2, 3, 4."""

    def __init__(self):
        super().__init__()
        torch.manual_seed(0)
        self.lin = nn.Linear(5, 3)
        self.scale = nn.Parameter(torch.ones(1))

    def forward(self, x):
        return self.lin(x) * self.scale


def _numel(model):
    return sum(p.numel() for p in {id(p): p for p in model.parameters()}.values())


def _set_fixed_grads(model, step):
    g = torch.Generator().manual_seed(500 + step)
    for p in model.parameters():
        p.grad = torch.randn(p.shape, generator=g)


# ============================================================ 1. flat AdamW (single device)
def test_flat_adamw_matches_torch_adamw_on_one_tensor():
    from minitron.zero import FlatAdamW

    torch.manual_seed(0)
    p0 = torch.randn(1000)
    ref = p0.clone().requires_grad_(True)
    torch_opt = torch.optim.AdamW([ref], lr=1e-2, betas=(0.9, 0.95), eps=1e-8, weight_decay=0.1)
    mine = p0.clone()
    flat = FlatAdamW(mine, betas=(0.9, 0.95), eps=1e-8)
    for step in range(10):
        g = torch.randn(1000, generator=torch.Generator().manual_seed(step))
        ref.grad = g.clone()
        torch_opt.step()
        flat.step(g, lr=1e-2, weight_decay=0.1)
        torch.testing.assert_close(mine, ref.detach(), rtol=0, atol=ADAM_TOL,
                                   msg=f"step {step}")


@pytest.mark.parametrize("tie", [False, True])
def test_zero_single_device_matches_torch_adamw_with_decay_groups(tie):
    """N=1 (no process group): same training as torch.optim.AdamW with the decay/no-decay
    groups, a changing lr and grad clipping."""
    from minitron.zero import ZeroOptimizer

    ref_model, z_model = _tiny_gpt(1, tie), _tiny_gpt(1, tie)
    ref_opt = torch.optim.AdamW(_groups(ref_model), lr=1e-2, betas=(0.9, 0.95), eps=1e-8)
    z_opt = ZeroOptimizer(z_model, _groups(z_model), lr=1e-2, betas=(0.9, 0.95), eps=1e-8,
                          grad_clip=0.5)
    assert z_opt.numel == _numel(z_model)
    for step in range(10):
        lr = 1e-2 * (step + 1) / 10
        for g in ref_opt.param_groups:
            g["lr"] = lr
        for g in z_opt.param_groups:
            g["lr"] = lr
        x, y = _batch(step)
        ref_model(x, y)[1].backward()
        z_model(x, y)[1].backward()
        ref_norm = torch.nn.utils.clip_grad_norm_(ref_model.parameters(), 0.5)
        ref_opt.step()
        z_norm = z_opt.step()
        torch.testing.assert_close(z_norm, ref_norm, rtol=1e-6, atol=1e-6)
        ref_opt.zero_grad()
        z_opt.zero_grad()
        for (n, a), b in zip(ref_model.named_parameters(), z_model.parameters()):
            torch.testing.assert_close(b, a, rtol=0, atol=ADAM_TOL, msg=f"step {step} {n}")


def test_weight_decay_is_masked_per_element():
    """Zero grads: only the decay group may shrink, the no-decay params must not move."""
    from minitron.zero import ZeroOptimizer

    model = _tiny_gpt(2)
    groups = _groups(model, wd=0.5)
    before = {id(p): p.detach().clone() for p in model.parameters()}
    opt = ZeroOptimizer(model, groups, lr=0.1)
    for p in model.parameters():
        p.grad = torch.zeros_like(p)
    opt.step()
    for p in groups[0]["params"]:
        torch.testing.assert_close(p.detach(), before[id(p)] * (1 - 0.1 * 0.5))
    for p in groups[1]["params"]:
        assert torch.equal(p.detach(), before[id(p)])


# ============================================================ 2. sharding (N ranks)
def _shard_worker(rank, world_size, port, model_name, out_path):
    _init(rank, world_size, port)
    try:
        from minitron.zero import ZeroOptimizer

        model = _Odd() if model_name == "odd" else _tiny_gpt(3, tie=True)
        if model_name == "odd":
            groups = [{"params": [model.lin.weight], "weight_decay": 0.1},
                      {"params": [model.lin.bias, model.scale], "weight_decay": 0.0}]
        else:
            groups = _groups(model)
        opt = ZeroOptimizer(model, groups, lr=1e-2, betas=(0.9, 0.95), eps=1e-8)

        psi = _numel(model)
        shard = math.ceil(psi / world_size)
        assert opt.state_numel() == 3 * shard, (
            f"rank {rank}: optimizer state numel {opt.state_numel()} != 3 * ceil({psi}/{world_size})"
        )
        assert opt.master.dtype == torch.float32
        assert opt.adam.exp_avg.dtype == torch.float32

        # same (fake, already "all-reduced") grads on every rank, 10 steps
        for step in range(10):
            _set_fixed_grads(model, step)
            opt.step()
            opt.zero_grad()

        # every rank ends with identical full params
        for p in model.parameters():
            out = [torch.empty_like(p) for _ in range(world_size)]
            dist.all_gather(out, p.detach().contiguous())
            for o in out:
                assert torch.equal(o, out[0]), f"rank {rank}: params differ across ranks"
        if rank == 0:
            torch.save([p.detach().clone() for p in model.parameters()], out_path)
    finally:
        dist.destroy_process_group()


def _single_device_reference(model_name):
    model = _Odd() if model_name == "odd" else _tiny_gpt(3, tie=True)
    if model_name == "odd":
        groups = [{"params": [model.lin.weight], "weight_decay": 0.1},
                  {"params": [model.lin.bias, model.scale], "weight_decay": 0.0}]
    else:
        groups = _groups(model)
    opt = torch.optim.AdamW(groups, lr=1e-2, betas=(0.9, 0.95), eps=1e-8)
    for step in range(10):
        _set_fixed_grads(model, step)
        opt.step()
        opt.zero_grad()
    return [p.detach() for p in model.parameters()]


@pytest.mark.parametrize("model_name", ["odd", "gpt"])
@pytest.mark.parametrize("world_size", [1, 2, 3, 4])
def test_sharded_step_matches_single_device_adamw(world_size, model_name, tmp_path):
    if model_name == "odd":
        assert _numel(_Odd()) % 2 and _numel(_Odd()) % 3, "Ψ must not be divisible by N"
    out = tmp_path / "params.pt"
    _spawn(_shard_worker, world_size, model_name, str(out))
    got = torch.load(out)
    ref = _single_device_reference(model_name)
    for i, (g, r) in enumerate(zip(got, ref)):
        torch.testing.assert_close(g, r, rtol=0, atol=ADAM_TOL, msg=f"param {i}")


# ============================================================ 3. full training run
def _load_ds_and_config():
    from minitron.config import tiny_preset
    from minitron.data import CharDataset

    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        ds = CharDataset("data/input.txt")
    finally:
        os.chdir(cwd)
    mc, tc = tiny_preset(ds.vocab_size)
    return ds, mc, tc


def _train(**kw):
    from train import train

    ds, mc, tc = _load_ds_and_config()
    with contextlib.redirect_stdout(io.StringIO()):
        return train(mc, tc, ds, **kw)


def _train_worker(rank, world_size, port, kw, out_path):
    _init(rank, world_size, port)
    try:
        losses, _ = _train(**kw)
        if rank == 0:
            torch.save(losses, out_path)
    finally:
        dist.destroy_process_group()


def _train_spawned(world_size, kw, path):
    _spawn(_train_worker, world_size, kw, str(path))
    return torch.load(path)


@pytest.mark.parametrize("world_size", [2, 4])
def test_zero1_losses_match_bucket_ddp(world_size, tmp_path):
    ref = _train_spawned(world_size, {"ddp": "bucket"}, tmp_path / "bucket.pt")
    got = _train_spawned(world_size, {"ddp": "bucket", "zero_stage": 1}, tmp_path / "zero.pt")
    d = max(abs(a - b) for a, b in zip(got, ref))
    print(f"\nZeRO-1 DP={world_size} vs BucketDDP: max|Δloss|={d:.2e}")
    assert len(got) == len(ref)
    assert d < LOSS_TOL


def test_zero1_bf16_dp2_matches_mixed_precision_bucket(tmp_path):
    ref = _train_spawned(2, {"ddp": "bucket", "precision": "bf16"}, tmp_path / "mp.pt")
    got = _train_spawned(2, {"ddp": "bucket", "precision": "bf16", "zero_stage": 1},
                         tmp_path / "zero.pt")
    d = max(abs(a - b) for a, b in zip(got, ref))
    print(f"\nZeRO-1 bf16 DP=2 vs MixedPrecisionOptimizer bf16 DP=2: max|Δloss|={d:.2e}")
    assert d < BF16_TOL


def test_zero_rejects_bf16_pure():
    with pytest.raises(AssertionError):
        _train(zero_stage=1, precision="bf16-pure")


# ============================================================ 4. memory_calc
def test_memory_calc_zero_stages_llama2_7b():
    from memory_calc import PRESETS, count_params, zero_memory_bytes

    psi = count_params(PRESETS["llama2-7b"])["total"]
    n = 8
    expected = {0: 16, 1: 4 + 12 / n, 2: 2 + 14 / n, 3: 16 / n}
    for stage, bytes_per_param in expected.items():
        m = zero_memory_bytes(psi, dp=n, zero_stage=stage)
        assert m["total"] == pytest.approx(bytes_per_param * psi)
        assert m["total"] == pytest.approx(m["weights"] + m["grads"] + m["optimizer"])
    assert zero_memory_bytes(psi, 8, 1)["total"] / 1e9 == pytest.approx(37.06, abs=0.01)
    # N=1: every stage is plain DP
    for stage in range(4):
        assert zero_memory_bytes(psi, 1, stage)["total"] == 16 * psi


def test_memory_calc_cli():
    import subprocess

    out = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "memory_calc.py"),
         "--model", "llama2-7b", "--dp", "8", "--zero-stage", "1"],
        capture_output=True, text=True, check=True,
    ).stdout
    assert "37.06" in out


# ============================================================ 5. ZeRO-2 (W2D9)
ZERO2_CAP_MB = 0.001  # tiny cap so the GPT is split into several buckets


def _zero2_worker(rank, world_size, port, model_name, clip, out_path):
    _init(rank, world_size, port)
    try:
        from minitron.dp import BucketDDP
        from minitron.zero import ZeroOptimizer

        def build():
            if model_name == "odd":
                m = _Odd()
                return m, [{"params": [m.lin.weight], "weight_decay": 0.1},
                           {"params": [m.lin.bias, m.scale], "weight_decay": 0.0}]
            m = _tiny_gpt(4, tie=True)
            return m, _groups(m)

        ref_model, ref_groups = build()
        ref_ddp = BucketDDP(ref_model, bucket_cap_mb=ZERO2_CAP_MB)
        ref_opt = torch.optim.AdamW(ref_groups, lr=1e-2, betas=(0.9, 0.95), eps=1e-8)

        z_model, z_groups = build()
        opt = ZeroOptimizer(z_model, z_groups, stage=2, bucket_cap_mb=ZERO2_CAP_MB,
                            lr=1e-2, betas=(0.9, 0.95), eps=1e-8, grad_clip=clip)
        psi = _numel(z_model)
        if model_name == "gpt":
            assert opt.n_buckets > 1, f"expected several buckets, got {opt.n_buckets}"

        norms = []
        for step in range(6):
            if model_name == "odd":
                g = torch.Generator().manual_seed(2000 + step)
                x_all = torch.randn(2 * world_size, 5, generator=g)
                x = x_all[2 * rank : 2 * rank + 2]
                loss_of = lambda m: (m(x) ** 2).mean()
            else:
                xb, yb = _batch(step, b=2 * world_size)
                x, y = xb[2 * rank : 2 * rank + 2], yb[2 * rank : 2 * rank + 2]
                loss_of = lambda m: m(x, y)[1]

            # reference: BucketDDP all-reduce + clip_grad_norm_ + torch AdamW
            loss_of(ref_model).backward()
            ref_ddp.finish_grad_sync()
            ref_norm = torch.nn.utils.clip_grad_norm_(ref_model.parameters(), clip)
            ref_opt.step()
            ref_ddp.zero_grad()

            # ZeRO-2: buckets reduce-scattered during backward, only my grad shard kept
            loss_of(z_model).backward()
            opt.finish_grad_sync()
            for n, p in z_model.named_parameters():
                assert p.grad is None, (
                    f"rank {rank} step {step}: {n}.grad still holds the full gradient "
                    "after finish_grad_sync()"
                )
            held = opt.grad_shard_numel()
            assert held <= math.ceil(psi / world_size) + opt.n_buckets, (
                f"rank {rank}: holds {held} grad elements, Ψ={psi}, N={world_size}"
            )
            total = torch.tensor(held)
            dist.all_reduce(total)
            assert psi <= total.item() <= psi + world_size * opt.n_buckets, (
                f"grad shards cover {total.item()} elements in total, Ψ={psi}"
            )

            z_norm = opt.step()
            opt.zero_grad()

            torch.testing.assert_close(z_norm, ref_norm, rtol=1e-5, atol=1e-6,
                                       msg=f"rank {rank} step {step}: grad norm")
            for (n, a), b in zip(ref_model.named_parameters(), z_model.parameters()):
                torch.testing.assert_close(b, a, rtol=0, atol=LOSS_TOL,
                                           msg=f"rank {rank} step {step} {n}")
            norms.append(z_norm.item())

        # every rank must see the same global norm
        t = torch.tensor(norms)
        gathered = [torch.empty_like(t) for _ in range(world_size)]
        dist.all_gather(gathered, t)
        for o in gathered:
            assert torch.equal(o, t), f"rank {rank}: grad norms differ across ranks"
        if rank == 0:
            torch.save(norms, out_path)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("model_name", ["odd", "gpt"])
@pytest.mark.parametrize("world_size", [1, 2, 3, 4])
def test_zero2_step_matches_bucket_ddp(world_size, model_name, tmp_path):
    """Sharded grad norm == DDP norm, params after each step == BucketDDP + AdamW."""
    _spawn(_zero2_worker, world_size, model_name, 0.1, str(tmp_path / "norms.pt"))


def test_zero2_clipping_is_active(tmp_path):
    """Clip far below the norm: the clip coefficient must come from the *global* norm."""
    out = tmp_path / "norms.pt"
    _spawn(_zero2_worker, 2, "gpt", 1e-3, str(out))
    assert min(torch.load(out)) > 1e-3


@pytest.mark.parametrize("world_size", [2, 4])
def test_zero2_losses_match_bucket_ddp(world_size, tmp_path):
    ref = _train_spawned(world_size, {"ddp": "bucket"}, tmp_path / "bucket.pt")
    got = _train_spawned(world_size, {"ddp": "bucket", "zero_stage": 2}, tmp_path / "zero.pt")
    d = max(abs(a - b) for a, b in zip(got, ref))
    print(f"\nZeRO-2 DP={world_size} vs BucketDDP: max|Δloss|={d:.2e}")
    assert len(got) == len(ref)
    assert d < LOSS_TOL


def test_zero2_grad_accum_dp2_matches_bucket_ddp(tmp_path):
    ref = _train_spawned(2, {"ddp": "bucket", "grad_accum": 2}, tmp_path / "bucket.pt")
    got = _train_spawned(2, {"ddp": "bucket", "grad_accum": 2, "zero_stage": 2},
                         tmp_path / "zero.pt")
    d = max(abs(a - b) for a, b in zip(got, ref))
    print(f"\nZeRO-2 DP=2 grad_accum=2 vs BucketDDP: max|Δloss|={d:.2e}")
    assert d < LOSS_TOL


# ============================================================ 6. ZeRO-3 (W2D10-12)
def _zero3_forward_worker(rank, world_size, port, tie, out_path):
    _init(rank, world_size, port)
    try:
        from minitron.zero import ZeroOptimizer

        ref = _tiny_gpt(5, tie)
        z_model = _tiny_gpt(5, tie)
        opt = ZeroOptimizer(z_model, _groups(z_model), stage=3, lr=1e-2)
        for u in opt.units:
            assert not u.materialized, f"rank {rank}: unit {u.name} gathered after __init__"

        x, y = _batch(0)
        with torch.no_grad():
            ref_logits = ref(x)[0]
            got = z_model(x)[0]
        torch.testing.assert_close(got, ref_logits, rtol=0, atol=1e-6)

        # with autograd on: every unit is freed again once the forward is over, even
        # though autograd saved the full weights for backward
        opt.trace.clear()
        _, loss = z_model(x, y)
        for u in opt.units:
            assert not u.materialized, f"rank {rank}: {u.name} still materialized after forward"
            assert u.refs == 0
        peak = max(n for _, _, n in opt.trace)
        largest = max(u.padded + sum(d.padded for d in u.deps) for u in opt.units)
        assert peak <= largest, f"rank {rank}: {peak} gathered elements alive, largest unit {largest}"
        gathered = [name for ev, name, _ in opt.trace if ev == "gather"]
        assert len(gathered) >= len(opt.units)
        loss.backward()
        opt.finish_grad_sync()
        for u in opt.units:
            assert not u.materialized, f"rank {rank}: {u.name} still materialized after backward"
            assert all(p.grad is None for p in u.params), f"{u.name}: full grads kept"
        assert opt.state_numel() == 3 * opt.shards_numel()
        assert opt.shards_numel() == sum(math.ceil(u.numel / world_size) for u in opt.units)
        if rank == 0:
            torch.save(gathered, out_path)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("tie", [False, True])
@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_zero3_forward_matches_reference_and_frees_units(world_size, tie, tmp_path):
    _spawn(_zero3_forward_worker, world_size, tie, str(tmp_path / "trace.pt"))


def _zero3_step_worker(rank, world_size, port, model_name, prefetch, out_path):
    _init(rank, world_size, port)
    try:
        from minitron.dp import BucketDDP
        from minitron.zero import ZeroOptimizer

        def build():
            if model_name == "odd":
                m = _Odd()
                return m, [{"params": [m.lin.weight], "weight_decay": 0.1},
                           {"params": [m.lin.bias, m.scale], "weight_decay": 0.0}]
            m = _tiny_gpt(4, tie=model_name == "gpt_tied")
            return m, _groups(m)

        ref_model, ref_groups = build()
        ref_ddp = BucketDDP(ref_model, bucket_cap_mb=ZERO2_CAP_MB)
        ref_opt = torch.optim.AdamW(ref_groups, lr=1e-2, betas=(0.9, 0.95), eps=1e-8)
        z_model, z_groups = build()
        opt = ZeroOptimizer(z_model, z_groups, stage=3, lr=1e-2, betas=(0.9, 0.95),
                            eps=1e-8, grad_clip=0.1, prefetch=prefetch)

        norms = []
        for step in range(6):
            if model_name == "odd":
                g = torch.Generator().manual_seed(2000 + step)
                x = torch.randn(2 * world_size, 5, generator=g)[2 * rank : 2 * rank + 2]
                loss_of = lambda m: (m(x) ** 2).mean()
            else:
                xb, yb = _batch(step, b=2 * world_size)
                x, y = xb[2 * rank : 2 * rank + 2], yb[2 * rank : 2 * rank + 2]
                loss_of = lambda m: m(x, y)[1]

            loss_of(ref_model).backward()
            ref_ddp.finish_grad_sync()
            ref_grads = {n: p.grad.clone() for n, p in ref_model.named_parameters()}
            ref_norm = torch.nn.utils.clip_grad_norm_(ref_model.parameters(), 0.1)
            ref_opt.step()
            ref_ddp.zero_grad()

            loss_of(z_model).backward()
            opt.finish_grad_sync()
            if step == 0:
                full = opt.full_grads()
                for n, q in z_model.named_parameters():
                    torch.testing.assert_close(full[id(q)], ref_grads[n], rtol=0, atol=1e-6,
                                               msg=f"rank {rank}: re-gathered grad {n}")
            z_norm = opt.step()
            opt.zero_grad()
            torch.testing.assert_close(z_norm, ref_norm, rtol=1e-5, atol=1e-6,
                                       msg=f"rank {rank} step {step}: grad norm")
            with opt.summon_full_params():
                for (n, a), b in zip(ref_model.named_parameters(), z_model.parameters()):
                    torch.testing.assert_close(b, a, rtol=0, atol=LOSS_TOL,
                                               msg=f"rank {rank} step {step} {n}")
            norms.append(z_norm.item())
        if rank == 0:
            torch.save(norms, out_path)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("model_name", ["odd", "gpt", "gpt_tied"])
@pytest.mark.parametrize("world_size", [1, 2, 3, 4])
def test_zero3_step_matches_bucket_ddp(world_size, model_name, tmp_path):
    _spawn(_zero3_step_worker, world_size, model_name, False, str(tmp_path / "n.pt"))


@pytest.mark.parametrize("world_size", [2, 4])
def test_zero3_prefetch_matches_bucket_ddp(world_size, tmp_path):
    _spawn(_zero3_step_worker, world_size, "gpt_tied", True, str(tmp_path / "n.pt"))


def _train_grads_worker(rank, world_size, port, kw, out_path):
    _init(rank, world_size, port)
    try:
        losses, grads = _train(**kw)
        if rank == 0:
            torch.save({"losses": losses, "grads": grads}, out_path)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_zero3_losses_match_bucket_ddp(world_size, tmp_path):
    ref = _train_spawned(world_size, {"ddp": "bucket"}, tmp_path / "bucket.pt")
    got = _train_spawned(world_size, {"ddp": "bucket", "zero_stage": 3}, tmp_path / "zero.pt")
    d = max(abs(a - b) for a, b in zip(got, ref))
    print(f"\nZeRO-3 DP={world_size} vs BucketDDP: max|Δloss|={d:.2e}")
    assert len(got) == len(ref)
    assert d < LOSS_TOL


@pytest.mark.parametrize("stage", [2, 3])
def test_zero_step1_grads_regathered_match_golden(stage, tmp_path):
    import json

    golden = ROOT / "tests" / "golden"
    g_grads = torch.load(golden / "grads_step1.pt")
    with open(golden / "losses.json") as f:
        g_losses = json.load(f)
    out = tmp_path / "res.pt"
    _spawn(_train_grads_worker, 2, {"ddp": "bucket", "zero_stage": stage}, str(out))
    res = torch.load(out)
    assert set(res["grads"]) == set(g_grads)
    for n, g in g_grads.items():
        d = (res["grads"][n] - g).abs().max().item()
        assert d <= 1e-6, f"ZeRO-{stage}: step-1 grad {n} |diff| {d:.2e}"
    d = max(abs(a - b) for a, b in zip(res["losses"], g_losses))
    assert d < LOSS_TOL, f"ZeRO-{stage}: max|Δloss| vs golden {d:.2e}"


def test_zero3_grad_accum_dp2_matches_bucket_ddp(tmp_path):
    ref = _train_spawned(2, {"ddp": "bucket", "grad_accum": 2}, tmp_path / "bucket.pt")
    got = _train_spawned(2, {"ddp": "bucket", "grad_accum": 2, "zero_stage": 3},
                         tmp_path / "zero.pt")
    d = max(abs(a - b) for a, b in zip(got, ref))
    print(f"\nZeRO-3 DP=2 grad_accum=2 vs BucketDDP: max|Δloss|={d:.2e}")
    assert d < LOSS_TOL


def test_zero3_bf16_dp2_matches_mixed_precision_bucket(tmp_path):
    ref = _train_spawned(2, {"ddp": "bucket", "precision": "bf16"}, tmp_path / "mp.pt")
    got = _train_spawned(2, {"ddp": "bucket", "precision": "bf16", "zero_stage": 3},
                         tmp_path / "zero.pt")
    d = max(abs(a - b) for a, b in zip(got, ref))
    print(f"\nZeRO-3 bf16 DP=2 vs MixedPrecisionOptimizer bf16 DP=2: max|Δloss|={d:.2e}")
    assert d < BF16_TOL
