import contextlib
import io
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

BF16_GOLDEN_TOL = 0.05
DP_BF16_TOL = 5e-3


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


def _batch(seed=0, b=4, t=16, v=17):
    g = torch.Generator().manual_seed(seed)
    x = torch.randint(0, v, (b, t), generator=g)
    y = torch.randint(0, v, (b, t), generator=g)
    return x, y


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


def _golden_losses():
    with open(GOLDEN / "losses.json") as f:
        return json.load(f)


def _train(**kw):
    from train import train

    ds, mc, tc = _load_ds_and_config()
    with contextlib.redirect_stdout(io.StringIO()):
        return train(mc, tc, ds, **kw)


def _max_abs_diff(a, b):
    assert len(a) == len(b)
    return max(abs(x - y) for x, y in zip(a, b))


# ============================================================ why masters exist
def test_bf16_swallows_small_updates():
    one = torch.tensor(1.0, dtype=torch.bfloat16)
    assert one + 1e-3 == one
    assert torch.tensor(1.0) + 1e-3 != torch.tensor(1.0)


# ============================================================ MixedPrecisionOptimizer unit tests
def test_init_casts_params_and_keeps_exact_fp32_masters():
    from minitron.mixed_precision import MixedPrecisionOptimizer

    model = _tiny_gpt(0)
    ref = {n: p.detach().clone() for n, p in model.named_parameters()}
    opt = MixedPrecisionOptimizer(model, torch.optim.AdamW, lr=1e-3)

    for p in model.parameters():
        assert p.dtype == torch.bfloat16
    masters = opt.masters()
    assert len(masters) == len(ref)
    for m in masters:
        assert m.dtype == torch.float32
    for (n, _), m in zip(model.named_parameters(), masters):
        assert torch.equal(m, ref[n]), f"master of {n} is not the fp32 init"


def test_buffers_stay_fp32():
    from minitron.mixed_precision import MixedPrecisionOptimizer

    model = _tiny_gpt(0)
    MixedPrecisionOptimizer(model, torch.optim.AdamW, lr=1e-3)
    for n, b in model.named_buffers():
        assert b.dtype == torch.float32, f"buffer {n} was cast to {b.dtype}"


def test_step_updates_masters_in_fp32_and_copies_back_to_bf16():
    from minitron.mixed_precision import MixedPrecisionOptimizer

    model = _tiny_gpt(0)
    opt = MixedPrecisionOptimizer(model, torch.optim.AdamW, grad_clip=1.0, lr=1e-2)
    before = [m.detach().clone() for m in opt.masters()]
    x, y = _batch()
    _, loss = model(x, y)
    assert loss.dtype == torch.float32, "the loss must be computed in fp32"
    loss.backward()
    for p in model.parameters():
        assert p.grad.dtype == torch.bfloat16
    grad_norm = opt.step()
    assert torch.isfinite(grad_norm)

    for p, m, m0 in zip(model.parameters(), opt.masters(), before):
        assert not torch.equal(m, m0), "master did not move"
        assert m.grad.dtype == torch.float32
        assert torch.equal(p, m.to(torch.bfloat16)), "param is not the rounded master"
        st = opt.optimizer.state[m]
        assert st["exp_avg"].dtype == torch.float32
        assert st["exp_avg_sq"].dtype == torch.float32


def test_param_groups_are_forwarded_to_the_inner_optimizer():
    from minitron.mixed_precision import MixedPrecisionOptimizer

    model = _tiny_gpt(0)
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    groups = [{"params": decay, "weight_decay": 0.1}, {"params": no_decay, "weight_decay": 0.0}]
    opt = MixedPrecisionOptimizer(model, torch.optim.AdamW, groups, lr=1e-3)
    assert [g["weight_decay"] for g in opt.param_groups] == [0.1, 0.0]
    assert [len(g["params"]) for g in opt.param_groups] == [len(decay), len(no_decay)]
    for g in opt.param_groups:
        g["lr"] = 5e-4
    assert all(g["lr"] == 5e-4 for g in opt.optimizer.param_groups)


def test_tied_weights_share_one_master():
    from minitron.mixed_precision import MixedPrecisionOptimizer

    model = _tiny_gpt(0, tie=True)
    opt = MixedPrecisionOptimizer(model, torch.optim.AdamW, lr=1e-3)
    assert len(opt.masters()) == len(list(model.parameters()))
    x, y = _batch()
    model(x, y)[1].backward()
    opt.step()
    assert model.lm_head.weight is model.transformer.wte.weight


def test_zero_grad_clears_model_and_master_grads():
    from minitron.mixed_precision import MixedPrecisionOptimizer

    model = _tiny_gpt(0)
    opt = MixedPrecisionOptimizer(model, torch.optim.AdamW, lr=1e-3)
    x, y = _batch()
    model(x, y)[1].backward()
    opt.step()
    opt.zero_grad()
    assert all(p.grad is None for p in model.parameters())
    assert all(m.grad is None for m in opt.masters())

    model(x, y)[1].backward()
    views = [p.grad for p in model.parameters()]
    opt.step()
    opt.zero_grad(set_to_none=False)
    for p, g in zip(model.parameters(), views):
        assert p.grad is g, "set_to_none=False must zero in place"
        assert not p.grad.any()
    assert all(m.grad is None for m in opt.masters())


def test_masters_keep_updates_that_bf16_drops():
    from minitron.mixed_precision import MixedPrecisionOptimizer, cast_params

    lr = 1e-5  # Adam's first steps move each weight by ~lr: far below bf16 spacing near 1
    x, y = _batch()

    pure = _tiny_gpt(0)
    cast_params(pure, torch.bfloat16)
    opt_pure = torch.optim.AdamW(pure.parameters(), lr=lr, weight_decay=0.0)
    w_pure0 = pure.transformer.ln_f.weight.detach().clone()

    mixed = _tiny_gpt(0)
    opt_mixed = MixedPrecisionOptimizer(mixed, torch.optim.AdamW, lr=lr, weight_decay=0.0)
    master = opt_mixed._master_of[id(mixed.transformer.ln_f.weight)]
    m0 = master.detach().clone()

    for _ in range(5):
        pure(x, y)[1].backward()
        opt_pure.step()
        opt_pure.zero_grad()
        mixed(x, y)[1].backward()
        opt_mixed.step()
        opt_mixed.zero_grad()

    assert torch.equal(pure.transformer.ln_f.weight, w_pure0), "bf16-pure RMSNorm weight moved"
    assert (master - m0).abs().max() > 0, "the fp32 master should have accumulated the updates"


# ============================================================ training runs vs golden
def test_fp32_is_still_bit_identical_to_golden():
    losses, _ = _train(precision="fp32")
    assert losses == _golden_losses()


def test_bf16_close_to_golden_and_pure_bf16_worse():
    golden = _golden_losses()
    bf16, grads = _train(precision="bf16")
    pure, _ = _train(precision="bf16-pure")
    d_bf16 = _max_abs_diff(bf16, golden)
    d_pure = _max_abs_diff(pure, golden)
    print(f"\nmax|Δloss| vs fp32 golden: bf16={d_bf16:.5f}  bf16-pure={d_pure:.5f}")
    print(f"final loss: fp32={golden[-1]:.5f}  bf16={bf16[-1]:.5f}  bf16-pure={pure[-1]:.5f}")
    assert all(g.dtype == torch.bfloat16 for g in grads.values())
    assert d_bf16 < BF16_GOLDEN_TOL
    assert d_pure > d_bf16, "bf16-pure should deviate more than bf16 + fp32 masters"
    assert pure[-1] > bf16[-1], "bf16-pure should end at a worse loss"


def _train_dp_worker(rank, world_size, port, ddp, out_path):
    _init(rank, world_size, port)
    try:
        losses, _ = _train(precision="bf16", ddp=ddp)
        if rank == 0:
            torch.save(losses, out_path)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("ddp", ["naive", "bucket"])
def test_bf16_dp2_matches_bf16_dp1(ddp, tmp_path):
    ref, _ = _train(precision="bf16")
    out = tmp_path / f"bf16_dp2_{ddp}.pt"
    _spawn(_train_dp_worker, 2, ddp, str(out))
    losses = torch.load(out)
    d = _max_abs_diff(losses, ref)
    print(f"\nbf16 DP=2 ({ddp}) vs bf16 DP=1: max|Δloss|={d:.6f}")
    assert d < DP_BF16_TOL


# ============================================================ memory accounting
def test_memory_calc_is_16_bytes_per_param():
    from memory_calc import state_memory_bytes

    s = state_memory_bytes(1)
    assert (s["weights"], s["grads"], s["master"], s["adam_m"], s["adam_v"]) == (2, 2, 4, 4, 4)
    assert s["total"] == 16
