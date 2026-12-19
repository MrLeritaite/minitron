import sys
from pathlib import Path

import pytest
import torch

from minitron.config import ModelConfig
from minitron.layers import Attention, SwiGLU

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from tp_sim import run_sharded, shard_attention, shard_swiglu  # noqa: E402

ATOL = 1e-10
TPS = [1, 2, 4]


def cfg(**kw):
    base = dict(vocab_size=256, hidden=64, n_layers=1, n_heads=8, n_kv_heads=4,
                ffn_hidden=192, max_seq_len=16)
    base.update(kw)
    return ModelConfig(**base)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def close(a, b):
    torch.testing.assert_close(a, b, atol=ATOL, rtol=0)


def fwd_bwd(fn, x, gy):
    x = x.clone().requires_grad_(True)
    y = fn(x)
    (y * gy).sum().backward()
    return y, x.grad


def chunk(t, tp, r, dim):
    return t.chunk(tp, dim=dim)[r]


# ---------------------------------------------------------------- SwiGLU
@pytest.mark.parametrize("tp", TPS)
def test_mlp_shard_weights_are_slices(tp):
    c = cfg()
    ref = SwiGLU(c.hidden, c.ffn_hidden).double()
    shards = shard_swiglu(ref, tp)
    assert len(shards) == tp
    for r, s in enumerate(shards):
        close(s.w1.weight, chunk(ref.w1.weight, tp, r, 0))
        close(s.w3.weight, chunk(ref.w3.weight, tp, r, 0))
        close(s.w2.weight, chunk(ref.w2.weight, tp, r, 1))


@pytest.mark.parametrize("tp", TPS)
def test_mlp_forward_matches_reference(tp):
    c = cfg()
    ref = SwiGLU(c.hidden, c.ffn_hidden).double()
    x = torch.randn(2, 8, c.hidden, dtype=torch.float64)
    close(run_sharded(shard_swiglu(ref, tp), x), ref(x))


@pytest.mark.parametrize("tp", TPS)
def test_mlp_grads_match_reference_slices(tp):
    c = cfg()
    ref = SwiGLU(c.hidden, c.ffn_hidden).double()
    shards = shard_swiglu(ref, tp)
    x = torch.randn(2, 8, c.hidden, dtype=torch.float64)
    gy = torch.randn_like(x)

    _, gx_tp = fwd_bwd(lambda t: run_sharded(shards, t), x, gy)
    assert all(p.grad is None for p in ref.parameters()), "shards must own their weights"
    _, gx_ref = fwd_bwd(ref, x, gy)

    close(gx_tp, gx_ref)
    for r, s in enumerate(shards):
        close(s.w1.weight.grad, chunk(ref.w1.weight.grad, tp, r, 0))
        close(s.w3.weight.grad, chunk(ref.w3.weight.grad, tp, r, 0))
        close(s.w2.weight.grad, chunk(ref.w2.weight.grad, tp, r, 1))


def test_mlp_shards_do_not_share_storage_with_reference():
    c = cfg()
    ref = SwiGLU(c.hidden, c.ffn_hidden).double()
    before = ref.w1.weight.detach().clone()
    shards = shard_swiglu(ref, 2)
    with torch.no_grad():
        for s in shards:
            for p in s.parameters():
                p.add_(1.0)
    close(ref.w1.weight, before)


def test_mlp_indivisible_ffn_raises():
    c = cfg(ffn_hidden=190)
    ref = SwiGLU(c.hidden, c.ffn_hidden)
    with pytest.raises((ValueError, AssertionError)):
        shard_swiglu(ref, 4)


# ---------------------------------------------------------------- Attention
def make_attn(c):
    return Attention(c, use_sdpa=True).double()


def kv_start(r, tp, n_kv):
    return r * n_kv // tp


def kv_rows(w, start, n, hd):
    return w[start * hd:(start + n) * hd]


@pytest.mark.parametrize("tp", TPS)
def test_attention_shard_weights_are_slices(tp):
    c = cfg()
    ref = make_attn(c)
    hd = c.hidden // c.n_heads
    n_kv = c.n_kv_heads // tp
    shards = shard_attention(ref, tp)
    assert len(shards) == tp
    for r, s in enumerate(shards):
        close(s.wq.weight, chunk(ref.wq.weight, tp, r, 0))
        close(s.wo.weight, chunk(ref.wo.weight, tp, r, 1))
        j = kv_start(r, tp, c.n_kv_heads)
        close(s.wk.weight, kv_rows(ref.wk.weight, j, n_kv, hd))
        close(s.wv.weight, kv_rows(ref.wv.weight, j, n_kv, hd))


@pytest.mark.parametrize("tp", TPS)
def test_attention_forward_matches_reference(tp):
    c = cfg()
    ref = make_attn(c)
    x = torch.randn(2, 12, c.hidden, dtype=torch.float64)
    close(run_sharded(shard_attention(ref, tp), x), ref(x))


@pytest.mark.parametrize("tp", TPS)
def test_attention_grads_match_reference_slices(tp):
    c = cfg()
    ref = make_attn(c)
    hd = c.hidden // c.n_heads
    n_kv = c.n_kv_heads // tp
    shards = shard_attention(ref, tp)
    x = torch.randn(2, 12, c.hidden, dtype=torch.float64)
    gy = torch.randn_like(x)

    _, gx_tp = fwd_bwd(lambda t: run_sharded(shards, t), x, gy)
    assert all(p.grad is None for p in ref.parameters()), "shards must own their weights"
    _, gx_ref = fwd_bwd(ref, x, gy)

    close(gx_tp, gx_ref)
    for r, s in enumerate(shards):
        close(s.wq.weight.grad, chunk(ref.wq.weight.grad, tp, r, 0))
        close(s.wo.weight.grad, chunk(ref.wo.weight.grad, tp, r, 1))
        j = kv_start(r, tp, c.n_kv_heads)
        close(s.wk.weight.grad, kv_rows(ref.wk.weight.grad, j, n_kv, hd))
        close(s.wv.weight.grad, kv_rows(ref.wv.weight.grad, j, n_kv, hd))


def test_attention_indivisible_heads_raises():
    c = cfg()
    with pytest.raises((ValueError, AssertionError)):
        shard_attention(make_attn(c), 3)


# Tiny config (heads=4, kv=2) at TP=4: more ranks than kv heads.
# Either refuse it, or replicate kv heads; if replicated, the grads of the
# copies of one kv head must add up to the reference grad of that head.
def test_attention_tp_larger_than_kv_heads():
    c = cfg(hidden=128, n_heads=4, n_kv_heads=2, ffn_hidden=384)
    ref = make_attn(c)
    tp = 4
    try:
        shards = shard_attention(ref, tp)
    except (ValueError, AssertionError):
        return

    hd = c.hidden // c.n_heads
    x = torch.randn(2, 12, c.hidden, dtype=torch.float64)
    gy = torch.randn_like(x)
    y_tp, gx_tp = fwd_bwd(lambda t: run_sharded(shards, t), x, gy)
    y_ref, gx_ref = fwd_bwd(ref, x, gy)
    close(y_tp, y_ref)
    close(gx_tp, gx_ref)

    for name in ("wk", "wv"):
        summed = {}
        for r, s in enumerate(shards):
            w = getattr(s, name).weight
            j = kv_start(r, tp, c.n_kv_heads)
            close(w, kv_rows(getattr(ref, name).weight, j, 1, hd))
            summed[j] = summed.get(j, 0) + w.grad
        for j, g in summed.items():
            close(g, kv_rows(getattr(ref, name).weight.grad, j, 1, hd))
