"""Day 3 tests: minitron/config.py and minitron/layers.py.

Run:  .venv/bin/pytest tests/test_layers.py -v

Only the INTERFACE is fixed here; the math is yours.

    minitron/config.py
        @dataclass ModelConfig(vocab_size, hidden, n_layers, n_heads, n_kv_heads, ffn_hidden,
                               max_seq_len, rope_theta=10000.0, norm_eps=1e-5, tie_embeddings=False)
            raises ValueError for head counts that can't work

    minitron/layers.py
        Embedding(vocab_size, hidden)               forward(token_ids) -> (*ids.shape, hidden)
        RMSNorm(hidden, eps=1e-5)                   forward(x) -> same shape and dtype as x
        RoPE(head_dim, max_seq_len, theta=10000.0)  forward(x, positions) -> same shape as x
            x: (batch, seq, heads, head_dim)   positions: LongTensor (seq,)

The RoPE tests hold for both pairing conventions (interleaved or half-split) — pick one
and write down which in your notes.
"""
import math

import pytest
import torch
import torch.nn.functional as F

from minitron.config import ModelConfig
from minitron.layers import Embedding, RMSNorm, RoPE

torch.manual_seed(0)


# ---------------------------------------------------------------- ModelConfig
def test_config_defaults():
    c = ModelConfig(vocab_size=100, hidden=64, n_layers=2, n_heads=4, n_kv_heads=2,
                    ffn_hidden=172, max_seq_len=32)
    assert c.rope_theta == 10000.0
    assert c.norm_eps == 1e-5
    assert c.tie_embeddings is False


@pytest.mark.parametrize("hidden, n_heads, n_kv_heads", [(64, 5, 5), (64, 4, 3)])
def test_config_rejects_bad_heads(hidden, n_heads, n_kv_heads):
    with pytest.raises(ValueError):
        ModelConfig(vocab_size=100, hidden=hidden, n_layers=1, n_heads=n_heads,
                    n_kv_heads=n_kv_heads, ffn_hidden=128, max_seq_len=16)


# ---------------------------------------------------------------- Embedding
def test_embedding_is_a_single_parameter_matrix():
    emb = Embedding(100, 32)
    params = list(emb.parameters())
    assert len(params) == 1 and params[0].shape == (100, 32)
    assert not any(isinstance(m, torch.nn.Embedding) for m in emb.modules())   # W3 shards this by vocab


def test_embedding_shape_and_lookup():
    emb = Embedding(100, 32)
    ids = torch.randint(0, 100, (4, 7))
    out = emb(ids)
    assert out.shape == (4, 7, 32)
    w = next(emb.parameters())
    assert torch.equal(out[2, 3], w[ids[2, 3]])


def test_embedding_init_std():
    w = next(Embedding(50_000, 64).parameters())
    assert w.std().item() == pytest.approx(0.02, rel=0.05)
    assert abs(w.mean().item()) < 1e-3


def test_embedding_grad_only_on_used_rows():
    emb = Embedding(10, 8)
    emb(torch.tensor([[1, 3, 3]])).sum().backward()
    g = next(emb.parameters()).grad
    used = g.abs().sum(dim=1) != 0
    assert used.tolist() == [i in (1, 3) for i in range(10)]
    assert torch.allclose(g[3], 2 * g[1])          # row 3 appears twice


# ---------------------------------------------------------------- RMSNorm
def test_rmsnorm_params():
    n = RMSNorm(64)
    params = list(n.parameters())
    assert len(params) == 1 and params[0].shape == (64,)
    assert torch.all(params[0] == 1)


def test_rmsnorm_output_has_unit_rms():
    x = torch.randn(4, 10, 64) * 7 + 3
    y = RMSNorm(64)(x)
    assert y.shape == x.shape
    rms = y.pow(2).mean(-1).sqrt()
    assert torch.allclose(rms, torch.ones_like(rms), atol=1e-3)


def test_rmsnorm_matches_torch():
    n = RMSNorm(64, eps=1e-6)
    with torch.no_grad():
        next(n.parameters()).uniform_(0.5, 1.5)
    x = torch.randn(3, 5, 64)
    ref = F.rms_norm(x, (64,), weight=next(n.parameters()), eps=1e-6)
    assert torch.allclose(n(x), ref, atol=1e-6)


def test_rmsnorm_scale_invariant():
    n = RMSNorm(64)
    x = torch.randn(2, 64)
    assert torch.allclose(n(x), n(10 * x), atol=1e-5)


def test_rmsnorm_bf16_keeps_dtype_and_is_accurate():
    n = RMSNorm(64)
    x = torch.randn(4, 64) * 100
    y = n(x.bfloat16())
    assert y.dtype == torch.bfloat16
    ref = F.rms_norm(x.bfloat16().float(), (64,), weight=next(n.parameters()), eps=n.eps if hasattr(n, "eps") else 1e-5)
    assert torch.allclose(y.float(), ref, atol=2e-2)   # i.e. you computed in fp32, then cast


# ---------------------------------------------------------------- RoPE
HD = 16


def rope_one(rope, v, pos):
    """Apply RoPE to a single head vector v (head_dim,) at an integer position."""
    return rope(v.view(1, 1, 1, -1), torch.tensor([pos]))[0, 0, 0]


def test_rope_has_no_trainable_params():
    assert sum(p.numel() for p in RoPE(HD, 64).parameters()) == 0


def test_rope_shape_and_dtype():
    x = torch.randn(2, 8, 4, HD)
    y = RoPE(HD, 64)(x, torch.arange(8))
    assert y.shape == x.shape and y.dtype == x.dtype


def test_rope_position_zero_is_identity():
    rope = RoPE(HD, 64)
    v = torch.randn(HD)
    assert torch.allclose(rope_one(rope, v, 0), v, atol=1e-6)


def test_rope_actually_rotates():
    rope = RoPE(HD, 64)
    v = torch.randn(HD)
    assert not torch.allclose(rope_one(rope, v, 1), v, atol=1e-3)


def test_rope_preserves_norm():
    rope = RoPE(HD, 512)
    x = torch.randn(2, 300, 3, HD)
    y = rope(x, torch.arange(300))
    assert torch.allclose(y.norm(dim=-1), x.norm(dim=-1), atol=1e-4)


@pytest.mark.parametrize("m, n, shift", [(5, 2, 10), (0, 7, 33), (40, 40, 3), (3, 60, 1)])
def test_rope_relative_position(m, n, shift):
    rope = RoPE(HD, 128)
    q, k = torch.randn(HD), torch.randn(HD)
    d1 = rope_one(rope, q, m) @ rope_one(rope, k, n)
    d2 = rope_one(rope, q, m + shift) @ rope_one(rope, k, n + shift)
    assert d1.item() == pytest.approx(d2.item(), abs=1e-4)


def test_rope_same_rotation_for_every_batch_and_head():
    rope = RoPE(HD, 64)
    v = torch.randn(HD)
    x = v.expand(3, 5, 4, HD).contiguous()
    y = rope(x, torch.arange(5))
    assert torch.allclose(y, y[0:1, :, 0:1, :].expand_as(y), atol=1e-6)


def test_rope_uses_positions_argument():
    rope = RoPE(HD, 64)
    x = torch.randn(1, 4, 2, HD)
    a = rope(x, torch.arange(4))
    b = rope(x, torch.arange(10, 14))
    assert not torch.allclose(a, b, atol=1e-3)
    assert torch.allclose(rope(x[:, 2:3], torch.tensor([2])), a[:, 2:3], atol=1e-6)


def test_rope_theta_matters():
    v = torch.randn(HD)
    a = rope_one(RoPE(HD, 64, theta=10_000.0), v, 5)
    b = rope_one(RoPE(HD, 64, theta=500_000.0), v, 5)
    assert not torch.allclose(a, b, atol=1e-3)
    assert a.norm().item() == pytest.approx(b.norm().item(), rel=1e-5)
