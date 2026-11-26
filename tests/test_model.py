"""Day 4 tests: Attention + SwiGLU (minitron/layers.py), Block + GPT (minitron/model.py).

Run:  .venv/bin/pytest tests/test_model.py -v

Only the INTERFACE is fixed here; the math is yours.

    minitron/layers.py
        Attention(cfg: ModelConfig, use_sdpa=False)
            submodules wq, wk, wv, wo: nn.Linear, bias=False
            forward(x, positions=None) -> same shape as x      x: (batch, seq, hidden)
                positions: LongTensor (seq,); None means 0..seq-1
            use_sdpa=False -> attention math written by hand
            use_sdpa=True  -> F.scaled_dot_product_attention(..., is_causal=True)
            KV-head grouping convention (Llama's): query head i reads kv head i // (n_heads // n_kv_heads)
        SwiGLU(hidden, ffn_hidden)
            submodules w1, w2, w3: nn.Linear, bias=False
            forward(x) -> same shape as x

    minitron/model.py
        Block(cfg, use_sdpa=False)    forward(x, positions=None) -> same shape as x
        GPT(cfg, use_sdpa=False)      forward(tokens, targets=None) -> (logits, loss)
            tokens, targets: LongTensor (batch, seq)
            logits: (batch, seq, vocab_size); loss: scalar mean cross-entropy, or None without targets
            cfg.tie_embeddings=True -> lm_head shares the embedding weight (one Parameter)
"""
import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

from minitron.config import ModelConfig
from minitron.layers import Attention, SwiGLU
from minitron.model import GPT, Block

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from memory_calc import ModelSpec, count_params  # noqa: E402


def cfg(**kw):
    base = dict(vocab_size=256, hidden=64, n_layers=2, n_heads=4, n_kv_heads=2,
                ffn_hidden=172, max_seq_len=32)
    base.update(kw)
    return ModelConfig(**base)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


# ---------------------------------------------------------------- Attention
def test_attention_shape_and_no_bias():
    c = cfg()
    attn = Attention(c)
    hd = c.hidden // c.n_heads
    assert attn.wq.weight.shape == (c.n_heads * hd, c.hidden)
    assert attn.wk.weight.shape == (c.n_kv_heads * hd, c.hidden)
    assert attn.wv.weight.shape == (c.n_kv_heads * hd, c.hidden)
    assert attn.wo.weight.shape == (c.hidden, c.n_heads * hd)
    assert all(m.bias is None for m in (attn.wq, attn.wk, attn.wv, attn.wo))
    x = torch.randn(3, 10, c.hidden)
    assert attn(x).shape == x.shape


@pytest.mark.parametrize("n_kv_heads", [1, 2, 4])
def test_manual_matches_sdpa(n_kv_heads):
    c = cfg(n_kv_heads=n_kv_heads)
    manual = Attention(c, use_sdpa=False)
    sdpa = Attention(c, use_sdpa=True)
    sdpa.load_state_dict(manual.state_dict())
    x = torch.randn(2, 16, c.hidden)
    torch.testing.assert_close(manual(x), sdpa(x), atol=1e-5, rtol=1e-5)


def test_attention_is_causal():
    c = cfg()
    attn = Attention(c)
    x = torch.randn(1, 12, c.hidden)
    t = 7
    x2 = x.clone()
    x2[:, t:] = torch.randn_like(x2[:, t:])
    torch.testing.assert_close(attn(x)[:, :t], attn(x2)[:, :t])
    assert not torch.allclose(attn(x)[:, t:], attn(x2)[:, t:])


def test_first_position_attends_only_to_itself():
    # Position 0 can see only itself, so the softmax there is exactly 1 on one value vector.
    c = cfg(n_kv_heads=4)
    attn = Attention(c)
    x = torch.randn(1, 5, c.hidden)
    out0 = attn(x)[:, 0]
    expected = attn.wo(attn.wv(x[:, 0]))      # n_kv_heads == n_heads: v heads line up with q heads
    torch.testing.assert_close(out0, expected, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("use_sdpa", [False, True])
def test_gqa_equals_mha_with_repeated_kv_weights(use_sdpa):
    # A GQA layer must behave exactly like an MHA layer whose k/v projections are the GQA
    # ones, with each kv head copied for every query head in its group.
    g_cfg = cfg(n_heads=4, n_kv_heads=2)
    m_cfg = cfg(n_heads=4, n_kv_heads=4)
    gqa, mha = Attention(g_cfg, use_sdpa=use_sdpa), Attention(m_cfg, use_sdpa=use_sdpa)
    hd = g_cfg.hidden // g_cfg.n_heads
    group = g_cfg.n_heads // g_cfg.n_kv_heads
    with torch.no_grad():
        mha.wq.weight.copy_(gqa.wq.weight)
        mha.wo.weight.copy_(gqa.wo.weight)
        for name in ("wk", "wv"):
            w = getattr(gqa, name).weight.view(g_cfg.n_kv_heads, hd, g_cfg.hidden)
            getattr(mha, name).weight.copy_(w.repeat_interleave(group, dim=0).reshape(-1, g_cfg.hidden))
    x = torch.randn(2, 9, g_cfg.hidden)
    torch.testing.assert_close(gqa(x), mha(x), atol=1e-5, rtol=1e-5)


def test_positions_default_is_arange():
    c = cfg()
    attn = Attention(c)
    x = torch.randn(2, 8, c.hidden)
    torch.testing.assert_close(attn(x), attn(x, torch.arange(8)))


# ---------------------------------------------------------------- SwiGLU
def test_swiglu_shapes_and_formula():
    mlp = SwiGLU(64, 172)
    assert mlp.w1.weight.shape == (172, 64)
    assert mlp.w3.weight.shape == (172, 64)
    assert mlp.w2.weight.shape == (64, 172)
    assert all(m.bias is None for m in (mlp.w1, mlp.w2, mlp.w3))
    x = torch.randn(2, 5, 64)
    torch.testing.assert_close(mlp(x), mlp.w2(F.silu(mlp.w1(x)) * mlp.w3(x)))


# ---------------------------------------------------------------- Block
def test_block_shape_and_residual():
    c = cfg()
    block = Block(c)
    x = torch.randn(2, 8, c.hidden)
    assert block(x).shape == x.shape
    # zero both output projections -> each sublayer adds nothing -> block is the identity
    with torch.no_grad():
        for p in block.parameters():
            if p.dim() == 2 and p.shape[0] == c.hidden:    # wo and w2 map back into the residual
                p.zero_()
    torch.testing.assert_close(block(x), x)


# ---------------------------------------------------------------- GPT
def test_logits_shape_and_loss_none():
    c = cfg()
    model = GPT(c)
    tokens = torch.randint(0, c.vocab_size, (3, 11))
    logits, loss = model(tokens)
    assert logits.shape == (3, 11, c.vocab_size)
    assert loss is None


def test_loss_is_mean_cross_entropy():
    c = cfg()
    model = GPT(c)
    tokens = torch.randint(0, c.vocab_size, (2, 10))
    targets = torch.randint(0, c.vocab_size, (2, 10))
    logits, loss = model(tokens, targets)
    assert loss.dim() == 0
    torch.testing.assert_close(loss, F.cross_entropy(logits.reshape(-1, c.vocab_size), targets.reshape(-1)))


@pytest.mark.parametrize("use_sdpa", [False, True])
def test_model_is_causal(use_sdpa):
    c = cfg()
    model = GPT(c, use_sdpa=use_sdpa)
    tokens = torch.randint(0, c.vocab_size, (1, 16))
    t = 9
    changed = tokens.clone()
    changed[0, t] = (changed[0, t] + 1) % c.vocab_size
    a, _ = model(tokens)
    b, _ = model(changed)
    torch.testing.assert_close(a[:, :t], b[:, :t])
    assert not torch.allclose(a[:, t:], b[:, t:])


def test_mha_config_runs():
    c = cfg(n_kv_heads=4)
    logits, _ = GPT(c)(torch.randint(0, c.vocab_size, (2, 8)))
    assert logits.shape == (2, 8, c.vocab_size)


def _spec(c):
    return ModelSpec(n_layers=c.n_layers, hidden=c.hidden, n_heads=c.n_heads, vocab_size=c.vocab_size,
                     ffn_hidden=c.ffn_hidden, n_kv_heads=c.n_kv_heads, arch="llama",
                     tied_embeddings=c.tie_embeddings)


@pytest.mark.parametrize("kw", [
    {},
    {"tie_embeddings": True},
    {"n_kv_heads": 4},
    {"n_kv_heads": 1, "n_layers": 3},
    {"hidden": 128, "n_heads": 8, "n_kv_heads": 2, "ffn_hidden": 344, "vocab_size": 1000},
])
def test_param_count_matches_calculator(kw):
    c = cfg(**kw)
    model = GPT(c)
    n = sum(p.numel() for p in model.parameters())     # shared Parameters are counted once
    assert n == count_params(_spec(c))["total"]


def test_tied_embeddings_share_storage():
    c = cfg(tie_embeddings=True)
    model = GPT(c)
    params = list(model.parameters())
    assert sum(p.shape == (c.vocab_size, c.hidden) for p in params) == 1


def test_loss_at_init_near_uniform():
    c = cfg(vocab_size=512, n_layers=4)
    model = GPT(c)
    tokens = torch.randint(0, c.vocab_size, (4, 32))
    targets = torch.randint(0, c.vocab_size, (4, 32))
    _, loss = model(tokens, targets)
    assert abs(loss.item() - math.log(c.vocab_size)) < 0.5, f"loss {loss.item():.3f} vs ln V {math.log(c.vocab_size):.3f}"


def test_backward_reaches_every_parameter():
    c = cfg()
    model = GPT(c)
    tokens = torch.randint(0, c.vocab_size, (2, 8))
    _, loss = model(tokens, tokens)
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and p.grad.abs().sum() > 0, name
