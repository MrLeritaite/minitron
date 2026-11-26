import pytest
import torch

from _impl import load
from config import GPTConfig
from step04_multihead_loop import MultiHeadLoop

impl = load("step05_attention")
B, T = 2, 7


def cfg(**kw):
    base = dict(block_size=16, vocab_size=50, n_layer=2, n_head=4, n_embd=32, dropout=0.0, bias=True)
    base.update(kw)
    return GPTConfig(**base)


def test_shape():
    a = impl.CausalSelfAttention(cfg())
    assert a(torch.randn(B, T, 32)).shape == (B, T, 32)


def test_rejects_bad_head_count():
    with pytest.raises(AssertionError):
        impl.CausalSelfAttention(cfg(n_head=5))


@pytest.mark.parametrize("bias", [True, False])
def test_manual_equals_flash(bias):
    a = impl.CausalSelfAttention(cfg(bias=bias)).eval()
    x = torch.randn(B, T, 32)
    a.flash = True
    y_flash = a(x)
    a.flash = False
    y_manual = a(x)
    torch.testing.assert_close(y_manual, y_flash, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("flash", [False, True])
@pytest.mark.parametrize("bias", [True, False])
def test_equals_step4_loop(flash, bias):
    """THE test: vectorized attention == list of heads + cat, given the same weights."""
    c = cfg(bias=bias)
    loop = MultiHeadLoop(c.n_embd, c.n_head, c.block_size, bias=bias)
    fast = impl.CausalSelfAttention(c).eval()
    fast.flash = flash
    with torch.no_grad():
        for kind, sl in (("query", 0), ("key", 1), ("value", 2)):
            rows = slice(sl * c.n_embd, (sl + 1) * c.n_embd)
            fast.c_attn.weight[rows] = torch.cat([getattr(h, kind).weight for h in loop.heads], dim=0)
            if bias:
                fast.c_attn.bias[rows] = torch.cat([getattr(h, kind).bias for h in loop.heads], dim=0)
        fast.c_proj.weight.copy_(loop.proj.weight)
        if bias:
            fast.c_proj.bias.copy_(loop.proj.bias)
    x = torch.randn(B, T, c.n_embd)
    torch.testing.assert_close(fast(x), loop(x), atol=1e-5, rtol=1e-4)


def test_causality():
    a = impl.CausalSelfAttention(cfg()).eval()
    x = torch.randn(B, T, 32)
    x2 = x.clone()
    x2[:, 5] += 10.0
    torch.testing.assert_close(a(x)[:, :5], a(x2)[:, :5])
