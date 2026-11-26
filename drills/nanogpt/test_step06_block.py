import torch
import torch.nn.functional as F

from _impl import load
from config import GPTConfig

impl = load("step06_block")
B, T, C = 2, 7, 32


def cfg(**kw):
    base = dict(block_size=16, vocab_size=50, n_layer=2, n_head=4, n_embd=C, dropout=0.0, bias=True)
    base.update(kw)
    return GPTConfig(**base)


def test_layernorm():
    ln = impl.LayerNorm(C, bias=True)
    x = torch.randn(B, T, C) * 3 + 5
    y = ln(x)
    torch.testing.assert_close(y, F.layer_norm(x, (C,), eps=1e-5))
    torch.testing.assert_close(y.mean(-1), torch.zeros(B, T), atol=1e-5, rtol=0)
    assert impl.LayerNorm(C, bias=False).bias is None
    assert sum(p.numel() for p in impl.LayerNorm(C, bias=False).parameters()) == C


def test_mlp():
    m = impl.MLP(cfg())
    assert m.c_fc.out_features == 4 * C and m.c_proj.in_features == 4 * C
    assert m(torch.randn(B, T, C)).shape == (B, T, C)


def test_block_shape_and_structure():
    b = impl.Block(cfg())
    for name in ("ln_1", "attn", "ln_2", "mlp"):
        assert hasattr(b, name), f"Block needs .{name}"
    assert b(torch.randn(B, T, C)).shape == (B, T, C)


def test_residual_is_identity_when_sublayers_output_zero():
    b = impl.Block(cfg()).eval()
    with torch.no_grad():
        for proj in (b.attn.c_proj, b.mlp.c_proj):
            proj.weight.zero_()
            proj.bias.zero_()
    x = torch.randn(B, T, C)
    torch.testing.assert_close(b(x), x)


def test_block_is_causal():
    b = impl.Block(cfg()).eval()
    x = torch.randn(B, T, C)
    x2 = x.clone()
    x2[:, 4] += 10.0
    torch.testing.assert_close(b(x)[:, :4], b(x2)[:, :4])
