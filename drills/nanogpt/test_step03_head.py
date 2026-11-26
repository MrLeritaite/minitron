import torch
import torch.nn.functional as F

from step03_head import Head

B, T, C, HS, BS = 2, 6, 16, 8, 10


def test_shapes_and_mask_is_buffer():
    h = Head(C, HS, BS)
    out, att = h(torch.randn(B, T, C), return_att=True)
    assert out.shape == (B, T, HS) and att.shape == (B, T, T)
    assert sum(p.numel() for p in h.parameters()) == 3 * C * HS, "only q/k/v weights are parameters (mask = buffer)"
    assert len(list(h.buffers())) == 1


def test_attention_weights_are_causal_distributions():
    _, att = Head(C, HS, BS)(torch.randn(B, T, C), return_att=True)
    torch.testing.assert_close(att.sum(-1), torch.ones(B, T))
    assert torch.all(att.triu(diagonal=1) == 0)


def test_first_position_only_sees_itself():
    h = Head(C, HS, BS)
    x = torch.randn(B, T, C)
    torch.testing.assert_close(h(x)[:, 0], h.value(x[:, 0]))


def test_causality():
    h = Head(C, HS, BS)
    x = torch.randn(B, T, C)
    x2 = x.clone()
    x2[:, 3] += 10.0
    a, b = h(x), h(x2)
    torch.testing.assert_close(a[:, :3], b[:, :3])  # the past can't see the future
    assert not torch.allclose(a[:, 3:], b[:, 3:])


def test_matches_pytorch_sdpa():
    h = Head(C, HS, BS, bias=True)
    x = torch.randn(B, T, C)
    ref = F.scaled_dot_product_attention(h.query(x), h.key(x), h.value(x), is_causal=True)
    torch.testing.assert_close(h(x), ref)
