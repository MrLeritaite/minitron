import pytest
import torch

from step04_multihead_loop import MultiHeadLoop

B, T, C, NH, BS = 2, 6, 16, 4, 10


def test_structure_and_shape():
    m = MultiHeadLoop(C, NH, BS)
    assert len(m.heads) == NH
    assert m.heads[0].query.out_features == C // NH
    assert m(torch.randn(B, T, C)).shape == (B, T, C)
    n_params = sum(p.numel() for p in m.parameters())
    assert n_params == 3 * C * C + C * C, "heads must be registered (nn.ModuleList), proj without bias"


def test_rejects_bad_head_count():
    with pytest.raises(AssertionError):
        MultiHeadLoop(C, 5, BS)  # 16 % 5 != 0


def test_is_concat_then_proj():
    m = MultiHeadLoop(C, NH, BS)
    x = torch.randn(B, T, C)
    expected = m.proj(torch.cat([h(x) for h in m.heads], dim=-1))
    torch.testing.assert_close(m(x), expected)


def test_causality():
    m = MultiHeadLoop(C, NH, BS)
    x = torch.randn(B, T, C)
    x2 = x.clone()
    x2[:, 4] += 10.0
    torch.testing.assert_close(m(x)[:, :4], m(x2)[:, :4])
