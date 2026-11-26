import math

import torch
import torch.nn.functional as F

from step00_tensors import (attention_weights, causal_mask, flatten_for_loss, last_position, merge_heads,
                            split_heads)

B, T, C, NH = 2, 5, 12, 3
HS = C // NH


def test_split_heads_shape_and_channels():
    x = torch.randn(B, T, C)
    y = split_heads(x, NH)
    assert y.shape == (B, NH, T, HS)
    for h in range(NH):
        assert torch.equal(y[:, h], x[:, :, h * HS:(h + 1) * HS]), f"head {h} got the wrong channels"


def test_merge_is_inverse_of_split():
    x = torch.randn(B, T, C)
    assert torch.equal(merge_heads(split_heads(x, NH)), x)


def test_causal_mask():
    m = causal_mask(4)
    assert m.dtype == torch.bool and m.shape == (4, 4)
    expected = torch.tensor([[1, 0, 0, 0], [1, 1, 0, 0], [1, 1, 1, 0], [1, 1, 1, 1]], dtype=torch.bool)
    assert torch.equal(m, expected)


def test_attention_weights():
    q, k = torch.randn(B, NH, T, HS), torch.randn(B, NH, T, HS)
    w = attention_weights(q, k, causal_mask(T))
    assert w.shape == (B, NH, T, T)
    torch.testing.assert_close(w.sum(-1), torch.ones(B, NH, T))
    assert torch.all(w.triu(diagonal=1) == 0), "future positions must get exactly 0 weight"
    ref = torch.softmax((q @ k.transpose(-2, -1) / math.sqrt(HS)).masked_fill(~causal_mask(T), float("-inf")), -1)
    torch.testing.assert_close(w, ref)


def test_flatten_for_loss():
    V = 7
    logits, targets = torch.randn(B, T, V), torch.randint(0, V, (B, T))
    lf, tf = flatten_for_loss(logits, targets)
    assert lf.shape == (B * T, V) and tf.shape == (B * T,)
    manual = -torch.log_softmax(logits, -1).gather(-1, targets.unsqueeze(-1)).mean()
    torch.testing.assert_close(F.cross_entropy(lf, tf), manual)


def test_last_position_keeps_time_dim():
    logits = torch.randn(B, T, 7)
    out = last_position(logits)
    assert out.shape == (B, 1, 7)
    assert torch.equal(out[:, 0], logits[:, -1])
