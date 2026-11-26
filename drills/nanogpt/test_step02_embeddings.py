import pytest
import torch

from step02_embeddings import TinyLM

V, BS, C = 11, 8, 16


def test_modules_and_shapes():
    m = TinyLM(V, BS, C)
    assert m.wte.weight.shape == (V, C)
    assert m.wpe.weight.shape == (BS, C)
    assert m.lm_head.weight.shape == (V, C) and m.lm_head.bias is None
    idx = torch.randint(0, V, (3, 5))
    logits, loss = m(idx, idx)
    assert logits.shape == (3, 5, V) and loss.ndim == 0


def test_position_matters():
    m = TinyLM(V, BS, C)
    idx = torch.full((1, 4), 3)  # same token at every position
    logits, _ = m(idx)
    assert not torch.allclose(logits[0, 0], logits[0, 1]), "same token at different positions must differ (wpe)"


def test_too_long_sequence_fails_loudly():
    m = TinyLM(V, BS, C)
    with pytest.raises(AssertionError):
        m(torch.zeros(1, BS + 1, dtype=torch.long))
