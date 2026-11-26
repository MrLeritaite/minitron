import math

import torch

from _impl import load
from config import GPTConfig

impl = load("step07_gpt")
V = 65


def tiny(**kw):
    base = dict(block_size=16, vocab_size=V, n_layer=4, n_head=4, n_embd=64, dropout=0.0, bias=True)
    base.update(kw)
    return GPTConfig(**base)


def test_shapes_train_vs_inference():
    m = impl.GPT(tiny())
    idx = torch.randint(0, V, (3, 10))
    logits, loss = m(idx, idx)
    assert logits.shape == (3, 10, V) and loss.ndim == 0
    logits, loss = m(idx)
    assert logits.shape == (3, 1, V), "without targets only the last position goes through lm_head"
    assert loss is None


def test_structure_and_weight_tying():
    m = impl.GPT(tiny())
    for k in ("wte", "wpe", "drop", "h", "ln_f"):
        assert k in m.transformer, f"transformer needs '{k}'"
    assert len(m.transformer.h) == 4
    assert m.lm_head.weight is m.transformer.wte.weight, "lm_head and wte must be the SAME Parameter"


def test_init():
    m = impl.GPT(tiny(n_layer=4, n_embd=128))
    wte_std = m.transformer.wte.weight.std().item()
    assert abs(wte_std - 0.02) < 0.002, wte_std
    target = 0.02 / math.sqrt(2 * 4)
    for name, p in m.named_parameters():
        if name.endswith("c_proj.weight"):
            assert abs(p.std().item() - target) < 0.15 * target, f"{name}: std {p.std().item():.5f} vs {target:.5f}"
        if name.endswith("c_fc.weight") or name.endswith("c_attn.weight"):
            assert abs(p.std().item() - 0.02) < 0.002, name
        if name.endswith(".bias") and "ln_" not in name:
            assert torch.all(p == 0), f"{name} should start at 0"


def test_initial_loss_is_about_ln_vocab():
    m = impl.GPT(tiny())
    idx = torch.randint(0, V, (8, 16))
    _, loss = m(idx, torch.randint(0, V, (8, 16)))
    assert abs(loss.item() - math.log(V)) < 0.3, f"init loss {loss.item():.3f}, expected ≈ ln({V}) = {math.log(V):.3f}"


def test_gpt2_small_param_count():
    # same numbers as your W1D2 memory_calc: 124,439,808 total; nanoGPT prints 123.65M (wpe excluded)
    cfg = GPTConfig(block_size=1024, vocab_size=50257, n_layer=12, n_head=12, n_embd=768, bias=True)
    with torch.device("meta"):  # no memory, no compute: just shapes
        m = impl.GPT(cfg)
    assert sum(p.numel() for p in m.parameters()) == 124_439_808
    assert m.get_num_params() == 124_439_808 - 1024 * 768
    assert m.get_num_params(non_embedding=False) == 124_439_808


def test_causality():
    m = impl.GPT(tiny()).eval()
    idx = torch.randint(0, V, (2, 12))
    idx2 = idx.clone()
    idx2[:, 7] = (idx2[:, 7] + 1) % V
    a, _ = m(idx, idx)  # pass targets to get all positions
    b, _ = m(idx2, idx2)
    torch.testing.assert_close(a[:, :7], b[:, :7])


def test_overfits_one_batch():
    m = impl.GPT(tiny(n_layer=2, n_embd=64))
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    x = torch.randint(0, V, (4, 16))
    y = torch.randint(0, V, (4, 16))
    for _ in range(150):
        _, loss = m(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, f"a correct model memorizes one batch; loss stuck at {loss.item():.3f}"


def test_generate():
    m = impl.GPT(tiny()).eval()
    out = m.generate(torch.zeros(2, 3, dtype=torch.long), max_new_tokens=20)  # 23 > block_size=16: must crop
    assert out.shape == (2, 23)
    assert out.min() >= 0 and out.max() < V
    g1 = m.generate(torch.zeros(1, 3, dtype=torch.long), 10, top_k=1)
    g2 = m.generate(torch.zeros(1, 3, dtype=torch.long), 10, top_k=1)
    assert torch.equal(g1, g2), "top_k=1 is greedy, so it must be deterministic"
