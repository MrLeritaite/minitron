import torch
import torch.nn.functional as F

from step01_bigram import BigramLM

V = 10


def cycle_batch(B=4, T=8):
    # deterministic data: next token is always (token + 1) % V, so a bigram can learn it perfectly
    start = torch.randint(0, V, (B, 1))
    seq = (start + torch.arange(T + 1)) % V
    return seq[:, :-1].contiguous(), seq[:, 1:].contiguous()


def test_shapes_and_loss():
    m = BigramLM(V)
    x, y = cycle_batch()
    logits, loss = m(x, y)
    assert logits.shape == (4, 8, V)
    torch.testing.assert_close(loss, F.cross_entropy(logits.reshape(-1, V), y.reshape(-1)))
    logits2, loss2 = m(x)
    assert loss2 is None and logits2.shape == (4, 8, V)


def test_learns_and_generates_the_cycle():
    m = BigramLM(V)
    opt = torch.optim.Adam(m.parameters(), lr=0.1)
    for _ in range(300):
        x, y = cycle_batch()
        _, loss = m(x, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.1, f"loss should go to ~0 on deterministic data, got {loss.item():.3f}"

    out = m.generate(torch.zeros(2, 1, dtype=torch.long), max_new_tokens=20)
    assert out.shape == (2, 21)
    correct = (out[:, 1:] == (out[:, :-1] + 1) % V).float().mean()
    assert correct > 0.9
