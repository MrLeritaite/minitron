import torch


class CharDataset:
    def __init__(self, path: str):
        with open(path, "r", encoding="utf-8") as file:
            text = file.read()
        self.vocab = sorted(set(text))
        self.stoi = {k: v for v, k in enumerate(self.vocab)}
        self.itos = {k: v for k, v in enumerate(self.vocab)}
        self.data = torch.tensor(data=self.encode(text), dtype=torch.long)

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[char] for char in s]

    def decode(self, ids: list[int]) -> str:
        return "".join([self.itos[tok] for tok in ids])

    def get_batch(
        self, step: int, batch_size: int, seq_len: int, seed: int
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (x, y), both (batch_size, seq_len) int64. y is x shifted by one token.

        Same (seed, step) -> same batch, every time. Must not touch the global RNG.
        """
        g = torch.Generator()
        g.manual_seed((seed * 2**32) + step)
        starts = torch.randint(0, len(self.data) - seq_len, (batch_size,), generator=g)
        xs, ys = [], []
        for i in starts:
            i = int(i)
            xs.append(self.data[i : i + seq_len])
            ys.append(self.data[i + 1 : i + 1 + seq_len])
        x = torch.stack(xs)
        y = torch.stack(ys)
        return x, y
