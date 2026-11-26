from typing import Any
import math

import torch.nn as nn
import torch


class Embedding(nn.Module):
    def __init__(self, vocab_size, hidden) -> None:
        super().__init__()
        self.weight = nn.Parameter(nn.init.normal_(torch.empty(size=(vocab_size, hidden)), mean=0.0, std=0.02))

    def forward(self, token_ids):
        return self.weight[token_ids]

class RMSNorm(nn.Module):
    def __init__(self, hidden, eps=1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(data=torch.ones(hidden))
        self.eps = eps

    def forward(self, x):
        in_dtype = x.dtype                          
        x = x.float()                               
        ms = x.pow(2).mean(dim=-1, keepdim=True)    
        x = x * torch.rsqrt(ms + self.eps)          
        return (x * self.weight).to(in_dtype)

class RoPE(nn.Module):
    def __init__(self, head_dim, max_seq_len, theta=10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim))
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq)
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())

    def forward(self, x, positions):        # x: (b, s, h, d)   positions: (s,)
        # 5. pick the rows for these positions (same trick as Embedding)
        cos = self.cos[positions]                           # (s, d/2)
        sin = self.sin[positions]                           # (s, d/2)
        # 6. add size-1 dims so they broadcast over batch and heads
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]                      # (1, s, 1, d/2)
        # 7. split x into pair members: half-split = first half / second half
        x1, x2 = x.chunk(2, dim=-1)                        # each (b, s, h, d/2)
        # 8. rotate every pair: (a, b) -> (a cos - b sin, a sin + b cos)
        out1 = x1 * cos - x2 * sin                          # (b, s, h, d/2)
        out2 = x1 * sin + x2 * cos                          # (b, s, h, d/2)
        # 9. glue the halves back together and keep x's dtype
        return torch.cat([out1, out2], dim=-1).to(x.dtype) 