"""
STEP 4: multi-head attention as a plain Python loop (~20 min)

Goal: understand multi-head WITHOUT reshapes. n_head independent Heads of size hs = C // n_head,
outputs concatenated side by side back to width C, then one output projection.

    x (B,T,C) -> [head_0(x), ..., head_{nh-1}(x)]   each (B,T,hs)
              -> cat on last dim                    (B,T,nh*hs) = (B,T,C)    <- why C % n_head must be 0
              -> proj                               (B,T,C)

Step 5 will compute exactly this (same numbers) with one matmul instead of a loop.

Done when:  pytest drills/nanogpt/test_step04_multihead_loop.py -q   is green.
"""
import torch
import torch.nn as nn

from step03_head import Head


class MultiHeadLoop(nn.Module):
    def __init__(self, n_embd: int, n_head: int, block_size: int, bias: bool = False):
        super().__init__()
        assert n_embd % n_head == 0
        head_size = n_embd // n_head
        self.heads = nn.ModuleList(
            [Head(n_embd, head_size, block_size, bias) for _ in range(n_head)]
        )
        self.proj = nn.Linear(n_embd, n_embd, bias=bias)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.proj(out)


# ---------------------------------------------------------------------------------------------
# HINTS (only after 15 min stuck)
# Why nn.ModuleList and not a plain list? Try a plain list and print(sum(p.numel() for p in m.parameters())).
# torch.cat([h(x) for h in self.heads], dim=-1)
