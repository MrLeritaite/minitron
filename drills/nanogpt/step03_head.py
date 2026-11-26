"""
STEP 3: ONE causal self-attention head, naive and explicit (~45 min)

Goal: attention with nothing clever. Three separate Linears, one head, an explicit mask.
This is the version you should be able to write in your sleep; everything after is optimization.

    x (B,T,C)
      q = query(x), k = key(x), v = value(x)        each (B,T,hs)
      att = q @ kᵀ / sqrt(hs)                        (B,T,T)   att[b,t,s] = how much t wants s
      att = mask future (s > t) with -inf, softmax   (B,T,T)   rows sum to 1
      out = att @ v                                  (B,T,hs)  weighted average of the values

Done when:  pytest drills/nanogpt/test_step03_head.py -q   is green.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class Head(nn.Module):
    def __init__(self, n_embd: int, head_size: int, block_size: int, bias: bool = False):
        super().__init__()
        self.query = nn.Linear(n_embd, head_size, bias=bias)
        self.key = nn.Linear(n_embd, head_size, bias=bias)
        self.value = nn.Linear(n_embd, head_size, bias=bias)
        self.register_buffer("tril", torch.tril(torch.ones(size=(block_size, block_size))))
        

    def forward(self, x, return_att: bool = False):
        """x (B,T,C) -> out (B,T,hs); if return_att also return the attention weights (B,T,T)."""
        B, T, C = x.shape
        hs = self.query.out_features
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        att = q @ torch.transpose(k, -2, -1)
        att /= math.sqrt(hs)
        att = att.masked_fill(self.tril[:T, :T] == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        out = att @ v
        if return_att:
            return out, att
        return out


# ---------------------------------------------------------------------------------------------
# HINTS (only after 15 min stuck)
# self.register_buffer("tril", torch.tril(torch.ones(block_size, block_size)))
#   buffer = moves with .to(device) and is saved in state_dict, but the optimizer never touches it.
# att.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
# Why / sqrt(hs)? Without it, the dot products grow with hs, softmax saturates to one-hot, and gradients die.
