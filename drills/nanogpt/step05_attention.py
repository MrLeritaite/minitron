"""
STEP 5: nanoGPT's vectorized CausalSelfAttention (~60 min). The key step.

Goal: compute EXACTLY what step 4 computes, but with one Linear for q,k,v of all heads and
reshapes instead of a loop. The test copies step-4 weights into your module and checks the outputs match.

    x (B,T,C)
      c_attn(x)                       (B,T,3C)
      .split(C, dim=2) -> q, k, v     (B,T,C) each       q's columns [h*hs:(h+1)*hs] = head h's query
      view + transpose                (B,nh,T,hs) each   heads become a batch dim, so one matmul does all heads
      attention (manual or SDPA)      (B,nh,T,hs)
      transpose + contiguous + view   (B,T,C)            = torch.cat of the heads, like step 4
      c_proj                          (B,T,C)

Interface (same as nanoGPT, the tests rely on these names):
  __init__(self, config)  -> self.c_attn, self.c_proj, self.n_head, self.n_embd, self.flash
  self.flash = True  -> use F.scaled_dot_product_attention(..., is_causal=True)
  self.flash = False -> manual attention with a registered causal-mask buffer
  (unlike nanoGPT, ALWAYS register the mask so the tests can flip self.flash both ways)

Done when:  pytest drills/nanogpt/test_step05_attention.py -q   is green.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

class CausalSelfAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.c_attn = nn.Linear(config.n_embd, config.n_embd * 3, bias=config.bias)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=config.bias)
        self.attn_dropout = nn.Dropout(config.dropout)
        self.resid_dropout = nn.Dropout(config.dropout)
        self.dropout = config.dropout if self.training else 0
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        self.flash = hasattr(F, "scaled_dot_product_attention")
        self.register_buffer("tril", torch.tril(torch.ones(size=(config.block_size, config.block_size)).view(1, 1, config.block_size, config.block_size)))

    def forward(self, x):
        B, T, C = x.size()
        hs = C // self.n_head
        x = self.c_attn(x)
        q, k, v = x.split(C, dim=2)
        q = q.view(B, T, self.n_head, hs).transpose(1,2)
        k = k.view(B, T, self.n_head, hs).transpose(1,2)
        v = v.view(B, T, self.n_head, hs).transpose(1,2)
        if self.flash:
            out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout, is_causal=True)
        else:
            att = q @ torch.transpose(k, -2, -1)
            att /= math.sqrt(hs)
            att = att.masked_fill(self.tril[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att, dim=-1)
            att = self.attn_dropout(att)
            out = att @ v
        z = out.transpose(2, 1)
        out = z.reshape(B, T, self.n_head*hs)
        out = self.c_proj(out)
        out = self.resid_dropout(out)
        return out



# ---------------------------------------------------------------------------------------------
# HINTS (only after 15 min stuck)
# You already wrote split_heads / merge_heads / attention_weights in step 0. This is those three plus two Linears.
# Mask shape (1,1,bs,bs) so it broadcasts over (B, nh); slice self.bias[:, :, :T, :T].
# SDPA: dropout_p=self.dropout if self.training else 0
# If the step-4 equivalence test fails but shapes are right: you probably did .view(B, nh, T, hs) directly
# (wrong channel->head assignment) or forgot that .split gives q, k, v in that order.
