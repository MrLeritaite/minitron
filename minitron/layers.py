import math
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


class Embedding(nn.Module):
    def __init__(self, vocab_size, hidden) -> None:
        super().__init__()
        self.weight = nn.Parameter(
            nn.init.normal_(torch.empty(size=(vocab_size, hidden)), mean=0.0, std=0.02)
        )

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


class SwiGLU(nn.Module):
    def __init__(self, hidden, ffn_hidden) -> None:
        super().__init__()
        self.w1 = nn.Linear(hidden, ffn_hidden, bias=False)
        self.w2 = nn.Linear(ffn_hidden, hidden, bias=False)
        self.w3 = nn.Linear(hidden, ffn_hidden, bias=False)

        self.silu = nn.SiLU()

    def forward(self, x):
        return self.w2(self.silu(self.w1(x)) * self.w3(x))


class RoPE(nn.Module):
    def __init__(self, head_dim, max_seq_len, theta=10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32) / head_dim)
        )
        pos = torch.arange(max_seq_len, dtype=torch.float32)
        angles = torch.outer(pos, inv_freq)
        self.register_buffer("cos", angles.cos())
        self.register_buffer("sin", angles.sin())

    def forward(self, x, positions):  # x: (b, s, h, d)   positions: (s,)
        # 5. pick the rows for these positions (same trick as Embedding)
        cos = self.cos[positions]  # (s, d/2)
        sin = self.sin[positions]  # (s, d/2)
        # 6. add size-1 dims so they broadcast over batch and heads
        cos, sin = cos[None, :, None, :], sin[None, :, None, :]  # (1, s, 1, d/2)
        # 7. split x into pair members: half-split = first half / second half
        x1, x2 = x.chunk(2, dim=-1)  # each (b, s, h, d/2)
        # 8. rotate every pair: (a, b) -> (a cos - b sin, a sin + b cos)
        out1 = x1 * cos - x2 * sin  # (b, s, h, d/2)
        out2 = x1 * sin + x2 * cos  # (b, s, h, d/2)
        # 9. glue the halves back together and keep x's dtype
        return torch.cat([out1, out2], dim=-1).to(x.dtype)


class Attention(nn.Module):
    def __init__(self, config, use_sdpa=False):
        super().__init__()
        assert config.hidden % config.n_heads == 0
        self.head_dim = config.hidden // config.n_heads
        self.H_kv = config.n_kv_heads
        self.g = config.n_heads // self.H_kv
        self.rope = RoPE(self.head_dim, config.max_seq_len, config.rope_theta)

        # the GQA vector split
        self.wq = nn.Linear(config.hidden, config.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(config.hidden, self.H_kv * self.head_dim, bias=False)
        self.wv = nn.Linear(config.hidden, self.H_kv * self.head_dim, bias=False)
        self.wo = nn.Linear(config.n_heads * self.head_dim, config.hidden, bias=False)

        self.n_head = config.n_heads
        self.n_embd = config.hidden
        self.use_sdpa = use_sdpa
        self.register_buffer(
            "tril",
            torch.tril(
                torch.ones(size=(config.max_seq_len, config.max_seq_len)).view(
                    1, 1, config.max_seq_len, config.max_seq_len
                )
            ),
        )

    def forward(self, x, positions=None):
        B, T, C = x.size()
        # 0. positions: None -> 0..T-1                       (T,)
        if positions is None:
            positions = torch.arange(T, device=x.device)
        hs = C // self.n_head

        # 1. project:   q = wq(x), k = wk(x), v = wv(x)       (B, T, H·hs) / (B, T, Hkv·hs)
        q = self.wq(x)
        k = self.wk(x)
        v = self.wv(x)

        # 2. split heads (view only, no transpose yet)        q (B, T, H, hs)
        q = q.view(B, T, self.n_head, hs)
        k = k.view(B, T, self.H_kv, hs)
        v = v.view(B, T, self.H_kv, hs)

        # 3. rotate q and k with self.rope                    shapes unchanged
        q = self.rope(q, positions)
        k = self.rope(k, positions)

        # 4. transpose q, k, v so heads come before seq       (B, H, T, hs) / (B, Hkv, T, hs)
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        # 5. repeat_interleave k, v by g along heads          (B, H, T, hs)
        k = torch.repeat_interleave(k, self.g, dim=1)
        v = torch.repeat_interleave(v, self.g, dim=1)

        # 6. attention (manual or sdpa)  — already done
        if self.use_sdpa:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            att = q @ torch.transpose(k, -2, -1)
            att /= math.sqrt(hs)
            att = att.masked_fill(self.tril[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att.float(), dim=-1).to(v.dtype)  # exp/sum in fp32
            out = att @ v
        z = out.transpose(2, 1)
        out = z.reshape(B, T, self.n_head * hs)
        out = self.wo(out)
        return out
