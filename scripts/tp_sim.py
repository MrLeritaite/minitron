import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from minitron.layers import Attention, SwiGLU


def shard_swiglu(mlp: SwiGLU, tp: int):
    ffn_hidden, hidden = mlp.w1.weight.shape

    assert ffn_hidden % tp == 0, "ffn_hidden must be divisible by tp"

    shards = []
    for r in range(tp):
        shard = SwiGLU(hidden, ffn_hidden // tp)
        w1_piece = mlp.w1.weight.chunk(tp, dim=0)[r]
        shard.w1.weight = nn.Parameter(w1_piece.detach().clone())

        w3_piece = mlp.w3.weight.chunk(tp, dim=0)[r]
        w2_piece = mlp.w2.weight.chunk(tp, dim=1)[r]
        shard.w2.weight = nn.Parameter(w2_piece.detach().clone())
        shard.w3.weight = nn.Parameter(w3_piece.detach().clone())

        shards.append(shard)
    return shards


def _own(piece):
    return nn.Parameter(piece.detach().clone())


class AttentionShard(nn.Module):
    """GPU r's part of Attention: some q heads + the kv heads they read."""

    def __init__(self, attn: Attention, tp: int, r: int):
        super().__init__()
        hd = attn.head_dim
        self.head_dim = hd

        self.n_q = attn.n_head // tp
        self.n_kv = max(attn.H_kv // tp, 1)
        self.g = self.n_q // self.n_kv

        first_q = r * self.n_q
        kv0 = first_q // attn.g

        self.wq = nn.Linear(1, 1, bias=False)
        self.wq.weight = _own(attn.wq.weight.chunk(tp, dim=0)[r])
        self.wk = nn.Linear(1, 1, bias=False)
        self.wk.weight = _own(attn.wk.weight[kv0 * hd : (kv0 + self.n_kv) * hd])
        self.wv = nn.Linear(1, 1, bias=False)
        self.wv.weight = _own(attn.wv.weight[kv0 * hd : (kv0 + self.n_kv) * hd])

        self.wo = nn.Linear(1, 1, bias=False)
        self.wo.weight = _own(attn.wo.weight.chunk(tp, dim=1)[r])

        self.rope = attn.rope
        self.tril = attn.tril
        self.use_sdpa = attn.use_sdpa

    def forward(self, x, positions=None):
        B, T, _ = x.size()
        if positions is None:
            positions = torch.arange(T, device=x.device)
        hs = self.head_dim

        q = self.wq(x).view(B, T, self.n_q, hs)
        k = self.wk(x).view(B, T, self.n_kv, hs)
        v = self.wv(x).view(B, T, self.n_kv, hs)

        q = self.rope(q, positions).transpose(1, 2)
        k = self.rope(k, positions).transpose(1, 2)
        v = v.transpose(1, 2)

        k = torch.repeat_interleave(k, self.g, dim=1)
        v = torch.repeat_interleave(v, self.g, dim=1)

        if self.use_sdpa:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            att = q @ k.transpose(-2, -1) / math.sqrt(hs)
            att = att.masked_fill(self.tril[:, :, :T, :T] == 0, float("-inf"))
            att = F.softmax(att.float(), dim=-1).to(v.dtype)
            out = att @ v

        out = out.transpose(1, 2).reshape(B, T, self.n_q * hs)
        return self.wo(out)


def shard_attention(attn: Attention, tp: int):
    if attn.n_head % tp != 0:
        raise ValueError(f"n_heads={attn.n_head} must be divisible by tp={tp}")
    if attn.H_kv % tp != 0 and tp % attn.H_kv != 0:
        raise ValueError(
            f"n_kv_heads={attn.H_kv} and tp={tp}: one must divide the other"
        )
    return [AttentionShard(attn, tp, r) for r in range(tp)]


def run_sharded(shards, x):
    return sum(shard(x) for shard in shards)
