"""
STEP 0: tensor drills (~30 min)

Goal: become fluent in the 6 tensor moves that attention is made of. Most "I can't write
attention" problems are really "I can't do (B,T,C) -> (B,nh,T,hs) without thinking".

Before writing each function, predict the output shape on paper.
Play in a REPL with B=2, T=4, C=8, nh=2 and print things.

Done when:  pytest drills/nanogpt/test_step00_tensors.py -q   is green.
"""
import math

import torch
import torch.nn.functional as F


def split_heads(x: torch.Tensor, n_head: int) -> torch.Tensor:
    """(B, T, C) -> (B, n_head, T, hs) with hs = C // n_head.

    Head h must get channels [h*hs, (h+1)*hs) of each token.
    """
    B, T, C = x.shape
    hs = C // n_head
    x = x.view(B, T, n_head, hs) # split the word traits for each head
    x = x.transpose(1, 2) # for each head, here are its words
    return x

def merge_heads(y: torch.Tensor) -> torch.Tensor:
    """(B, nh, T, hs) -> (B, T, nh*hs). Must be the exact inverse of split_heads."""
    B, n_head, T, hs = y.shape
    z = y.transpose(2, 1)
    y = z.reshape(B, T, n_head*hs)
    return y


def causal_mask(T: int) -> torch.Tensor:
    """(T, T) bool tensor; mask[t, s] is True iff query position t may look at key position s (s <= t)."""
    return torch.ones(size=[T ,T]).tril().bool()


def attention_weights(q: torch.Tensor, k: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """q, k: (..., T, hs). mask: (T, T) bool from causal_mask.

    Return softmax(q @ kᵀ / sqrt(hs)) over the last dim, with disallowed positions getting weight exactly 0.
    Output shape: (..., T, T). Every row sums to 1.
    """
    scores = q @ k.transpose(-2, -1)
    scores /= (q.size(-1)) ** 0.5
    scores = scores.masked_fill(~mask, float("-inf"))
    return F.softmax(scores, dim=-1)


def flatten_for_loss(logits: torch.Tensor, targets: torch.Tensor):
    """logits (B, T, V), targets (B, T) -> (logits (B*T, V), targets (B*T,)), the shapes F.cross_entropy wants."""
    B, T, V = logits.shape
    logits = logits.reshape(B*T, V)
    targets = targets.reshape(B*T)

    return logits, targets


def last_position(logits: torch.Tensor) -> torch.Tensor:
    """(B, T, V) -> (B, 1, V): only the last time step, but KEEP the time dim."""
    return logits[:, [-1], :]


# ---------------------------------------------------------------------------------------------
# HINTS (only after 15 min stuck)
# split_heads:      .view(B, T, nh, hs) then .transpose(1, 2). Why not .view(B, nh, T, hs) directly?
#                   Try it on a small tensor and look at which numbers end up in head 0.
# merge_heads:      transpose back, then .contiguous() before .view (transpose doesn't move memory).
# causal_mask:      torch.tril on a ones matrix; .bool().
# attention_weights: q @ k.transpose(-2, -1); scale; .masked_fill(~mask, float('-inf')); F.softmax(dim=-1).
#                   exp(-inf) = 0, which is why -inf (not 0) is the right fill value.
# flatten_for_loss: .view(-1, V) and .view(-1).
# last_position:    indexing with a list, logits[:, [-1], :], keeps the dim; logits[:, -1, :] drops it.
