"""
STEP 1: bigram language model (~30 min)

Goal: the full LM loop with zero architecture. Predict the next token from the current token only.
Every later step keeps exactly this interface: forward(idx, targets) -> (logits, loss), and generate().

    idx (B,T) --embedding table (V,V)--> logits (B,T,V) --cross_entropy vs targets (B,T)--> loss

Done when:  pytest drills/nanogpt/test_step01_bigram.py -q   is green.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class BigramLM(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, vocab_size)

    def forward(self, idx, targets=None):
        """idx, targets: (B, T) int64. Return (logits (B,T,V), loss or None)."""
        logits = self.token_embedding_table(idx)
        B, T, V = logits.shape
        flatten_logits = logits.reshape(B*T, V)
        if targets is not None:
            targets = targets.reshape(B*T)
            loss = F.cross_entropy(flatten_logits, targets)
            return logits, loss
        return logits, None

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int):
        """idx (B, T) -> (B, T + max_new_tokens). Sample one token at a time and append it."""
        for i in range(0, max_new_tokens):
            logits, _ = self(idx)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, 1)
            idx = torch.cat([idx, next_tok], dim=-1)
        return idx


# ---------------------------------------------------------------------------------------------
# HINTS (only after 15 min stuck)
# __init__:  nn.Embedding(vocab_size, vocab_size)
# forward:   F.cross_entropy wants (N, V) and (N,), so reuse step 0's flatten_for_loss idea.
# generate:  logits[:, -1, :] -> (B, V); probs = F.softmax(..., dim=-1); next = torch.multinomial(probs, 1) -> (B, 1)
