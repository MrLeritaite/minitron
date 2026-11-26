"""
STEP 2: token + position embeddings + lm_head (~20 min)

Goal: separate "the representation" (width C = n_embd) from "the vocabulary" (V).
Still no attention: each position only sees its own token, plus now its position.

    idx (B,T) -> wte(idx) (B,T,C) + wpe(arange(T)) (T,C)  -> x (B,T,C) -> lm_head -> logits (B,T,V)
                                     ^ broadcasts over B

Done when:  pytest drills/nanogpt/test_step02_embeddings.py -q   is green.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class TinyLM(nn.Module):
    def __init__(self, vocab_size: int, block_size: int, n_embd: int):
        super().__init__()
        self.block_size = block_size
        self.wte = nn.Embedding(vocab_size, n_embd)
        self.wpe = nn.Embedding(block_size, n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)

    def forward(self, idx, targets=None):
        """idx (B,T). Assert T <= block_size (there is no wpe row for later positions). Return (logits, loss)."""
        B, T = idx.shape
        assert T <= self.block_size
        pos_emb = self.wpe(torch.arange(T))
        tok_emb = self.wte(idx)
        x = tok_emb + pos_emb
        logits = self.lm_head(x)
        flatten_logits = logits.reshape(B*T, logits.shape[-1])
        if targets is not None:
            targets = targets.reshape(B*T)
            loss = F.cross_entropy(flatten_logits, targets)
            return logits, loss
        return logits, None


# ---------------------------------------------------------------------------------------------
# HINTS (only after 15 min stuck)
# pos = torch.arange(T, device=idx.device)  -> (T,);  self.wpe(pos) -> (T, C), and adding it to (B,T,C) broadcasts.
# The assert is what produces nanoGPT's "Cannot forward sequence of length ..." error.
