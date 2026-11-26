"""Given (not a TODO): the same config nanoGPT uses. Steps 5–7 take a `config` like nanoGPT does."""
from dataclasses import dataclass


@dataclass
class GPTConfig:
    block_size: int = 1024   # max sequence length (rows of wpe)
    vocab_size: int = 50304  # GPT-2's 50257 padded to a multiple of 64
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768        # C: width of the residual stream
    dropout: float = 0.0
    bias: bool = True        # bias in Linears and LayerNorms (GPT-2 style)
