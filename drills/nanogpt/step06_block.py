"""
STEP 6: LayerNorm, MLP, Block (~40 min)

Goal: the transformer block. Pre-norm residual: normalize what goes INTO each sublayer, never the stream itself.

    x = x + attn(ln_1(x))     tokens exchange information
    x = x + mlp(ln_2(x))      each token processes on its own: C -> 4C -> GELU -> C

Interface (same as nanoGPT):
  LayerNorm(ndim, bias)  -> .weight (ones), .bias (zeros, or None if bias=False)
  MLP(config)            -> .c_fc, .gelu, .c_proj, .dropout
  Block(config)          -> .ln_1, .attn, .ln_2, .mlp

Done when:  pytest drills/nanogpt/test_step06_block.py -q   is green.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from step05_attention import CausalSelfAttention


class LayerNorm(nn.Module):
    """LayerNorm with optional bias (nn.LayerNorm couldn't do bias=False until recently)."""

    def __init__(self, ndim: int, bias: bool):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, x):
        return F.layer_norm(x, self.weight.shape, self.weight, bias=self.bias, eps=1e-5)


class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd , config.n_embd * 4, bias=config.bias)
        self.gelu = nn.GELU()
        self.c_proj = nn.Linear(config.n_embd * 4 , config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.c_fc(x)
        x = self.gelu(x)
        x = self.c_proj(x)
        x = self.dropout(x)
        return x


class Block(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.ln_1 = LayerNorm(config.n_embd, config.bias)
        self.attn = CausalSelfAttention(config)
        self.ln_2 = LayerNorm(config.n_embd, config.bias)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln_1(x))
        x = x + self.mlp(self.ln_2(x))
        return x


# ---------------------------------------------------------------------------------------------
# HINTS (only after 15 min stuck)
# LayerNorm: nn.Parameter(torch.ones(ndim)); bias nn.Parameter(torch.zeros(ndim)) if bias else None.
#            F.layer_norm(x, self.weight.shape, self.weight, self.bias, 1e-5)
# Why residual (x + ...)? At init each sublayer outputs ~small, so the block is ~identity and gradients
#   flow straight down the stream to early layers. The "residual = identity" test checks exactly this.
