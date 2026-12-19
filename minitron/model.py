import torch
import torch.nn as nn
import torch.nn.functional as F

from minitron.layers import Attention, Embedding, RMSNorm, SwiGLU


class Block(nn.Module):
    def __init__(self, config, use_sdpa=False):
        super().__init__()
        self.ln_1 = RMSNorm(config.hidden, config.norm_eps)
        self.attn = Attention(config, use_sdpa=use_sdpa)
        self.ln_2 = RMSNorm(config.hidden, config.norm_eps)
        self.mlp = SwiGLU(config.hidden, config.ffn_hidden)

    def forward(self, x, positions=None):
        x = x + self.attn(self.ln_1(x), positions)
        x = x + self.mlp(self.ln_2(x))
        return x


class GPT(nn.Module):
    def __init__(self, config, use_sdpa=False):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(
            dict(
                wte=Embedding(config.vocab_size, config.hidden),  # token id -> (C,), table (V, C)
                # no wpe: positions come from RoPE inside Attention
                h=nn.ModuleList(
                    [Block(config, use_sdpa=use_sdpa) for _ in range(config.n_layers)]
                ),
                ln_f=RMSNorm(config.hidden, config.norm_eps),  # final norm (pre-norm needs it)
            )
        )
        self.lm_head = nn.Linear(config.hidden, config.vocab_size, bias=False)
        self.apply(self._init_weights)
        if config.tie_embeddings:
            # both are (V, C): one Parameter used twice
            self.lm_head.weight = self.transformer.wte.weight

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def forward(self, tokens, targets=None):
        x = self.transformer.wte(tokens)  # (B, T, C)
        for block in self.transformer.h:
            x = block(x)  # (B, T, C)
        x = self.transformer.ln_f(x)  # (B, T, C)
        logits = self.lm_head(x)  # (B, T, V): every position, not just the last

        loss = None
        if targets is not None:
            # CE in fp32: log-softmax over V in bf16 loses the small probabilities
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)), targets.reshape(-1)
            )
        return logits, loss
