"""
STEP 7: the full GPT (~60 min)

Goal: assemble everything; add the three "GPT-2 details": weight tying, init, inference-time last-position logits.

    idx (B,T)
      tok_emb = wte(idx) (B,T,C);  pos_emb = wpe(arange(T)) (T,C)
      x = drop(tok_emb + pos_emb)
      for block in h: x = block(x)
      x = ln_f(x)
      training (targets given): logits = lm_head(x)         (B,T,V), loss = cross_entropy
      inference (no targets):   logits = lm_head(x[:, [-1]]) (B,1,V), loss = None

Interface (same as nanoGPT, the tests rely on these names):
  self.transformer = nn.ModuleDict(wte, wpe, drop, h (ModuleList of Block), ln_f)
  self.lm_head = Linear(C, V, bias=False), with its weight TIED to wte.weight
  init: all Linear/Embedding weights N(0, 0.02), Linear biases 0;
        then every parameter named '*c_proj.weight' re-initialized N(0, 0.02 / sqrt(2 * n_layer))
  get_num_params(non_embedding=True): total params, minus wpe if non_embedding
  generate(idx, max_new_tokens, temperature=1.0, top_k=None)

NOT in this drill (read them in nanoGPT afterwards, ⭐ optional): from_pretrained, configure_optimizers,
estimate_mfu, crop_block_size.

Done when:  pytest drills/nanogpt/test_step07_gpt.py -q   is green.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from step06_block import Block, LayerNorm


class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.transformer = nn.ModuleDict(dict(
            wte=nn.Embedding(config.vocab_size, config.n_embd),             # token id -> (C,)    table (V, C)
            wpe=nn.Embedding(config.block_size, config.n_embd),             # position -> (C,)    table (block_size, C)
            drop=nn.Dropout(config.dropout),
            h=nn.ModuleList([Block(config) for _ in range(config.n_layer)]),  # n_layer separate Blocks
            ln_f=LayerNorm(config.n_embd, config.bias),                     # final norm (pre-norm needs it)
        ))
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        self.lm_head.weight = self.transformer.wte.weight
        self.apply(self._init_weights)
        for pn, p in self.named_parameters():
            if pn.endswith('c_proj.weight'):
                torch.nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))


    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def get_num_params(self, non_embedding: bool = True) -> int:
        n_params = sum(p.numel() for p in self.parameters())  # tied wte/lm_head counted once
        if non_embedding:
            n_params -= self.transformer.wpe.weight.numel()
        return n_params

    def forward(self, idx, targets=None):
        B, T = idx.size()
        assert T <= self.config.block_size, f"sequence length {T} > block_size {self.config.block_size}"
        pos = torch.arange(0, T, dtype=torch.long, device=idx.device)  # (T,)

        tok_emb = self.transformer.wte(idx)                  # (B, T, C)
        pos_emb = self.transformer.wpe(pos)                  # (T, C), broadcasts over B
        x = self.transformer.drop(tok_emb + pos_emb)         # (B, T, C)
        for block in self.transformer.h:
            x = block(x)                                     # (B, T, C)
        x = self.transformer.ln_f(x)                         # (B, T, C)

        if targets is not None:
            logits = self.lm_head(x)                         # (B, T, V)
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-1)
        else:
            logits = self.lm_head(x[:, [-1], :])             # (B, 1, V): [-1] in a list keeps the T dim
            loss = None
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens: int, temperature: float = 1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx if idx.size(1) <= self.config.block_size else idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)                       # (B, 1, V)
            logits = logits[:, -1, :] / temperature          # (B, V)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))   # (B, k), sorted high -> low
                logits[logits < v[:, [-1]]] = -float("inf")              # kill everything below the k-th best
            probs = F.softmax(logits, dim=-1)                # (B, V)
            idx_next = torch.multinomial(probs, num_samples=1)  # (B, 1)
            idx = torch.cat((idx, idx_next), dim=1)          # (B, T+1)
        return idx


# ---------------------------------------------------------------------------------------------
# HINTS (only after 15 min stuck)
# Tying: self.transformer.wte.weight = self.lm_head.weight   (assign the Parameter object, not a copy)
#   model.parameters() de-duplicates shared Parameters, so the tied matrix is counted once.
# Scaled init: for pn, p in self.named_parameters(): if pn.endswith('c_proj.weight'): ...
#   Why: each block ADDS two c_proj outputs into the residual stream; 2*n_layer additions would make the
#   stream's variance grow, and the 1/sqrt(2*n_layer) keeps it ~constant.
# Loss: F.cross_entropy(logits.view(-1, V), targets.view(-1), ignore_index=-1)
# top_k: v, _ = torch.topk(logits, min(top_k, V)); logits[logits < v[:, [-1]]] = -float('inf')
