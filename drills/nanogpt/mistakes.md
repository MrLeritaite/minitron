# Mistakes log

After each step / rewrite, write down what you got wrong or had to look up. One line each.
This list is what to study, not the 330 lines.

| Date | Step / rewrite | What I got wrong | The fix / the idea I was missing |
|---|---|---|---|
| 2026-11-22 | step00 split_heads | `view(B, nh, T, hs)` directly → each head got only some of the *words* (horizontal cut) | `view(B, T, nh, hs).transpose(1, 2)`: cut each token's channels first, then group by head |
| 2026-11-22 | step00 merge_heads | Unpacked `B, T, nh, hs = y.shape` on a `(B, nh, T, hs)` input (hidden because T == nh in the toy example) | Unpack in the order the tensor actually has; test with T ≠ nh so swaps show up |
| 2026-11-22 | step00 merge_heads | `.view` right after `.transpose` errors (memory not in order) | `.contiguous().view(...)` or `.reshape(...)` |
| 2026-11-22 | step00 attention | Square-rooted the scores instead of dividing by √hs | `scores / hs ** 0.5`: only hs goes under the root |
| 2026-11-22 | step00 attention | `!mask` to flip a bool mask | Python/PyTorch use `~mask` (or `mask == 0`) |
| 2026-11-22 | step00 attention | `F.softmax(scores)` without `dim` | `dim=-1`: each row (one query over all keys) sums to 1 |
| 2026-11-22 | step01 | `if targets:` on a tensor | `if targets is not None:` (a multi-element tensor has no True/False) |
| 2026-11-22 | step01 | Returned flattened logits / only one value | `forward` always returns `(logits (B,T,V), loss or None)`; flatten only for `cross_entropy` |
| 2026-11-22 | step01 | `torch.cat([new, idx])` with the default dim | Append on time: `cat([idx, new], dim=-1)`; dim=0 is batch and fails silently when T=1 |
| 2026-11-22 | step01 | (idea) Initial loss sanity check | Untrained loss ≈ ln(V) (ln 10 ≈ 2.3, GPT-2 ≈ 10.8); much higher → init is broken |
| 2026-11-22 | step02 | Tried to `torch.add` two `nn.Embedding` modules | An Embedding is a lookup table: call it with integer ids, `wpe(ids)` → rows |
| 2026-11-22 | step02 | Passed token ids (`idx`) into the position table | Position ids are `arange(T)` = `[0..T-1]`, not the token ids |
| 2026-11-22 | step02 | Thought `wte(idx)` was `(V, C)` / `(B, T, V)` | Lookup replaces each id with one row → `(B, T, C)`; `(B,T,V)` only appears after `lm_head` |
| 2026-11-22 | step02 | Forgot `device=idx.device` on `arange` | New tensors default to CPU; mixing devices crashes on GPU/MPS |
| 2026-11-22 | step03 | `torch.tril(torch.ones(block_size))` → 1-D, tril errors | Mask is `(block_size, block_size)`: `ones(bs, bs)` |
| 2026-11-22 | step03 | Kept the mask as a loose tensor / wanted to skip the buffer | `register_buffer`: moves with `.to(device)`, saved in `state_dict`, never trained |
| 2026-11-22 | step03 | Tried to split heads inside a single `Head` | One head is plain 3-D `(B, T, hs)`; view/transpose only for multi-head |
| 2026-11-22 | step03 | Scaled by `sqrt(C)` | Scale by `sqrt(hs)`: read it from the data, `k.size(-1)` |
| 2026-11-22 | step03 | `att.masked_fill(...)` without storing the result | No trailing `_` → returns a new tensor; `att = att.masked_fill(...)` |
| 2026-11-22 | step03 | Forgot softmax between mask and `@ v` | Recipe: scores → scale → mask → softmax(dim=-1) → dropout → `@ v` |
| 2026-11-22 | step03 | Ignored `return_att`; test unpacked `out` silently along B | Unpacking a tensor iterates dim 0, so there's no error, just wrong shapes. Return the tuple when asked |
| 2026-11-22 | step04 | Built one `Head` and repeated it in the list | Call `Head(...)` inside the loop: one call = one set of weights; `[h] * n` shares weights |
| 2026-11-22 | step05 | Used `vocab_size` / made-up config fields as the attention width | Attention works on `(B,T,C)`, so C = `n_embd`. Check `config.py` for real field names |
| 2026-11-22 | step05 | Gave `c_proj` a 3C output because `c_attn` outputs 3C | 3C only packs q, k, v together; after split + attention + merge it's `(B,T,C)` again, so `c_proj` is C → C |
| 2026-11-22 | step05 | Put `self.flash` in an `if config.flash` / called SDPA in `__init__` | `self.flash` is just a bool flag (`hasattr(F, ...)`); the attention math lives in `forward` |
| 2026-11-22 | step05 | `.view` on the result of `.split` | `.split` returns a tuple, so unpack it: `q, k, v = x.split(C, dim=2)` |
| 2026-11-22 | step05 | Called a buffer (`self.tril(x)`) and sliced it `[:T, :T]` on a 4-D tensor | Buffers are tensors, so index them; `[:, :, :T, :T]` keeps dims 0 and 1 and cuts the last two |
| 2026-11-22 | step05 | Called `self.dropout(att)` (a float) | `self.attn_dropout` is the module; `self.dropout` is the float for SDPA's `dropout_p` |
| 2026-11-22 | step05 | Passed SDPA args by position → mask/dropout landed in `attn_mask` | Pass by keyword: `is_causal=True`, `dropout_p=self.dropout if self.training else 0` |
| 2026-11-22 | step05 | `return out` inside the flash branch skipped merge + `c_proj` | Both branches produce `out (B,nh,T,hs)`, then fall through to the shared tail |
| 2026-11-23 | step06 | Gave the reason as "attention needs C" for why `c_proj` outputs `n_embd` | The direct reason is the residual add: `x + mlp(...)` needs `(B,T,C) + (B,T,C)`. Every sublayer reads C and writes C |
| 2026-11-23 | step06 | Thought LayerNorm's `ndim` = `(B, T, n_embd)` | `ndim = n_embd`: weight/bias are `(C,)` and broadcast over B, T. Normalizes each token's C-vector on its own |
| 2026-11-23 | step06 | `ln_1 = nn.Parameter(n_embd, n_embd)` | `nn.Parameter` wraps a tensor; it isn't a layer. Use the module: `LayerNorm(config.n_embd, config.bias)` |
| 2026-11-23 | step06 | `ln_2 = nn.Linear` with no parentheses | That's the class, not an instance; nothing gets built. Also, Linear isn't a norm |
| 2026-11-23 | step06 | (idea) Couldn't say why pre-norm / residual / attn-before-MLP | Residual: grad = I + ∂f/∂x, so the gradient always has a direct path (vs a product of 48 Jacobians, e.g. 0.9⁴⁸ ≈ 0.006). Pre-norm keeps norms off the stream, so GPT needs a final `ln_f`. Attention mixes tokens, MLP thinks per token |
| 2026-11-24 | step07 | Couldn't say what shape `wte(idx)` returns | Lookup replaces each id with its row: `(B, T)` → `(B, T, C)`. Same mistake as step02, so review it |
| 2026-11-24 | step07 | Thought the first arg of `nn.Embedding` for `wte` was `block_size` | First arg = number of rows = how many different ids exist. `wte`: `vocab_size` (token ids); `wpe`: `block_size` (positions) |
| 2026-11-24 | step07 | `ln_f = nn.Linear(C, V)` | `ln_f` is the final LayerNorm (`LayerNorm(C, bias)`). The Linear C → V is `lm_head` |
| 2026-11-24 | step07 | Built each module as `self.wte = ...` AND put it in the ModuleDict | Every weight registered twice under two names. Build the modules inside `dict(...)`; reach them via `self.transformer.wte` |
| 2026-11-24 | step07 | `h=config.n_layer` (an int), then a bare generator | `h = nn.ModuleList([Block(config) for _ in range(n_layer)])`: the list makes the copies, ModuleList registers them |
| 2026-11-24 | step07 | (idea) Didn't know what weight tying is | `lm_head.weight = wte.weight`: one shared `(V, C)` Parameter (Linear stores `(out, in)`). Saves V·C ≈ 38.6M params; row v = token v's input vector and output scorer |
| 2026-11-24 | step07 | Created a new `self.c_proj = nn.Linear(...)` for the "scaled c_proj init" | Re-init the existing ones: loop `named_parameters()`, `endswith('c_proj.weight')`, `normal_(p, 0, 0.02/sqrt(2*n_layer))`. The stray layer added 2.36M params, and its bias stayed non-zero (built after `apply`) |
| 2026-11-24 | step07 | (gap) Got `_init_weights`, `forward`, `generate`, `get_num_params` as a solution | Not learned yet. Rewrite step07 from memory and score with `IMPL=rewrite_1` |
