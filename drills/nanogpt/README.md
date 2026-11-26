# Drill: rebuild nanoGPT's `model.py` from scratch

You don't memorize 330 lines. You memorize **~6 ideas and the shapes between them**,
and regenerate the code from those. This drill gets you there in 8 small steps.
Each step is a file with `TODO`s and a test file that tells you when it's right.

## What's actually in nanoGPT's model.py

| Lines (approx) | What | In this drill? |
|---|---|---|
| ~110 | LayerNorm, CausalSelfAttention, MLP, Block, GPTConfig, GPT.forward, init, weight tying | ✅ the core, steps 0–7 |
| ~25 | `generate` | ✅ step 7 |
| ~195 | `from_pretrained`, `configure_optimizers`, `estimate_mfu`, `crop_block_size`, `get_num_params` | plumbing: read it, don't drill it (⭐ optional at the end) |

So the part worth being able to write is **~130 lines**, and most of it is the same pattern repeated.

## The ideas to remember (this is the whole model)

```
idx (B,T)
 → wte(idx) + wpe(arange(T))                 (B,T,C)      what + where
 → n_layer × Block:                                       residual stream, width C stays constant
      x = x + attn(ln_1(x))                  (B,T,C)      tokens talk to each other (causal)
      x = x + mlp(ln_2(x))                   (B,T,C)      each token thinks alone: C → 4C → C
 → ln_f                                      (B,T,C)
 → lm_head                                   (B,T,V)      scores for the next token (weights tied to wte)

attention inside:   x (B,T,C) → c_attn → q,k,v (B,T,C) each
                    → split heads (B,nh,T,hs)
                    → softmax(q kᵀ/√hs + causal mask) @ v     (B,nh,T,hs)
                    → merge heads (B,T,C) → c_proj
```

If you can write that diagram from memory, you can write the code.

## Steps

| # | File | Builds | Time |
|---|---|---|---|
| 0 | `step00_tensors.py` | `view`/`transpose`/mask/softmax drills, the vocabulary everything else uses | 30 min |
| 1 | `step01_bigram.py` | simplest LM: embedding → logits → loss → generate | 30 min |
| 2 | `step02_embeddings.py` | `wte` + `wpe` + `lm_head` | 20 min |
| 3 | `step03_head.py` | **one** attention head, naive and explicit | 45 min |
| 4 | `step04_multihead_loop.py` | multi-head as a Python list of heads + `cat` | 20 min |
| 5 | `step05_attention.py` | nanoGPT's vectorized `CausalSelfAttention`, **proven equal to step 4** | 60 min |
| 6 | `step06_block.py` | LayerNorm, MLP, Block (pre-norm residual) | 40 min |
| 7 | `step07_gpt.py` | full GPT: init, weight tying, loss, generate | 60 min |

Run one step's tests (from the repo root, with the venv active):

```bash
pytest drills/nanogpt/test_step03_head.py -q
pytest drills/nanogpt -q            # everything
```

## Rules

1. **Don't open nanoGPT while doing a step.** Each file has hints at the bottom; read them only after
   you've been stuck for 15 minutes. After a step is green, compare with nanoGPT and note any differences.
2. **Write the shape comment before each line of code**, e.g. `# (B,T,C) -> (B,nh,T,hs)`.
3. **Use tiny sizes** when you poke at things in a REPL (B=2, T=4, C=8, nh=2) so you can print and read the tensors.
4. A step is done when its tests are green, **not** when it looks right.

## Spaced rewrite (the part that makes it stick)

After step 7 is green, rewrite the whole model **from a blank file** with no peeking, then score it
against the same tests:

```bash
# write drills/nanogpt/rewrite_1.py from memory: GPTConfig-compatible LayerNorm, CausalSelfAttention,
# MLP, Block, GPT (same class names as nanoGPT)
IMPL=rewrite_1 pytest drills/nanogpt/test_step05_attention.py drills/nanogpt/test_step06_block.py drills/nanogpt/test_step07_gpt.py -q
```

Do it 3 times: **day +1, day +3, day +7** (`rewrite_1.py`, `rewrite_2.py`, …). After each one, write the
things you got wrong into `mistakes.md`. That list is what you actually need to study, and it gets shorter each time.

## Then: back to the plan

minitron's `model.py` (W1D3–D4) is the same skeleton with four swaps:
LayerNorm → RMSNorm, learned `wpe` → RoPE on q/k, MHA → GQA (repeat kv heads), GELU MLP → SwiGLU.
Once this drill is green, those are small, local changes.
