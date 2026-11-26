---
tags: [nanogpt, mental-model]
steps: [step01_bigram, step02_embeddings]
---

# nanoGPT: mental model for step 01 + step 02

**Running example used in both steps.** A tiny vocabulary of V = 4 words:

| id | 0 | 1 | 2 | 3 |
|---|---|---|---|---|
| word | the | cat | sat | mat |

Sentence: **"the cat sat"**, so `idx = [0, 1, 2]`.
The training targets are the same sentence shifted one to the left: `targets = [1, 2, 3]`, meaning "after *the* comes *cat*, after *cat* comes *sat*, after *sat* comes *mat*".

Shape letters:
- **B** = how many sentences are processed at once (batch)
- **T** = how many words in each sentence (time / sequence length)
- **V** = how many words exist in the vocabulary
- **C** = how many numbers make up the model's internal vector for one word (channels, `n_embd`)

---

## Step 01: Bigram (one table = the whole model)

### One sentence
> The model looks at **only the current word** and looks up a row of scores for which word comes next.

### Picture
The whole model is one table of shape **(V, V)**. Row = current word, column = next word, cell = score.

|            | →the | →cat | →sat | →mat |
|---|---|---|---|---|
| **the**    | -1.0 | **2.1** | 0.3 | 0.5 |
| **cat**    | 0.1 | -0.5 | **1.8** | 0.0 |
| **sat**    | 0.4 | 0.2 | -1.0 | **1.5** |
| **mat**    | ... | ... | ... | ... |

Reading "cat" means "look up row `cat`". The biggest score is `sat`, so the model predicts "cat → **sat**".
Training only nudges the numbers in this table.

### Flow
```mermaid
flowchart LR
    A["idx (B,T)<br/>word ids"] -->|"look up row per id"| B["logits (B,T,V)<br/>V scores per position"]
    B -->|"flatten"| C["(B*T, V)"]
    T["targets (B,T)"] -->|"flatten"| D["(B*T,)"]
    C --> E{"cross_entropy"}
    D --> E
    E --> F["loss<br/>one number"]
```

### Shapes
```
idx      (B, T)          [[0, 1, 2]]
logits   (B, T, V)       each id → its row of V scores
flatten  (B*T, V)        cross_entropy wants a flat list of predictions
targets  (B*T,)          and a flat list of correct answers
loss     ()              a single number
```

### Loss: how wrong was the guess?
For each position, turn the scores into probabilities (softmax) and take minus the log of the probability given to the **correct** next word. Then average.

$$\text{loss} = -\frac{1}{N}\sum_{n=1}^{N} \log \frac{e^{\,\text{logits}_{n,\,y_n}}}{\sum_{v=1}^{V} e^{\,\text{logits}_{n,v}}} \qquad N = B \cdot T$$

```latex
$$\text{loss} = -\frac{1}{N}\sum_{n=1}^{N} \log \frac{e^{\,\text{logits}_{n,\,y_n}}}{\sum_{v=1}^{V} e^{\,\text{logits}_{n,v}}} \qquad N = B \cdot T$$
```

Sanity number: a model that knows nothing gives every word probability 1/V, so loss = log(V). With V = 4 that's about 1.39. If the loss you start from is far above log(V), something is wrong.

### Generate: write text one word at a time
```mermaid
flowchart LR
    S["idx (B,T)"] --> M["model(idx)"]
    M --> L["take LAST position<br/>logits[:, -1, :] → (B,V)"]
    L --> P["softmax → probs (B,V)"]
    P --> N["multinomial → next (B,1)"]
    N --> C["cat onto idx → (B,T+1)"]
    C -->|"repeat max_new_tokens times"| M
```
Why only the **last** position: it's the only one whose next word isn't known yet.
Why **sample** (multinomial) instead of picking the max: always picking the top word repeats itself; sampling gives varied text.

### Limits of step 01
- Sees only 1 word of context ("sat" → ? doesn't know "the cat" came before).
- The table is V × V. For GPT-2's V = 50 257, that's about 2.5 billion numbers, just for one word of context.
- No idea of position.

---

## Step 02: Token + position embeddings + lm_head

### One sentence
> Split "what the model thinks about a word" (a vector of size **C**) from "the vocabulary" (size **V**), and add **where** the word sits.

### Picture: two tables, added, then a translator
```
            word table wte (V, C)        position table wpe (block_size, C)
            ┌──────────────────┐         ┌──────────────────┐
  the  0 →  │ ■ ■ ■ ■          │  slot 0 │ ▲ ▲ ▲ ▲          │
  cat  1 →  │ ■ ■ ■ ■          │  slot 1 │ ▲ ▲ ▲ ▲          │
  sat  2 →  │ ■ ■ ■ ■          │  slot 2 │ ▲ ▲ ▲ ▲          │
  mat  3 →  │ ■ ■ ■ ■          │   ...   │                  │
            └──────────────────┘         └──────────────────┘

  position:      0            1            2
  word:         the          cat          sat
  tok_emb:     ■■■■         ■■■■         ■■■■      ← "which word"
              +            +            +
  pos_emb:     ▲▲▲▲         ▲▲▲▲         ▲▲▲▲      ← "which slot"
              =            =            =
  x:           ◆◆◆◆         ◆◆◆◆         ◆◆◆◆      ← "this word, at this slot"
               │            │            │
            lm_head      lm_head      lm_head      ← C numbers → V scores
               │            │            │
  logits:   4 scores     4 scores     4 scores     ← "which word comes next"
```

### Flow
```mermaid
flowchart LR
    I["idx (B,T)<br/>word ids"] -->|"wte"| TE["tok_emb (B,T,C)"]
    P["pos = arange(T)<br/>(T,) = 0,1,...,T-1"] -->|"wpe"| PE["pos_emb (T,C)"]
    TE --> ADD(("+"))
    PE -->|"broadcast over B"| ADD
    ADD --> X["x (B,T,C)"]
    X -->|"lm_head: Linear C→V"| L["logits (B,T,V)"]
    L --> LOSS["cross_entropy<br/>(same as step 01)"]
```

### Shapes
```
idx       (B, T)        word ids                          [[0, 1, 2]]
pos       (T,)          slot ids = arange(T)              [0, 1, 2]
tok_emb   (B, T, C)     wte(idx): each word id → one row of C numbers
pos_emb   (T, C)        wpe(pos): each slot id → one row of C numbers
x         (B, T, C)     tok_emb + pos_emb (broadcast: same slots reused for every sentence)
logits    (B, T, V)     lm_head(x): C numbers → V scores
```

### The formula

$$x_{b,t} = \text{wte}[\,\text{idx}_{b,t}\,] + \text{wpe}[\,t\,] \qquad \text{logits}_{b,t} = x_{b,t}\, W_{\text{head}}, \quad W_{\text{head}} \in \mathbb{R}^{C \times V}$$

```latex
$$x_{b,t} = \text{wte}[\,\text{idx}_{b,t}\,] + \text{wpe}[\,t\,] \qquad \text{logits}_{b,t} = x_{b,t}\, W_{\text{head}}, \quad W_{\text{head}} \in \mathbb{R}^{C \times V}$$
```

### Broadcasting, in one picture
```
tok_emb:  (B, T, C)
pos_emb:     (T, C)      ← no B, so PyTorch copies it for every sentence
result:   (B, T, C)

sentence 1:  the+slot0   cat+slot1   sat+slot2
sentence 2:  w  +slot0   w  +slot1   w  +slot2     ← same slot vectors
```

### Names
- **wte** = weight of token embeddings → *what* word
- **wpe** = weight of position embeddings → *where* in the sentence
- **lm_head** = language-model head → turns the C-vector into V next-word scores (logits)

### Traps I hit
- An `nn.Embedding` is a **lookup table**: call it with integer ids, `wpe(ids)`. You can't `torch.add` two of them.
- Position ids are `arange(T)`, **not** `idx`. `wpe(idx)` looks up the wrong rows, or crashes when an id ≥ block_size.
- `wte(idx)` is **(B, T, C)**, not (V, C) (that's the table itself) and not (B, T, V) (that only appears after lm_head).
- `if targets:` on a tensor crashes → `if targets is not None:`.
- `torch.arange(T)` lands on the CPU → `torch.arange(T, device=idx.device)`.

---

## Step 01 → Step 02: what changed

| | Step 01 Bigram | Step 02 Embeddings |
|---|---|---|
| Tables | 1 table **(V, V)** | wte **(V, C)** + wpe **(block_size, C)** + lm_head **(C, V)** |
| Word → logits | directly | word → C-vector → V scores |
| Knows position? | no | yes |
| Context seen | current word only | **still** current word only |
| Parameters (V=50 257, C=768) | ≈ 2.5 B | ≈ 77 M (2 · V · C, + tiny wpe) |

**Key insight:** step 02 is *not* smarter about context yet. Each position still only sees its own word (plus which slot it's in). Nothing lets "sat" look back at "the cat". That's the job of **step 03: attention**, which mixes information *between* positions inside `x (B,T,C)`.

```mermaid
flowchart LR
    S1["Step 01<br/>word → scores"] --> S2["Step 02<br/>word + slot → vector → scores"]
    S2 --> S3["Step 03<br/>vectors talk to EARLIER positions<br/>(attention)"]
```

### Link to later (Llama-style model in `minitron/`)
- Llama has **no wpe table**. Position goes in through **RoPE**: rotating the query/key vectors inside attention by an angle that depends on the slot. Same goal ("where am I?"), different mechanism.
- GPT-2 ties `lm_head.weight = wte.weight` (one matrix used both ways). Many Llama models don't.
