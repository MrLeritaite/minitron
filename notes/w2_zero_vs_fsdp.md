# W2: minitron ZeRO vs FSDP2 vs nanotron

What minitron's `ZeroOptimizer` (stages 1–3) does, what PyTorch FSDP2 (`fully_shard`) and nanotron's
`ZeroDistributedOptimizer` do differently, and when ZeRO-3 is worth its 1.5× communication.

## Measured (tiny preset, Ψ = 804,224, CPU + gloo)

`scripts/run.sh 4 scripts/bench_zero.py`: one step, bytes sent per rank, in units of Ψ·4 B·(N−1)/N:

| mode | calls | MB/rank | × unit | theory | peak params | opt state/rank |
|---|---|---|---|---|---|---|
| DDP | 4 | 4.602 | 2.000 | 2 | 804,224 | 1,608,448 |
| ZeRO-1 | 5 | 6.903 | 3.000 | 2 (mine does AR + AG, see W2D13) | 804,224 | 603,168 |
| ZeRO-2 | 9 | 4.602 | 2.000 | 2 | 804,224 | 603,168 |
| ZeRO-3 | 19 | 6.903 | 3.000 | 3 | 397,920 | 603,168 |
| ZeRO-3 + prefetch | 19 | 6.903 | 3.000 | 3 | 594,784 | 603,168 |

`scripts/run.sh 2 scripts/fsdp2_compare.py`: 20 steps, same init/data/AdamW/clipping:

| | max\|Δloss\| | AG calls | RS calls | MB/rank/step |
|---|---|---|---|---|
| minitron ZeRO-3 | — | 12 | 6 | 4.602 |
| FSDP2 (per-Block + root) | 4.8e-7 | 9 | 5 | 4.571 |

## Design differences

| | minitron ZeRO-3 | FSDP2 `fully_shard` | nanotron ZeRO |
|---|---|---|---|
| stages | 1, 2, 3 | 3 (and "ZeRO-2-like" per unit with `reshard_after_forward=False`) | 1 only (optimizer states) |
| shard layout | one **padded flat buffer per unit**, rank r owns a contiguous 1/N slice; params are views into it | **per-parameter** `DTensor`, `Shard(0)` (dim-0 split, uneven last shard allowed); a flat buffer only as the temporary all-gather/RS staging area | per-parameter: each param split into N contiguous slices (last ranks get one element fewer), optimizer runs on sliced views |
| freeing | `full.untyped_storage().resize_(0)`, re-gather into the same storage | same trick on the unsharded param storage (`free_storage` / `alloc_storage`) | nothing to free (params stay full) |
| when gathered | unit pre-forward hook; backward pre-hook | same + implicit prefetch of the next unit on a separate stream; explicit `set_modules_to_forward/backward_prefetch` | after `optimizer.step()`: `all_gather_coalesced` of the updated slices |
| root unit | `ln_f+lm_head` resharded after forward and re-gathered first thing in backward (wasted gather) | the root is **not** resharded after forward (heuristic: it's needed right away in backward) → 9 AGs/step vs my 12 | — |
| grad reduction | blocking ring RS in the post-accumulate hook, mean by dividing the shard | `reduce_scatter_tensor` on its own stream, `ReduceOp.AVG` for fp32/bf16 (pre/post-divide for fp16) | all-reduce in the main trainer (`reduce_scatter=False`), RS only in the fp32-grad-accumulator path |
| mixed precision | fp32 master shard + bf16 shard, cast on the copy after the step | `MixedPrecisionPolicy(param_dtype, reduce_dtype)`: the *sharded* param stays fp32, cast to bf16 at all-gather | fp32 grad accumulator + master |
| tied weights | owned by the first unit, other units list it as a dep (gathered with them) | must be in the same (or parent) `fully_shard` group: here both are in the root | n/a |
| optimizer | my own `FlatAdamW` on one flat shard + per-element weight-decay mask | any `torch.optim` optimizer: it just sees DTensor params | any optimizer, on sliced params |

### Flat buffer vs per-parameter DTensor

- **Flat buffer makes easy:** one collective per unit with no copy-in/copy-out; equal-size chunks (padding) so `all_gather_into_tensor` / `reduce_scatter_tensor` apply directly; my own fused optimizer over one tensor.
- **Flat buffer makes hard:** anything per-parameter: per-param weight decay needs a per-element mask; frozen params or params with different dtypes in one unit; a checkpoint is "my slice of a padded flat buffer", meaningless without the unit layout (resharding to a different N means un-flattening); per-param optimizers (Adafactor, Muon, Shampoo) need the full row/matrix of one param, which a flat slice cuts arbitrarily.
- **DTensor makes easy:** each param keeps its identity, shape and a sharding spec → per-param hyperparameters, optimizer states that are DTensors themselves, `state_dict` that can be resharded by spec, mixing with TP (2D mesh) by adding a placement.
- **DTensor makes hard:** a copy into a flat staging buffer before every collective (FSDP2's `foreach_all_gather` copy-in / `foreach_reduce` copy-out), and dim-0 sharding gives uneven shards when dim 0 isn't divisible by N.

## Findings while comparing (torch 2.6)

1. FSDP2 has no CPU path in 2.6: `foreach_all_gather` calls `record_event` on the CPU stream → `AttributeError`. I ran FSDP2 with both ranks' shards on the one GPU (cuda:0) and the collectives through the gloo world group (`DeviceMesh.from_group`); NCCL refuses two ranks on one GPU.
2. On gloo, FSDP2's fp32 gradients come out **N× too big**: it reduce-scatters with `ReduceOp.AVG`, which gloo runs as a SUM. `set_reduce_scatter_divide_factor` doesn't help on gloo. Grad norms were exactly 2× at N=2 (9.598596 vs 4.799297) and the loss drifted by 6.4e-3 in 20 steps through the clipping. Dividing the grads by N by hand → **max|Δloss| = 4.8e-7**, identical grad norms.

## When is ZeRO-3 worth the 1.5×?

- When the model states don't fit with ZeRO-2: ZeRO-2 still keeps the full bf16 weights (2Ψ). 70B in bf16 is 140 GB, so no ZeRO-2 on 80 GB GPUs at any N, while ZeRO-3 at N=64 needs 16Ψ/64 = 17.5 GB of states.
- When the extra all-gather can hide behind compute: compute per unit ∝ tokens per GPU × Ψ_u, comm per unit ∝ Ψ_u. Enough tokens per GPU (a large global batch, or long sequences) → the gather is hidden. At very large DP with a fixed global batch, tokens per GPU shrink and ZeRO-3 becomes comm-bound (the Playbook's "~512 GPUs" remark).
- When the alternative costs more: TP needs fast intra-node links and splits every matmul (smaller, less efficient GEMMs, activation collectives every layer); ZeRO-3 keeps full-size GEMMs and only moves weights.

ZeRO-1/2 + TP beats ZeRO-3 when the weights are large relative to the activations per step (small batch per GPU: the gathers can't hide), when inter-node bandwidth is poor (ZeRO-3's AGs span the whole DP group, TP stays inside NVLink), or when activations are the memory problem (ZeRO doesn't shard activations; TP+SP does).

## What I'd copy next

- Don't reshard the last unit after forward (saves one unit of AG per step).
- Async collectives + prefetch on a comm stream (my ring is blocking; on GPUs this is where the overlap would come from).
- Gather in bf16 (cast the fp32 shard on the way in, like `MixedPrecisionPolicy`) instead of storing a separate bf16 shard; and all-gather bf16 in ZeRO-1/2 instead of fp32 masters.
- A rate limiter on in-flight gathers if prefetching more than one unit ahead.
