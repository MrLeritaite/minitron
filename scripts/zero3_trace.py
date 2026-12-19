"""W2D10 experiment: the ZeRO-3 gather/free wave over one forward + backward.

    scripts/run.sh 2 scripts/zero3_trace.py [--tie] [--prefetch]

Prints every gather / prefetch / free with the number of gathered (full) param elements alive
right after it, as a bar. Shards (Ψ/N in total) are always there and not drawn.
"""

import argparse

import torch
import torch.distributed as dist

from minitron.config import TrainConfig, tiny_preset
from minitron.data import CharDataset
from minitron.model import GPT
from minitron.zero import ZeroOptimizer


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--tie", action="store_true")
    p.add_argument("--prefetch", action="store_true")
    args = p.parse_args()
    dist.init_process_group("gloo")
    rank, n = dist.get_rank(), dist.get_world_size()
    ds = CharDataset(TrainConfig.data_path)
    mc, tc = tiny_preset(ds.vocab_size)
    mc.tie_embeddings = args.tie
    torch.manual_seed(tc.seed)
    model = GPT(mc)
    psi = sum(p.numel() for p in model.parameters())
    opt = ZeroOptimizer(model, stage=3, prefetch=args.prefetch)
    rows = tc.batch_size // n
    x, y = ds.get_batch(0, tc.batch_size, tc.seq_len, tc.seed)
    x, y = x[rank * rows : (rank + 1) * rows], y[rank * rows : (rank + 1) * rows]

    opt.trace.clear()
    _, loss = model(x, y)
    n_fwd = len(opt.trace)
    loss.backward()
    opt.finish_grad_sync()

    if rank == 0:
        largest = max(u.padded for u in opt.units)
        print(f"N={n} Ψ={psi:,} Ψ/N={psi // n:,} shards on this rank={opt.shards_numel():,} "
              f"largest unit={largest:,} tie={args.tie} prefetch={args.prefetch}")
        print(f"units: {', '.join(f'{u.name}({u.padded:,})' for u in opt.units)}\n")
        scale = 50 / max(k for _, _, k in opt.trace)
        for i, (ev, name, alive) in enumerate(opt.trace):
            if i == n_fwd:
                print("---- backward")
            if i == 0:
                print("---- forward")
            print(f"{ev:<9}{name:<26}{alive:>9,} {'#' * round(alive * scale)}")
        peak_f = max(k for _, _, k in opt.trace[:n_fwd])
        peak_b = max(k for _, _, k in opt.trace[n_fwd:])
        print(f"\npeak gathered: forward {peak_f:,}, backward {peak_b:,} "
              f"-> peak params on a rank = Ψ/N-ish {opt.shards_numel():,} + {max(peak_f, peak_b):,}")
        gathers = sum(ev in ("gather", "prefetch") for ev, _, _ in opt.trace)
        print(f"gathers per step: {gathers} (units: {len(opt.units)})")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
