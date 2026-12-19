"""W2D5 benchmark: BucketDDP step time vs bucket cap, plus the α/β fit.

Run:  scripts/run.sh 4 scripts/bench_buckets.py
      scripts/run.sh 4 scripts/bench_buckets.py --accum 4      (+ no_sync experiment)
      scripts/run.sh 4 scripts/bench_buckets.py --csv runs/bench_buckets_w4.csv

Model: tiny_preset (the golden model). For each cap every rank times `iters` steps after
warmup; we take the median per rank and the MAX across ranks.

    step   forward + backward + finish_grad_sync (compute overlapped with comm)
    comm   only the bucket all-reduces, launched back to back on the grad buffers
           (no compute to hide behind): the T in the cost model

Cost model (ring all-reduce, n ranks, S bytes in total, n_buckets calls):
    T_comm ≈ n_buckets·α + 2(n−1)/n · S/β
S is fixed (the model), so only n_buckets moves: least squares over the caps gives α
(slope) and β (from the intercept).
"""
import argparse
import csv
import os
import statistics
import time

import torch
import torch.distributed as dist

from minitron.config import TrainConfig, tiny_preset
from minitron.data import CharDataset
from minitron.dp import BucketDDP
from minitron.model import GPT

CAPS = [0.01, 0.1, 1.0, 10.0, float("inf")]


def max_over_ranks(x: float) -> float:
    t = torch.tensor([x], dtype=torch.float64)
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def make_ddp(mc, cap):
    torch.manual_seed(0)
    model = GPT(mc)
    return model, BucketDDP(model, bucket_cap_mb=cap)


def local_batch(ds, tc, rank, world_size, step):
    x, y = ds.get_batch(step, tc.batch_size, tc.seq_len, tc.seed)
    rows = tc.batch_size // world_size
    return x[rank * rows : (rank + 1) * rows], y[rank * rows : (rank + 1) * rows]


def time_step(ddp, x, y, warmup, iters):
    times = []
    for i in range(warmup + iters):
        ddp.zero_grad()
        dist.barrier()
        t0 = time.perf_counter()
        ddp(x, y)[1].backward()
        ddp.finish_grad_sync()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    return max_over_ranks(statistics.median(times))


def time_comm(ddp, warmup, iters):
    times = []
    for i in range(warmup + iters):
        dist.barrier()
        t0 = time.perf_counter()
        handles = [dist.all_reduce(b, async_op=True) for b in ddp.grad_buffers]
        for h in handles:
            h.wait()
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    return max_over_ranks(statistics.median(times))


def time_accum(ddp, x, y, accum, use_no_sync, warmup, iters):
    """One optimizer step's worth of micro-steps. Returns (time, grads after the step)."""
    mbs = x.shape[0] // accum
    times = []
    for i in range(warmup + iters):
        ddp.zero_grad()
        dist.barrier()
        t0 = time.perf_counter()
        for k in range(accum):
            xk, yk = x[k * mbs : (k + 1) * mbs], y[k * mbs : (k + 1) * mbs]
            if use_no_sync and k < accum - 1:
                with ddp.no_sync():
                    (ddp(xk, yk)[1] / accum).backward()
            else:
                (ddp(xk, yk)[1] / accum).backward()
                ddp.finish_grad_sync()  # without no_sync: sync after every micro-step
        if i >= warmup:
            times.append(time.perf_counter() - t0)
    grads = torch.cat([b.clone() for b in ddp.grad_buffers])
    return max_over_ranks(statistics.median(times)), grads


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=15)
    p.add_argument("--accum", type=int, default=0, help="also run the no_sync experiment")
    p.add_argument("--csv", type=str, default="")
    args = p.parse_args()

    dist.init_process_group("gloo")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // world_size))

    ds = CharDataset(TrainConfig.data_path)
    mc, tc = tiny_preset(ds.vocab_size)
    x, y = local_batch(ds, tc, rank, world_size, step=0)

    rows = []
    for cap in CAPS:
        model, ddp = make_ddp(mc, cap)
        S = sum(b.numel() * b.element_size() for b in ddp.grad_buffers)
        step = time_step(ddp, x, y, args.warmup, args.iters)
        comm = time_comm(ddp, args.warmup, args.iters)
        rows.append({"cap_mb": cap, "n_buckets": ddp.n_buckets, "S_bytes": S,
                     "step_ms": step * 1e3, "comm_ms": comm * 1e3})

    # least squares: comm = n_buckets*alpha + c, c = 2(n-1)/n * S/beta
    A = torch.tensor([[r["n_buckets"], 1.0] for r in rows], dtype=torch.float64)
    b = torch.tensor([r["comm_ms"] / 1e3 for r in rows], dtype=torch.float64)
    alpha, c = torch.linalg.lstsq(A, b.unsqueeze(1)).solution.squeeze(1).tolist()
    S = rows[0]["S_bytes"]
    traffic = 2 * (world_size - 1) / world_size * S
    beta = traffic / c if c > 0 else float("nan")

    if rank == 0:
        print(f"DP={world_size} | model grads S = {S / 2**20:.2f} MB fp32 | "
              f"threads/rank = {torch.get_num_threads()}")
        print(f"{'cap MB':>8} {'buckets':>8} {'step ms':>9} {'comm ms':>9} {'fit ms':>8}")
        for r in rows:
            fit = (r["n_buckets"] * alpha + c) * 1e3
            print(f"{r['cap_mb']:>8} {r['n_buckets']:>8} {r['step_ms']:>9.2f} "
                  f"{r['comm_ms']:>9.2f} {fit:>8.2f}")
        print(f"fit: alpha = {alpha * 1e6:.1f} us/call | bandwidth term = {c * 1e3:.2f} ms "
              f"-> beta = {beta / 2**30:.2f} GB/s (2(n-1)/n*S = {traffic / 2**20:.2f} MB)")

    if args.accum:
        _, ddp = make_ddp(mc, 1.0)
        t_ns, g_ns = time_accum(ddp, x, y, args.accum, True, args.warmup, args.iters)
        _, ddp = make_ddp(mc, 1.0)
        t_all, g_all = time_accum(ddp, x, y, args.accum, False, args.warmup, args.iters)
        diff = max_over_ranks((g_ns - g_all).abs().max().item())
        if rank == 0:
            print(f"\naccum={args.accum}, cap 1 MB, one optimizer step:")
            print(f"  no_sync on micro 0..{args.accum - 2}: {t_ns * 1e3:8.2f} ms")
            print(f"  sync every micro-step   : {t_all * 1e3:8.2f} ms "
                  f"({t_all / t_ns:.2f}x) | max |grad diff| = {diff:.2e}")

    if args.csv and rank == 0:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.csv}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
