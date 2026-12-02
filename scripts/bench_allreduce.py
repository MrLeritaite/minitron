"""Day 7 benchmark: naive vs ring vs dist.all_reduce.

Run:  scripts/run.sh 4 scripts/bench_allreduce.py
      scripts/run.sh 4 scripts/bench_allreduce.py --csv runs/bench_allreduce_w4.csv
      (try 2, 3, 4 ranks)

For each message size S (bytes, float32), every rank times `iters` calls (after warmup),
we take the median per rank and the MAX across ranks (a collective is as slow as its
slowest participant). Reported:

    time     median seconds per call
    algbw    S / time                      (what the caller sees)
    busbw    algbw * 2(n-1)/n              (nccl-tests convention: normalises by the
                                            per-rank traffic of a ring all-reduce, so it
                                            is comparable across world sizes)

Question for the note: as S grows, does each method's time scale the way you predicted?
Where does latency (small S) stop dominating and bandwidth (large S) take over?
"""
import argparse
import csv
import os
import statistics
import time

import torch
import torch.distributed as dist

from minitron.comm import naive_all_reduce, ring_all_reduce


def builtin_all_reduce(t):
    dist.all_reduce(t)


METHODS = {"naive": naive_all_reduce, "ring": ring_all_reduce, "dist": builtin_all_reduce}


def fmt_bytes(n: int) -> str:
    for unit in ["B", "KB", "MB", "GB"]:
        if n < 1024:
            return f"{n:.0f}{unit}"
        n /= 1024
    return f"{n:.0f}TB"


def sanity_check(rank: int) -> None:
    """One quick correctness check per method before timing anything."""
    g = torch.Generator().manual_seed(rank)
    x = torch.randn(1001, generator=g, dtype=torch.float64)
    ref = x.clone()
    dist.all_reduce(ref)
    for name, fn in METHODS.items():
        y = x.clone()
        fn(y)
        if not torch.allclose(y, ref, rtol=1e-12, atol=1e-12):  # exactness is tests/test_comm.py's job
            raise RuntimeError(f"[rank {rank}] {name} result differs from dist.all_reduce")


def time_method(fn, numel: int, warmup: int, iters: int) -> float:
    # Zeros keep values bounded across repeated in-place sums; the bytes moved are identical.
    t = torch.zeros(numel, dtype=torch.float32)
    for _ in range(warmup):
        fn(t)
    times = []
    for _ in range(iters):
        dist.barrier()
        t0 = time.perf_counter()
        fn(t)
        times.append(time.perf_counter() - t0)
    med = torch.tensor([statistics.median(times)], dtype=torch.float64)
    dist.all_reduce(med, op=dist.ReduceOp.MAX)
    return med.item()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--min-bytes", type=int, default=1024)
    p.add_argument("--max-bytes", type=int, default=64 * 1024 * 1024)
    p.add_argument("--factor", type=int, default=4, help="size multiplier between steps")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--iters", type=int, default=10)
    p.add_argument("--methods", default="naive,ring,dist")
    p.add_argument("--csv", default=None, help="write results here (rank 0)")
    args = p.parse_args()

    dist.init_process_group("gloo")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.set_num_threads(max(1, (os.cpu_count() or 1) // world))

    sanity_check(rank)

    methods = [m.strip() for m in args.methods.split(",")]
    sizes = []
    s = args.min_bytes
    while s <= args.max_bytes:
        sizes.append(s)
        s *= args.factor

    rows = []
    if rank == 0:
        print(f"world_size={world}  dtype=float32  warmup={args.warmup}  iters={args.iters}")
        print(f"{'size':>8} {'method':>6} {'time(ms)':>10} {'algbw(GB/s)':>12} {'busbw(GB/s)':>12}")
    for nbytes in sizes:
        numel = max(1, nbytes // 4)
        for m in methods:
            sec = time_method(METHODS[m], numel, args.warmup, args.iters)
            algbw = numel * 4 / sec / 1e9
            busbw = algbw * 2 * (world - 1) / world
            rows.append(dict(world=world, bytes=numel * 4, method=m, sec=sec, algbw=algbw, busbw=busbw))
            if rank == 0:
                print(f"{fmt_bytes(numel * 4):>8} {m:>6} {sec * 1e3:>10.3f} {algbw:>12.3f} {busbw:>12.3f}", flush=True)

    if rank == 0 and args.csv:
        os.makedirs(os.path.dirname(args.csv) or ".", exist_ok=True)
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"wrote {args.csv}")

    dist.destroy_process_group()


if __name__ == "__main__":
    main()
