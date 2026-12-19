"""W2D8 experiment: ring reduce-scatter / all-gather vs ring all-reduce.

Run:  scripts/run.sh 4 scripts/bench_rs_ag.py [--mb 16]

Each ring phase sends (N-1)/N of the message per rank in N-1 steps, so RS ≈ AG ≈ AR / 2.
Median of `iters` calls per rank, max across ranks.
"""
import argparse
import statistics
import time

import torch
import torch.distributed as dist

from minitron.comm import ring_all_gather, ring_all_reduce, ring_reduce_scatter


def timed(fn, iters, warmup=3):
    for _ in range(warmup):
        fn()
    times = []
    for _ in range(iters):
        dist.barrier()
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    t = torch.tensor(statistics.median(times))
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mb", type=float, default=16.0)
    p.add_argument("--iters", type=int, default=20)
    args = p.parse_args()
    dist.init_process_group("gloo")
    n, rank = dist.get_world_size(), dist.get_rank()
    numel = int(args.mb * 2**20 / 4)
    x = torch.zeros(numel)
    chunk = torch.zeros(numel // n)
    out = torch.zeros(chunk.numel() * n)

    t_ar = timed(lambda: ring_all_reduce(x), args.iters)
    t_rs = timed(lambda: ring_reduce_scatter(x), args.iters)
    t_ag = timed(lambda: ring_all_gather(chunk, out=out), args.iters)
    if rank == 0:
        print(f"N={n} message={args.mb:g} MB fp32")
        print(f"  all-reduce      {t_ar * 1e3:8.2f} ms")
        print(f"  reduce-scatter  {t_rs * 1e3:8.2f} ms   RS/AR = {t_rs / t_ar:.2f}")
        print(f"  all-gather      {t_ag * 1e3:8.2f} ms   AG/AR = {t_ag / t_ar:.2f}")
        print(f"  RS + AG         {(t_rs + t_ag) * 1e3:8.2f} ms   (RS+AG)/AR = {(t_rs + t_ag) / t_ar:.2f}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
