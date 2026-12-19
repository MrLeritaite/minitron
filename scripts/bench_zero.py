"""DDP vs ZeRO-1/2/3 on the tiny preset: comm per step, step time, memory.

    scripts/run.sh 4 scripts/bench_zero.py [--steps 10] [--layers 4 --hidden 128]

Per mode: one counted step (calls, MB sent per rank, in units of Ψ·4B·(N-1)/N), the median
step time over --steps, the peak number of param elements materialized on a rank, and the
optimizer-state elements per rank. fp32 everywhere, so every element is 4 bytes.
"""

import argparse
import statistics
import time

import torch
import torch.distributed as dist

from minitron.comm_stats import count_comm
from minitron.config import ModelConfig, TrainConfig, tiny_preset
from minitron.data import CharDataset
from minitron.dp import BucketDDP
from minitron.model import GPT
from minitron.zero import ZeroOptimizer

MODES = ["ddp", "zero1", "zero2", "zero3", "zero3+prefetch"]


def groups_of(model, wd):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def build(mode, mc, tc):
    torch.manual_seed(tc.seed)
    model = GPT(mc)
    kw = dict(lr=tc.lr, betas=tc.betas, eps=tc.eps, grad_clip=tc.grad_clip)
    ddp = None
    if mode == "ddp":
        ddp = BucketDDP(model)
        opt = torch.optim.AdamW(groups_of(model, tc.weight_decay), lr=tc.lr, betas=tc.betas,
                                eps=tc.eps)
    elif mode == "zero1":
        opt = ZeroOptimizer(model, groups_of(model, tc.weight_decay), stage=1, **kw)
        ddp = BucketDDP(model)  # after ZeroOptimizer: same broadcast, grads still all-reduced
    else:
        stage = int(mode[4])
        opt = ZeroOptimizer(model, groups_of(model, tc.weight_decay), stage=stage,
                            prefetch=mode.endswith("prefetch"), **kw)
    return model, ddp, opt


def one_step(mode, model, ddp, opt, x, y, tc):
    _, loss = model(x, y)
    loss.backward()
    if ddp is not None:
        ddp.finish_grad_sync()
    else:
        opt.finish_grad_sync()
    if mode == "ddp":
        torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
        opt.step()
        ddp.zero_grad()
    else:
        opt.step()
        opt.zero_grad()
        if ddp is not None:
            ddp.zero_grad()
    return loss.detach()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=10)
    p.add_argument("--layers", type=int, default=None)
    p.add_argument("--hidden", type=int, default=None)
    args = p.parse_args()

    dist.init_process_group("gloo")
    rank, n = dist.get_rank(), dist.get_world_size()
    torch.set_num_threads(max(1, torch.get_num_threads() // n))
    ds = CharDataset(TrainConfig.data_path)
    mc, tc = tiny_preset(ds.vocab_size)
    if args.layers or args.hidden:
        h = args.hidden or mc.hidden
        mc = ModelConfig(vocab_size=mc.vocab_size, hidden=h, n_layers=args.layers or mc.n_layers,
                         n_heads=mc.n_heads, n_kv_heads=mc.n_kv_heads, ffn_hidden=3 * h,
                         max_seq_len=mc.max_seq_len)
    rows = tc.batch_size // n

    psi = sum(p.numel() for p in GPT(mc).parameters())
    unit = 4 * psi * (n - 1) / n  # Ψ·4B·(N-1)/N
    theory = {"ddp": 2, "zero1": 2, "zero2": 2, "zero3": 3, "zero3+prefetch": 3}
    if rank == 0:
        print(f"N={n}  Ψ={psi:,}  Ψ·4B·(N-1)/N = {unit / 2**20:.3f} MB  "
              f"tokens/rank/step={rows * tc.seq_len}")

    results = []
    for mode in MODES:
        model, ddp, opt = build(mode, mc, tc)
        times = []
        for step in range(args.steps + 1):
            x, y = ds.get_batch(step, tc.batch_size, tc.seq_len, tc.seed)
            x, y = x[rank * rows : (rank + 1) * rows], y[rank * rows : (rank + 1) * rows]
            dist.barrier()
            t0 = time.perf_counter()
            if step == 1:
                with count_comm() as stats:
                    one_step(mode, model, ddp, opt, x, y, tc)
            else:
                one_step(mode, model, ddp, opt, x, y, tc)
            if step > 0:  # step 0 = warm-up
                times.append(time.perf_counter() - t0)

        if mode.startswith("zero3"):
            opt.trace.clear()
            x, y = ds.get_batch(0, tc.batch_size, tc.seq_len, tc.seed)
            model(x[:rows], y[:rows])[1].backward()  # one more fwd+bwd, just for the trace
            opt.finish_grad_sync()
            opt.zero_grad()
            peak = opt.shards_numel() + max(k for _, _, k in opt.trace)
            largest = max(u.padded for u in opt.units)
        else:
            peak, largest = psi, None
        state = opt.state_numel() if hasattr(opt, "state_numel") else \
            sum(s.numel() for st in opt.state.values() for s in st.values() if s.dim() > 0)
        t = torch.tensor(statistics.median(times))
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        results.append((mode, stats, t.item(), peak, largest, state))

    if rank == 0:
        print(f"\n{'mode':<16}{'calls':>6}{'MB/rank':>10}{'×unit':>7}{'theory':>8}"
              f"{'step ms':>9}{'peak params':>13}{'opt state':>11}")
        for mode, stats, t, peak, largest, state in results:
            ratio = stats.total_bytes / unit
            print(f"{mode:<16}{stats.total_calls:>6}{stats.total_bytes / 2**20:>10.3f}"
                  f"{ratio:>7.3f}{theory[mode]:>8}{t * 1e3:>9.1f}{peak:>13,}{state:>11,}")
        print("\nper-op breakdown:")
        for mode, stats, *_ in results:
            print(f"--- {mode}\n{stats.table()}")
        largest = results[3][4]
        print(f"\nZeRO-3: Ψ/N = {psi / n:,.0f}, largest unit = {largest:,}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
