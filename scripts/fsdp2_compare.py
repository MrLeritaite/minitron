"""PyTorch FSDP2 (fully_shard) vs minitron ZeRO-3 on the tiny preset, CPU + gloo.

    scripts/run.sh 2 scripts/fsdp2_compare.py [--steps 20]

FSDP2 runs on cuda:0 when a GPU is visible (torch 2.6 FSDP2 can't run on CPU), the
collectives still use gloo. Same init, same data, same AdamW hyperparameters and clipping, fp32. FSDP2 wraps each Block,
then the root (wte + ln_f + lm_head stay in the root's group: the same units as
minitron.zero.default_units, except that the root is one unit instead of two).
"""

import argparse
import time

import torch
import torch.distributed as dist
from torch.distributed.device_mesh import DeviceMesh
from torch.distributed.fsdp import fully_shard

from minitron.comm_stats import count_comm
from minitron.config import TrainConfig, tiny_preset
from minitron.data import CharDataset
from minitron.model import GPT
from minitron.zero import ZeroOptimizer


def groups_of(model, wd):
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def run(kind, mc, tc, ds, steps, rank, n, device=torch.device("cpu")):
    torch.manual_seed(tc.seed)
    model = GPT(mc)
    rows = tc.batch_size // n
    if kind == "fsdp2":
        # torch 2.6 FSDP2 has no CPU path (CPU Stream has no record_event). With one GPU,
        # every rank puts its shard on cuda:0 and the collectives still go through gloo
        # (NCCL refuses two ranks on the same GPU).
        model.to(device)
        mesh = DeviceMesh.from_group(dist.group.WORLD, device.type)  # reuse the gloo group
        for block in model.transformer.h:
            fully_shard(block, mesh=mesh)
        fully_shard(model, mesh=mesh)
        opt = torch.optim.AdamW(groups_of(model, tc.weight_decay), lr=tc.lr, betas=tc.betas,
                                eps=tc.eps)
    else:
        opt = ZeroOptimizer(model, groups_of(model, tc.weight_decay), stage=3, lr=tc.lr,
                            betas=tc.betas, eps=tc.eps, grad_clip=tc.grad_clip)
    losses, norms, times, stats = [], [], [], None
    for step in range(steps):
        x, y = ds.get_batch(step, tc.batch_size, tc.seq_len, tc.seed)
        x, y = x[rank * rows : (rank + 1) * rows], y[rank * rows : (rank + 1) * rows]
        if kind == "fsdp2":
            x, y = x.to(device), y.to(device)
        t0 = time.perf_counter()
        ctx = count_comm() if step == 1 else None
        if ctx is not None:
            stats = ctx.__enter__()
        _, loss = model(x, y)
        loss.backward()
        if kind == "fsdp2":
            # fp32 grads: FSDP2 reduce-scatters with ReduceOp.AVG, which gloo runs as SUM
            # (grads come out N× too big; set_reduce_scatter_divide_factor doesn't help on
            # gloo either). Divide by hand so both sides clip and step on the mean grad.
            for q in model.parameters():
                q.grad.div_(n)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc.grad_clip)
            norm = norm.full_tensor() if hasattr(norm, "full_tensor") else norm
            opt.step()
            opt.zero_grad()
        else:
            opt.finish_grad_sync()
            norm = opt.step()
            opt.zero_grad()
        norms.append(float(norm))
        if ctx is not None:
            ctx.__exit__(None, None, None)
        times.append(time.perf_counter() - t0)
        l = loss.detach().float().cpu()
        dist.all_reduce(l)
        losses.append(l.item() / n)
    return losses, norms, sorted(times[1:])[len(times[1:]) // 2], stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--steps", type=int, default=20)
    args = p.parse_args()
    dist.init_process_group("gloo")
    rank, n = dist.get_rank(), dist.get_world_size()
    ds = CharDataset(TrainConfig.data_path)
    mc, tc = tiny_preset(ds.vocab_size)
    tc.lr, tc.warmup_steps = 1e-3, 0  # constant lr: no scheduler on either side

    mine, n_mine, t_mine, s_mine = run("zero3", mc, tc, ds, args.steps, rank, n)
    try:
        dev = torch.device("cuda", 0) if torch.cuda.is_available() else torch.device("cpu")
        theirs, n_theirs, t_theirs, s_theirs = run("fsdp2", mc, tc, ds, args.steps, rank, n, dev)
    except (AttributeError, RuntimeError) as e:  # torch 2.6 FSDP2 needs a real device backend
        if rank == 0:
            print(f"FSDP2 failed on this backend: {type(e).__name__}: {e}")
        dist.destroy_process_group()
        return
    if rank == 0:
        d = max(abs(a - b) for a, b in zip(mine, theirs))
        print(f"N={n} | {args.steps} steps | max|Δloss| ZeRO-3 vs FSDP2 = {d:.2e}")
        print(f"loss  ZeRO-3 {mine[0]:.6f} -> {mine[-1]:.6f} | FSDP2 {theirs[0]:.6f} -> {theirs[-1]:.6f}")
        print("grad norm (pre-clip), first 4 steps:")
        print("  ZeRO-3 " + " ".join(f"{v:.6f}" for v in n_mine[:4]))
        print("  FSDP2  " + " ".join(f"{v:.6f}" for v in n_theirs[:4]))
        print(f"median step  ZeRO-3 {t_mine * 1e3:.1f} ms | FSDP2 {t_theirs * 1e3:.1f} ms")
        print(f"--- ZeRO-3 comm (step 1)\n{s_mine.table()}")
        print(f"--- FSDP2 comm (step 1)\n{s_theirs.table()}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
