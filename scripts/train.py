import argparse
import json
import math
import os
import random
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Literal

import numpy as np
import torch
import torch.distributed as dist
from torch.profiler import ProfilerActivity, profile, record_function, schedule

from minitron.config import ModelConfig, TrainConfig, tiny_preset
from minitron.data import CharDataset
from minitron.dp import BucketDDP, NaiveDDP, OverlapDDP
from minitron.mixed_precision import MixedPrecisionOptimizer, Precision, cast_params
from minitron.model import GPT
from minitron.zero import ZeroOptimizer

GOLDEN_DIR = Path("tests/golden")
TRACE_PATH = Path("runs/trace.json")


def set_determinism(seed: int) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False


def lr_at(step: int, tc: TrainConfig) -> float:
    if step < tc.warmup_steps:
        # step 0 gets lr/warmup, not 0: a zero-LR first step would be wasted
        return tc.lr * (step + 1) / tc.warmup_steps
    decay_steps = tc.max_steps - tc.warmup_steps
    if decay_steps <= 0:
        return tc.lr
    progress = (step - tc.warmup_steps) / decay_steps  # 0 -> 1 over the decay phase
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))  # 1 -> 0, cosine-shaped
    return tc.min_lr + coeff * (tc.lr - tc.min_lr)


def build_optimizer(
    model: torch.nn.Module,
    tc: TrainConfig,
    precision: Precision = "fp32",
    all_reduce_grads: bool = False,
    zero_stage: int = 0,
    bucket_cap_mb: float = 1.0,
) -> torch.optim.Optimizer | MixedPrecisionOptimizer | ZeroOptimizer:
    decay = [p for p in model.parameters() if p.requires_grad and p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.requires_grad and p.dim() < 2]
    groups = [
        {"params": decay, "weight_decay": tc.weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    if zero_stage > 0:
        assert precision != "bf16-pure", "ZeRO keeps fp32 masters: use --precision fp32 or bf16"
        # flat fp32 master + m + v for my 1/N slice only; casts to bf16 itself if asked
        return ZeroOptimizer(
            model, groups, stage=zero_stage,
            dtype=torch.bfloat16 if precision == "bf16" else None,
            grad_clip=tc.grad_clip, lr=tc.lr, betas=tc.betas, eps=tc.eps,
            bucket_cap_mb=bucket_cap_mb,
        )
    if precision == "bf16":
        # casts the model to bf16 itself, after taking the fp32 masters
        return MixedPrecisionOptimizer(
            model, torch.optim.AdamW, groups, grad_clip=tc.grad_clip,
            all_reduce_grads=all_reduce_grads, lr=tc.lr, betas=tc.betas, eps=tc.eps,
        )
    if precision == "bf16-pure":
        cast_params(model, torch.bfloat16)  # the control: AdamW (and m, v) straight on bf16
    return torch.optim.AdamW(groups, lr=tc.lr, betas=tc.betas, eps=tc.eps)


def train(
    mc: ModelConfig,
    tc: TrainConfig,
    ds: CharDataset,
    profile_steps: bool = False,
    allreduce: Literal["torch", "ring"] = "torch",
    ddp: Literal["naive", "overlap", "bucket"] = "naive",
    bucket_cap_mb: float = 1.0,
    grad_accum: int = 1,
    precision: Precision = "fp32",
    zero_stage: int = 0,
) -> tuple[list[float], dict[str, torch.Tensor]]:
    assert ddp in ("naive", "overlap", "bucket"), f"unknown ddp={ddp!r}"
    assert precision in ("fp32", "bf16", "bf16-pure"), f"unknown precision={precision!r}"
    set_determinism(tc.seed)  # before GPT(): the seed decides the init weights
    model = GPT(mc)
    is_ddp = dist.is_initialized()
    if is_ddp:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
    else:
        rank = 0
        world_size = 1
    rows_per_rank = tc.batch_size // world_size

    assert (
        tc.batch_size % world_size == 0
    ), "batch size must be divisible by the world size"
    # global batch = world_size * micro_batch * grad_accum
    assert (
        rows_per_rank % grad_accum == 0
    ), "batch size must be divisible by world size * grad_accum"
    assert not (
        is_ddp and ddp == "overlap" and grad_accum > 1
    ), "OverlapDDP has no no_sync(): use ddp='naive' or 'bucket' with grad_accum > 1"
    micro_batch = rows_per_rank // grad_accum

    # before the DDP wrap: bf16 casts the params, and BucketDDP sizes its buffers from their dtype
    # bf16 + naive: the optimizer all-reduces the fp32 master grads instead of NaiveDDP
    mp = precision == "bf16"
    mp_reduce = mp and is_ddp and ddp == "naive" and zero_stage == 0
    opt = build_optimizer(
        model, tc, precision, all_reduce_grads=mp_reduce, zero_stage=zero_stage,
        bucket_cap_mb=bucket_cap_mb,
    )
    # ZeRO-2/3 do their own grad sync (reduce-scatter per bucket / per unit): no DDP wrapper
    zero_sync = zero_stage >= 2  # the optimizer reduce-scatters the grads itself
    owns_clip = mp or zero_stage > 0  # these optimizers clip inside step() and return the norm

    if is_ddp and not zero_sync:
        if ddp == "overlap":
            dp_model = OverlapDDP(model)
        elif ddp == "bucket":
            dp_model = BucketDDP(model, bucket_cap_mb=bucket_cap_mb)
        else:
            dp_model = NaiveDDP(model, allreduce)

    model.train()

    losses: list[float] = []
    grads_step1: dict[str, torch.Tensor] = {}
    tokens_per_step = tc.batch_size * tc.seq_len

    if profile_steps:
        # skip 1 step, warm up 1 (recorded but thrown away), record 5
        prof = profile(
            activities=[ProfilerActivity.CPU],
            schedule=schedule(wait=1, warmup=1, active=5, repeat=1),
            on_trace_ready=lambda p: p.export_chrome_trace(str(TRACE_PATH)),
            record_shapes=True,
            profile_memory=True,
        )
        TRACE_PATH.parent.mkdir(parents=True, exist_ok=True)
    else:
        prof = nullcontext()

    with prof:
        for step in range(tc.max_steps):
            t0 = time.perf_counter()
            x, y = ds.get_batch(step, tc.batch_size, tc.seq_len, tc.seed)
            x = x[rank * rows_per_rank : (rank + 1) * rows_per_rank]
            y = y[rank * rows_per_rank : (rank + 1) * rows_per_rank]

            lr = lr_at(step, tc)
            for g in opt.param_groups:
                g["lr"] = lr

            # rank r owns rows [r*rows_per_rank, (r+1)*rows_per_rank) of the global batch,
            # micro-batch k is the k-th block of micro_batch rows inside that slice
            micro_losses = []
            for k in range(grad_accum):
                xk = x[k * micro_batch : (k + 1) * micro_batch]
                yk = y[k * micro_batch : (k + 1) * micro_batch]
                last = k == grad_accum - 1
                if zero_sync and not last:
                    sync = opt.no_sync()
                elif is_ddp and ddp == "bucket" and not last:
                    sync = dp_model.no_sync()
                else:
                    sync = nullcontext()
                with sync:
                    with record_function("forward"):
                        _, loss = model(xk, yk)
                        loss = loss / grad_accum
                    with record_function("backward"):
                        loss.backward()
                micro_losses.append(loss.detach())
            loss = torch.stack(micro_losses).sum()

            if zero_sync:
                opt.finish_grad_sync()  # after this only my grad shard exists, p.grad is None
            if is_ddp:
                if zero_sync:
                    pass
                elif ddp == "overlap":
                    dp_model.finish_grad_sync()
                    if step == 0 and rank == 0:
                        print("hook order (step 0):")
                        for i, name in enumerate(dp_model.last_hook_order):
                            print(f"  {i:2d} {name}")
                elif ddp == "bucket":
                    dp_model.finish_grad_sync()  # bf16 run: reduced in bf16, half the bytes
                elif not mp_reduce:
                    dp_model.all_reduce_grads()
                loss_ddp = loss.detach().clone()

                dist.all_reduce(loss_ddp)
                loss_ddp /= world_size
                loss = loss_ddp

            if step == 0:
                if zero_sync:  # only grad shards are left: re-gather them (an extra all-gather)
                    full = opt.full_grads()
                    grads_step1 = {n: full[id(p)] for n, p in model.named_parameters()}
                else:
                    grads_step1 = {
                        n: p.grad.detach().clone() for n, p in model.named_parameters()
                    }

            with record_function("optimizer"):
                # returns the total norm BEFORE clipping: that's the one worth logging
                if owns_clip:
                    grad_norm = opt.step()  # clips on the fp32 (master) grads
                else:
                    grad_norm = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), tc.grad_clip
                    )
                    opt.step()
                if zero_sync:
                    opt.zero_grad()
                elif is_ddp and ddp == "bucket":
                    if owns_clip:
                        opt.zero_grad(set_to_none=False)  # drops the master grads
                    dp_model.zero_grad()  # in place: p.grad must stay a view into the buckets
                else:
                    opt.zero_grad(set_to_none=True)

            losses.append(loss.item())
            dt = time.perf_counter() - t0
            if rank == 0:
                print(
                    f"step {step:3d} | loss {losses[-1]:.6f} | lr {lr:.2e} | "
                    f"grad_norm {grad_norm.item():.4f} | {tokens_per_step / dt:,.0f} tok/s"
                )
            if profile_steps:
                prof.step()

    if profile_steps and rank == 0:
        print(prof.key_averages().table(sort_by="cpu_time_total", row_limit=15))
        print(f"trace written to {TRACE_PATH}, open it at https://ui.perfetto.dev")

    return losses, grads_step1


def save_golden(
    mc: ModelConfig,
    tc: TrainConfig,
    losses: list[float],
    grads_step1: dict[str, torch.Tensor],
) -> None:
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    with open(GOLDEN_DIR / "config.json", "w") as f:
        json.dump({"model": asdict(mc), "train": asdict(tc)}, f, indent=2)
    with open(GOLDEN_DIR / "losses.json", "w") as f:
        json.dump(losses, f, indent=2)  # Python floats round-trip exactly through json
    torch.save(grads_step1, GOLDEN_DIR / "grads_step1.pt")
    print(f"golden files written to {GOLDEN_DIR}/")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--save-golden", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument(
        "--check", action="store_true", help="train twice, assert bit-identical losses"
    )
    p.add_argument(
        "--allreduce",
        choices=["torch", "ring"],
        default="torch",
        help="gradient all-reduce used by NaiveDDP (only matters when DP > 1)",
    )
    p.add_argument(
        "--ddp",
        choices=["naive", "overlap", "bucket"],
        default="naive",
        help="DP wrapper: naive (all-reduce after backward), overlap (per-param hooks), "
        "bucket (size-capped buckets)",
    )
    p.add_argument("--bucket-cap-mb", type=float, default=1.0, help="BucketDDP bucket size cap")
    p.add_argument("--grad-accum", type=int, default=1, help="micro-batches per optimizer step")
    p.add_argument(
        "--precision",
        choices=["fp32", "bf16", "bf16-pure"],
        default="fp32",
        help="fp32 | bf16 (bf16 params/grads + fp32 masters) | bf16-pure (no masters, control)",
    )
    p.add_argument(
        "--zero-stage", type=int, choices=[0, 1, 2, 3], default=0,
        help="0 = plain optimizer, 1 = ZeRO-1 (optimizer states sharded across DP ranks), "
        "2 = ZeRO-2 (+ grads reduce-scattered, only my shard kept), "
        "3 = ZeRO-3 (+ params sharded, gathered per unit in forward/backward)",
    )
    args = p.parse_args()

    # torchrun sets WORLD_SIZE/RANK/MASTER_ADDR/...: only then are we a DP run
    if "WORLD_SIZE" in os.environ:
        dist.init_process_group("gloo")
    try:
        _main(args)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def _main(args: argparse.Namespace) -> None:
    rank = dist.get_rank() if dist.is_initialized() else 0
    world_size = dist.get_world_size() if dist.is_initialized() else 1

    ds = CharDataset(TrainConfig.data_path)
    mc, tc = tiny_preset(ds.vocab_size)

    losses, grads_step1 = train(
        mc, tc, ds, profile_steps=args.profile, allreduce=args.allreduce, ddp=args.ddp,
        bucket_cap_mb=args.bucket_cap_mb, grad_accum=args.grad_accum, precision=args.precision,
        zero_stage=args.zero_stage,
    )
    if rank == 0:
        print(
            f"DP={world_size} ({args.ddp}, {args.allreduce}, {args.precision}, "
            f"zero={args.zero_stage}) | "
            f"loss {losses[0]:.4f} -> {losses[-1]:.4f}"
        )

    if args.check:
        losses2, grads2 = train(
            mc, tc, ds, allreduce=args.allreduce, ddp=args.ddp,
            bucket_cap_mb=args.bucket_cap_mb, grad_accum=args.grad_accum,
            precision=args.precision, zero_stage=args.zero_stage,
        )
        same_loss = torch.equal(torch.tensor(losses), torch.tensor(losses2))
        same_grad = all(torch.equal(grads_step1[n], grads2[n]) for n in grads_step1)
        if rank == 0:
            print(
                f"bit-identical losses: {same_loss} | bit-identical step-1 grads: {same_grad}"
            )
        assert same_loss and same_grad, "run is not deterministic"

    if args.save_golden:
        # golden = the single-device reference; a DP>1 run is only close to it, never the source
        assert (
            world_size == 1
        ), "--save-golden is only allowed for the single-device run"
        assert args.precision == "fp32", "the golden reference is the fp32 run"
        assert args.zero_stage == 0, "the golden reference uses torch.optim.AdamW"
        save_golden(mc, tc, losses, grads_step1)


if __name__ == "__main__":
    main()
