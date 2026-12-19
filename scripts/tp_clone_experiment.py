"""W3D2 experiment: f and g without the clone() before the in-place all-reduce.

    scripts/run.sh 2 scripts/tp_clone_experiment.py

Each case runs the same graph with the ops of minitron/tp.py and with no-clone versions and
prints the relative error of the forward value and of the input grad (clone = reference).
"""

import torch
import torch.distributed as dist

from minitron.tp import copy_to_tp, reduce_from_tp


class _CopyNoClone(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        dist.all_reduce(grad)
        return grad


class _ReduceNoClone(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        dist.all_reduce(x)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return grad


def matmul_then_g(f, g, x, W):  # RowParallelLinear: matmul saves x and W, not its output
    return g(x @ W)


def exp_then_g(f, g, x, W):  # exp saves its output for backward
    return g((x @ W).exp())


def g_input_reused(f, g, x, W):  # the partial output is also read after g
    h = x @ W
    return g(h) + h


def two_f_on_one_sum(f, g, x, W):  # add hands the same grad tensor to both f's
    return f(x) + f(2 * x)


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def run(case, f, g, x_val, W):
    x = x_val.clone().requires_grad_(True)
    y = case(f, g, x, W)
    out = y.detach().clone()
    y.backward(torch.ones_like(y))
    return out, x.grad


def main():
    dist.init_process_group("gloo")
    rank = dist.get_rank()
    torch.manual_seed(0)
    x_val = torch.randn(4, 8, dtype=torch.float64)
    torch.manual_seed(1 + rank)
    W = 0.3 * torch.randn(8, 8, dtype=torch.float64)  # my shard: differs per rank

    if rank == 0:
        print(f"{'case':<20}{'fwd rel. error':>16}{'grad rel. error':>17}")
    for case in (matmul_then_g, exp_then_g, g_input_reused, two_f_on_one_sum):
        y_ref, gx_ref = run(case, copy_to_tp, reduce_from_tp, x_val, W)
        try:
            y, gx = run(case, _CopyNoClone.apply, _ReduceNoClone.apply, x_val, W)
            line = f"{rel(y, y_ref):>16.2e}{rel(gx, gx_ref):>17.2e}"
        except RuntimeError as e:
            line = f"  RuntimeError: {str(e).splitlines()[0][:120]}"
        if rank == 0:
            print(f"{case.__name__:<20}{line}")
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
