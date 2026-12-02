from typing import Any

import torch
import torch.nn as nn


class LinearFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, W, b):
        if b is not None:
            out = x @ W.T + b
        else:
            out = x @ W.T

        ctx.save_for_backward(x, W, b)
        return out

    @staticmethod
    def backward(ctx, grad_out):
        x, W, b = ctx.saved_tensors

        grad_x = grad_W = grad_b = None  # default: "no gradient for this input"
        g2 = grad_out.reshape(-1, grad_out.size(-1))  # (rows, out)

        if ctx.needs_input_grad[0]:
            grad_x = grad_out @ W  # (..., in): keeps x's batch shape
        if ctx.needs_input_grad[1]:
            x2 = x.reshape(-1, x.size(-1))  # (rows, in)
            grad_W = g2.T @ x2  # (out, in): sums over every row
        if b is not None and ctx.needs_input_grad[2]:
            grad_b = g2.sum(dim=0)

        return grad_x, grad_W, grad_b


class MyLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True):
        super().__init__()
        self.weight = nn.Parameter(
            torch.randn(out_features, in_features) * 0.02
        )  # (out, in)
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))  # (out,)
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        return LinearFn.apply(x, self.weight, self.bias)
