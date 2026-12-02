"""Day 5 tests: custom autograd.Function Linear (minitron/autograd_ops.py).

Run:  .venv/bin/pytest tests/test_autograd_ops.py -v

Only the INTERFACE is fixed here; the math is yours.

    minitron/autograd_ops.py
        LinearFn(torch.autograd.Function)
            LinearFn.apply(x, W, b) -> y
                x: (..., in_features)   2D (n, in) and 3D (b, s, in) must both work
                W: (out_features, in_features)      same layout as nn.Linear.weight
                b: (out_features,) or None
                y: (..., out_features), same values as F.linear(x, W, b)
            backward is written by hand and respects ctx.needs_input_grad
            (no matmul work for an input that doesn't need a grad)
        MyLinear(in_features, out_features, bias=True)    nn.Module wrapping LinearFn
            parameters: weight (out, in), bias (out,) or None   (state_dict compatible with nn.Linear)
            forward(x) -> LinearFn.apply(x, self.weight, self.bias)

    Optional stretch (tests are skipped until it exists):
        RMSNormFn(torch.autograd.Function)
            RMSNormFn.apply(x, weight, eps) -> same values as minitron.layers.RMSNorm
            backward written by hand; grads for x and weight
"""
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils._python_dispatch import TorchDispatchMode

import minitron.autograd_ops as ops
from minitron.autograd_ops import LinearFn, MyLinear

IN, OUT = 6, 5
SHAPES = [(4, IN), (2, 3, IN)]          # 2D (n, h) and 3D (b, s, h)


@pytest.fixture(autouse=True)
def _seed():
    torch.manual_seed(0)


def _leaves(shape, dtype, bias=True):
    x = torch.randn(*shape, dtype=dtype, requires_grad=True)
    W = torch.randn(OUT, IN, dtype=dtype, requires_grad=True)
    b = torch.randn(OUT, dtype=dtype, requires_grad=True) if bias else None
    return x, W, b


# ---------------------------------------------------------------- forward
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("bias", [True, False])
def test_forward_matches_f_linear(shape, bias):
    x, W, b = _leaves(shape, torch.float32, bias)
    y = LinearFn.apply(x, W, b)
    assert y.shape == (*shape[:-1], OUT)
    torch.testing.assert_close(y, F.linear(x, W, b))


# ---------------------------------------------------------------- gradcheck (the "done when")
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("bias", [True, False])
def test_gradcheck(shape, bias):
    x, W, b = _leaves(shape, torch.float64, bias)
    assert torch.autograd.gradcheck(LinearFn.apply, (x, W, b))


@pytest.mark.parametrize("which", ["x", "W", "b"])
def test_gradcheck_single_input_requires_grad(which):
    x, W, b = _leaves((2, 3, IN), torch.float64)
    leaves = {"x": x, "W": W, "b": b}
    for name, t in leaves.items():
        t.requires_grad_(name == which)
    assert torch.autograd.gradcheck(LinearFn.apply, (x, W, b))


# ---------------------------------------------------------------- vs nn.Linear
@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("bias", [True, False])
def test_matches_nn_linear(shape, bias):
    ref = nn.Linear(IN, OUT, bias=bias)
    mine = MyLinear(IN, OUT, bias=bias)
    mine.load_state_dict(ref.state_dict())

    x_ref = torch.randn(*shape, requires_grad=True)
    x_mine = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(*shape[:-1], OUT)

    y_ref, y_mine = ref(x_ref), mine(x_mine)
    torch.testing.assert_close(y_mine, y_ref)
    y_ref.backward(grad_out)
    y_mine.backward(grad_out)

    torch.testing.assert_close(x_mine.grad, x_ref.grad)
    torch.testing.assert_close(mine.weight.grad, ref.weight.grad)
    if bias:
        torch.testing.assert_close(mine.bias.grad, ref.bias.grad)


def test_mylinear_parameters_and_uses_linearfn():
    m = MyLinear(IN, OUT)
    assert isinstance(m, nn.Module)
    assert m.weight.shape == (OUT, IN) and m.bias.shape == (OUT,)
    assert {n for n, _ in m.named_parameters()} == {"weight", "bias"}
    assert MyLinear(IN, OUT, bias=False).bias is None
    y = m(torch.randn(3, IN))
    assert type(y.grad_fn).__name__ == "LinearFnBackward"


def test_non_contiguous_grad_out():
    # The incoming gradient isn't always laid out like the forward output.
    x, W, b = _leaves((2, 3, IN), torch.float64)
    y = LinearFn.apply(x, W, b)
    r = torch.randn(3, 2, OUT, dtype=torch.float64)
    (y.transpose(0, 1) * r).sum().backward()
    gx, gW, gb = x.grad, W.grad, b.grad

    x2, W2, b2 = (t.detach().clone().requires_grad_(True) for t in (x, W, b))
    (F.linear(x2, W2, b2).transpose(0, 1) * r).sum().backward()
    torch.testing.assert_close(gx, x2.grad)
    torch.testing.assert_close(gW, W2.grad)
    torch.testing.assert_close(gb, b2.grad)


# ---------------------------------------------------------------- needs_input_grad
class _CountMatmuls(TorchDispatchMode):
    OPS = {torch.ops.aten.mm, torch.ops.aten.bmm, torch.ops.aten.addmm,
           torch.ops.aten.baddbmm, torch.ops.aten.mv, torch.ops.aten.dot}

    def __init__(self):
        super().__init__()
        self.n = 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func.overloadpacket in self.OPS:
            self.n += 1
        return func(*args, **(kwargs or {}))


@pytest.mark.parametrize("needs, expected_matmuls", [
    ({"x", "W", "b"}, 2),
    ({"x"}, 1),
    ({"W"}, 1),
    ({"b"}, 0),
])
def test_backward_respects_needs_input_grad(needs, expected_matmuls):
    x, W, b = _leaves((2, 3, IN), torch.float32)
    for name, t in {"x": x, "W": W, "b": b}.items():
        t.requires_grad_(name in needs)
    y = LinearFn.apply(x, W, b)
    grad_out = torch.randn_like(y)
    with _CountMatmuls() as counter:
        y.backward(grad_out)
    assert counter.n == expected_matmuls, f"{counter.n} matmul-family ops in backward"
    for name, t in {"x": x, "W": W, "b": b}.items():
        assert (t.grad is not None) == (name in needs), name


# ---------------------------------------------------------------- stretch: RMSNorm
needs_rmsnorm = pytest.mark.skipif(not hasattr(ops, "RMSNormFn"), reason="stretch: RMSNormFn not written yet")


@needs_rmsnorm
@pytest.mark.parametrize("shape", [(4, 8), (2, 3, 8)])
def test_rmsnorm_gradcheck(shape):
    x = torch.randn(*shape, dtype=torch.float64, requires_grad=True)
    w = torch.randn(shape[-1], dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(lambda x, w: ops.RMSNormFn.apply(x, w, 1e-5), (x, w))


@needs_rmsnorm
def test_rmsnorm_matches_layer():
    from minitron.layers import RMSNorm
    ref = RMSNorm(8, eps=1e-5)
    with torch.no_grad():
        ref.weight.copy_(torch.randn(8))
    w = ref.weight.detach().clone().requires_grad_(True)
    x_ref = torch.randn(2, 3, 8, requires_grad=True)
    x_mine = x_ref.detach().clone().requires_grad_(True)
    grad_out = torch.randn(2, 3, 8)

    y_ref, y_mine = ref(x_ref), ops.RMSNormFn.apply(x_mine, w, 1e-5)
    torch.testing.assert_close(y_mine, y_ref)
    y_ref.backward(grad_out)
    y_mine.backward(grad_out)
    torch.testing.assert_close(x_mine.grad, x_ref.grad)
    torch.testing.assert_close(w.grad, ref.weight.grad)
