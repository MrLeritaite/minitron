"""W2D11 experiment: why ZeRO-3 frees with untyped_storage().resize_(0), not p.data = shard.

    python scripts/zero3_free_experiment.py

Model: 4 × Linear(1024, 1024) (4 MB of fp32 weights each). After the forward we walk the
autograd graph and add up the bytes of every distinct storage autograd saved for backward
(weights *and* activations), then run backward and check the grads.
  none    : nothing is freed (plain DDP)
  naive   : after each layer's forward, p.data = my 1/N slice (what you'd try first)
  resize  : ZeroOptimizer(stage=3): free = full.untyped_storage().resize_(0), re-gather into
            the same storage in the backward pre-hook
N is faked (world size 1 can't shard), so "my slice" for naive is 1/4 of the weight.
"""

import torch
import torch.nn as nn

from minitron.zero import ZeroOptimizer

H, L, N = 1024, 4, 4


def build():
    torch.manual_seed(0)
    return nn.Sequential(*[nn.Linear(H, H, bias=False) for _ in range(L)])


def saved_storages(loss):
    """{storage ptr: nbytes} of every tensor autograd saved, reachable from loss."""
    seen, out, stack = set(), {}, [loss.grad_fn]
    while stack:
        fn = stack.pop()
        if fn is None or fn in seen:
            continue
        seen.add(fn)
        for attr in dir(fn):
            if attr.startswith("_saved_"):
                try:
                    t = getattr(fn, attr)
                except RuntimeError:  # freed / not available
                    continue
                if isinstance(t, torch.Tensor):
                    s = t.untyped_storage()
                    out[s.data_ptr()] = s.nbytes()
        stack.extend(f for f, _ in fn.next_functions)
    return out


def weight_bytes(model):
    return sum(p.numel() * p.element_size() for p in model.parameters())


def run(mode, x, ref_grads=None):
    model = build()
    w_ptrs = {p.untyped_storage().data_ptr() for p in model.parameters()}
    opt = None
    if mode == "naive":
        for layer in model:
            def free(m, args, out):
                m.weight.data = m.weight.data.reshape(-1)[: H * H // N].clone()  # "my shard"
            layer.register_forward_hook(free)
    elif mode == "resize":
        opt = ZeroOptimizer(model, units=[[layer] for layer in model], stage=3)
        w_ptrs = set()  # weights now live in the units' flat buffers

    loss = model(x).pow(2).mean()
    saved = saved_storages(loss)
    if mode == "resize":
        alive = sum(u.full.untyped_storage().nbytes() for u in opt.units)
        held_w = alive
    else:
        held_w = sum(b for p, b in saved.items() if p in w_ptrs)
        if mode == "naive":
            # the old full weights are no longer the params' storage, but autograd still
            # holds them: count every saved storage of weight size
            held_w = sum(b for b in saved.values() if b == H * H * 4)
    current_params = sum(p.untyped_storage().nbytes() for p in model.parameters())
    if mode == "resize":
        # world size 1: the real shard is the whole unit; report the 1/N it would be at N
        current_params = sum(u.numel * 4 for u in opt.units) / N + held_w

    ok = "-"
    try:
        loss.backward()
        if mode == "resize":
            opt.finish_grad_sync()
            grads = opt.full_grads()
            grads = [grads[id(p)] for p in model.parameters()]
        else:
            grads = [p.grad for p in model.parameters()]
        if ref_grads is not None:
            ok = all(g is not None and g.shape == r.shape and torch.allclose(g, r, atol=1e-7)
                     for g, r in zip(grads, ref_grads))
    except RuntimeError as e:
        ok = f"backward failed: {str(e).splitlines()[0][:70]}"
        grads = None
    print(f"{mode:<7} | full weights still held after fwd: {held_w / 2**20:6.1f} MB | "
          f"param storage owned by the model: {current_params / 2**20:6.1f} MB | grads ok: {ok}")
    return grads


def main():
    x = torch.randn(64, H, generator=torch.Generator().manual_seed(1))
    print(f"{L} × Linear({H},{H}) fp32 = {L * H * H * 4 / 2**20:.0f} MB of weights, N={N}\n")
    ref = run("none", x)
    run("naive", x, ref)
    run("resize", x, ref)


if __name__ == "__main__":
    main()
