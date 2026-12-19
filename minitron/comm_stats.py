"""Count collective calls and the bytes each rank sends, without changing what they do.

    with count_comm() as stats:
        ...one training step...
    print(stats.table())

Bytes are what one rank *sends* with a ring algorithm (the bandwidth term of the cost):
all-reduce 2(N-1)/N·S, reduce-scatter and all-gather (N-1)/N·S, where S is the size of
the full (unsharded) tensor. Only the outermost call is counted: ring_all_reduce calls
ring_reduce_scatter + ring_all_gather, and those inner calls are not counted again.
"""

from collections import defaultdict
from contextlib import contextmanager
from dataclasses import dataclass, field

import torch
import torch.distributed as dist

from minitron import comm


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def _world() -> int:
    return dist.get_world_size() if dist.is_initialized() else 1


def _arg(args, kwargs, i, name):
    """Positional argument i, or keyword `name` (FSDP2 calls the collectives with kwargs)."""
    return args[i] if len(args) > i else kwargs[name]


def _ar(*a, **k):  # all_reduce(tensor) / ring_all_reduce(t)
    n = _world()
    return 2 * (n - 1) / n * _nbytes(_arg(a, k, 0, "tensor") if a or "tensor" in k
                                     else _arg(a, k, 0, "t"))


def _rs(*a, **k):  # ring_reduce_scatter(t): t is the full tensor
    n = _world()
    return (n - 1) / n * _nbytes(_arg(a, k, 0, "t"))


def _ag_ring(*a, **k):  # ring_all_gather(chunk, out=None)
    n = _world()
    out = a[1] if len(a) > 1 else k.get("out")
    if out is not None:
        return (n - 1) / n * _nbytes(out)
    return (n - 1) * _nbytes(_arg(a, k, 0, "chunk"))


def _ag_list(*a, **k):  # dist.all_gather(tensor_list, tensor)
    return (_world() - 1) * _nbytes(_arg(a, k, 1, "tensor"))


def _ag_into(*a, **k):  # dist.all_gather_into_tensor(output_tensor, input_tensor)
    return (_world() - 1) * _nbytes(_arg(a, k, 1, "input_tensor"))


def _rs_tensor(*a, **k):  # dist.reduce_scatter_tensor(output, input): input is the full tensor
    n = _world()
    return (n - 1) / n * _nbytes(_arg(a, k, 1, "input"))


def _bcast(*a, **k):
    return _nbytes(_arg(a, k, 0, "tensor"))


# (module, attribute, bytes formula)
_TARGETS = [
    (dist, "all_reduce", _ar),
    (dist, "all_gather", _ag_list),
    (dist, "all_gather_into_tensor", _ag_into),
    (dist, "reduce_scatter_tensor", _rs_tensor),
    (dist, "broadcast", _bcast),
    (comm, "ring_all_reduce", _ar),
    (comm, "ring_reduce_scatter", _rs),
    (comm, "ring_all_gather", _ag_ring),
]


@dataclass
class CommStats:
    calls: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    bytes: dict[str, float] = field(default_factory=lambda: defaultdict(float))

    @property
    def total_bytes(self) -> float:
        return sum(self.bytes.values())

    @property
    def total_calls(self) -> int:
        return sum(self.calls.values())

    def table(self) -> str:
        rows = [f"{'op':<24}{'calls':>7}{'MB sent/rank':>15}"]
        for op in sorted(self.calls):
            rows.append(f"{op:<24}{self.calls[op]:>7}{self.bytes[op] / 2**20:>15.3f}")
        rows.append(f"{'total':<24}{self.total_calls:>7}{self.total_bytes / 2**20:>15.3f}")
        return "\n".join(rows)


@contextmanager
def count_comm():
    stats = CommStats()
    depth = [0]
    saved = []

    def wrap(name, fn, formula):
        def counted(*args, **kwargs):
            if depth[0] == 0:
                stats.calls[name] += 1
                stats.bytes[name] += formula(*args, **kwargs)
            depth[0] += 1
            try:
                return fn(*args, **kwargs)
            finally:
                depth[0] -= 1

        return counted

    for mod, attr, formula in _TARGETS:
        fn = getattr(mod, attr)
        saved.append((mod, attr, fn))
        setattr(mod, attr, wrap(attr, fn, formula))
    try:
        yield stats
    finally:
        for mod, attr, fn in saved:
            setattr(mod, attr, fn)
