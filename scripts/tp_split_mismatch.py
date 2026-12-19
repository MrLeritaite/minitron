"""W3D1 experiment: what if w1 and w3 of SwiGLU are split differently?

    PYTHONPATH=. python scripts/tp_split_mismatch.py

Every case keeps all shard shapes valid, so nothing crashes. perm = which ffn units (columns
of the hidden activation) go to which shard: shard r gets perm[r*k : (r+1)*k].
"""

import torch

from minitron.layers import SwiGLU
from tp_sim import run_sharded, shard_swiglu


def permuted(ref, p1, p3, p2):
    """A SwiGLU whose w1 rows / w3 rows / w2 columns are reordered, ready to be chunked."""
    ffn, h = ref.w1.weight.shape
    m = SwiGLU(h, ffn).double()
    with torch.no_grad():
        m.w1.weight.copy_(ref.w1.weight[p1])
        m.w3.weight.copy_(ref.w3.weight[p3])
        m.w2.weight.copy_(ref.w2.weight[:, p2])
    return m


def main():
    torch.manual_seed(0)
    h, ffn = 128, 384
    ref = SwiGLU(h, ffn).double()
    x = torch.randn(2, 16, h, dtype=torch.float64)
    y = ref(x)

    print(f"{'tp':>3}  {'case':<44}{'rel. error':>12}")
    for tp in (2, 4):
        contig = torch.arange(ffn)
        strided = torch.cat([torch.arange(r, ffn, tp) for r in range(tp)])
        swapped = contig.roll(ffn // tp)  # shard r holds shard r-1's units
        cases = {
            "all contiguous (tp_sim)": (contig, contig, contig),
            "all strided (same split, other units)": (strided, strided, strided),
            "w3 strided, w1 + w2 contiguous": (contig, strided, contig),
            "w3 shards rolled by one rank": (contig, swapped, contig),
            "w3 strided, w2 follows w3": (contig, strided, strided),
        }
        for name, perms in cases.items():
            out = run_sharded(shard_swiglu(permuted(ref, *perms), tp), x)
            print(f"{tp:>3}  {name:<44}{((out - y).norm() / y.norm()).item():>12.2e}")


if __name__ == "__main__":
    main()
