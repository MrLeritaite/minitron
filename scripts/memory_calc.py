from dataclasses import dataclass
from typing import Optional

GB = 1e9  # decimal GB, as the tests specify


@dataclass
class ModelSpec:
    n_layers: int
    hidden: int
    n_heads: int
    vocab_size: int
    ffn_hidden: Optional[int] = None  # None -> 4 * hidden (GPT-2 convention)
    n_kv_heads: Optional[int] = None  # None -> n_heads (plain MHA)
    arch: str = "gpt2"                # "gpt2" | "llama"
    tied_embeddings: bool = False
    max_seq_len: int = 0              # learned position embeddings (GPT-2 only)

    def __post_init__(self):
        if self.arch not in ("gpt2", "llama"):
            raise ValueError(f"unknown arch {self.arch!r}, expected 'gpt2' or 'llama'")
        if self.ffn_hidden is None:
            self.ffn_hidden = 4 * self.hidden
        if self.n_kv_heads is None:
            self.n_kv_heads = self.n_heads


def count_params(spec: ModelSpec):
    assert spec.ffn_hidden is not None and spec.n_kv_heads is not None  # set in __post_init__
    h, L, V, f = spec.hidden, spec.n_layers, spec.vocab_size, spec.ffn_hidden
    head_dim = h // spec.n_heads
    kv_dim = spec.n_kv_heads * head_dim  # GQA: K and V project to fewer heads

    if spec.arch == "gpt2":
        # token + learned position embeddings
        embedding = V * h + spec.max_seq_len * h
        # fused QKV (h -> 3h) + output proj (h -> h), all with biases
        attention = L * ((h * 3 * h + 3 * h) + (h * h + h))
        # up (h -> f) + down (f -> h), with biases
        mlp = L * ((h * f + f) + (f * h + h))
        # 2 LayerNorms per block (weight + bias) + final LayerNorm
        norm = L * 2 * (2 * h) + 2 * h
    else:  # llama
        embedding = V * h
        # Q, K, V, O projections, no biases; K/V shrink under GQA
        attention = L * (h * h + 2 * h * kv_dim + h * h)
        # SwiGLU: gate + up (h -> f) and down (f -> h), no biases
        mlp = L * 3 * h * f
        # 2 RMSNorms per block (weight only) + final RMSNorm
        norm = L * 2 * h + h

    lm_head = 0 if spec.tied_embeddings else V * h
    total = embedding + attention + mlp + norm + lm_head
    return {
        "embedding": embedding,
        "attention": attention,
        "mlp": mlp,
        "norm": norm,
        "lm_head": lm_head,
        "total": total,
    }


def state_memory_bytes(total_params: int):
    weights = total_params * 2  # bf16
    grads = total_params * 2    # bf16
    master = total_params * 4   # fp32 master copy
    adam_m = total_params * 4   # fp32
    adam_v = total_params * 4   # fp32
    return {
        "weights": weights,
        "grads": grads,
        "master": master,
        "adam_m": adam_m,
        "adam_v": adam_v,
        "total": weights + grads + master + adam_m + adam_v,
    }


def activation_memory_bytes(spec: ModelSpec, seq_len: int, batch_size: int, flash: bool = False):
    """Activation bytes per Korthikanti et al.: s*b*h*L * (34 + 5*a*s/h).
    The 5*a*s/h term is the stored attention scores/softmax, which flash attention drops."""
    s, b, h, L, a = seq_len, batch_size, spec.hidden, spec.n_layers, spec.n_heads
    per_layer_factor = 34 if flash else 34 + 5 * a * s / h
    return s * b * h * L * per_layer_factor


def training_flops(n_params, tokens):
    return 6 * n_params * tokens


def gpu_hours(flops, peak_tflops, mfu):
    return flops / (peak_tflops * 1e12 * mfu * 3600)


def fits(spec: ModelSpec, seq_len: int, batch_size: int, gpu_mem_gb: float, flash: bool = False):
    state = state_memory_bytes(count_params(spec)["total"])["total"]
    activations = activation_memory_bytes(spec, seq_len, batch_size, flash=flash)
    return state + activations <= gpu_mem_gb * GB


def zero_memory_bytes(total_params: int, dp: int = 1, zero_stage: int = 0, k: int = 12):
    """Per-GPU bytes for bf16 weights (2) + bf16 grads (2) + K bytes of fp32 optimizer state
    (master 4 + Adam m 4 + v 4 = 12), with ZeRO stage 0-3 sharding across dp ranks.

    stage 0: nothing sharded  1: optimizer states  2: + grads  3: + weights
    """
    if zero_stage not in (0, 1, 2, 3):
        raise ValueError(f"zero_stage must be 0..3, got {zero_stage}")
    if dp < 1:
        raise ValueError(f"dp must be >= 1, got {dp}")
    weights = 2 * total_params / (dp if zero_stage >= 3 else 1)
    grads = 2 * total_params / (dp if zero_stage >= 2 else 1)
    optimizer = k * total_params / (dp if zero_stage >= 1 else 1)
    return {
        "weights": weights,
        "grads": grads,
        "optimizer": optimizer,
        "total": weights + grads + optimizer,
    }


PRESETS = {
    "gpt2-small": ModelSpec(n_layers=12, hidden=768, n_heads=12, vocab_size=50257,
                            arch="gpt2", tied_embeddings=True, max_seq_len=1024),
    "llama2-7b": ModelSpec(n_layers=32, hidden=4096, n_heads=32, vocab_size=32000,
                           ffn_hidden=11008, arch="llama"),
    "llama2-70b": ModelSpec(n_layers=80, hidden=8192, n_heads=64, n_kv_heads=8,
                            vocab_size=32000, ffn_hidden=28672, arch="llama"),
    "llama3-8b": ModelSpec(n_layers=32, hidden=4096, n_heads=32, n_kv_heads=8,
                           vocab_size=128256, ffn_hidden=14336, arch="llama"),
}


def main(argv=None) -> None:
    import argparse

    p = argparse.ArgumentParser(description="Per-GPU model-state memory under DP + ZeRO")
    p.add_argument("--model", choices=sorted(PRESETS), default="llama2-7b")
    p.add_argument("--dp", type=int, default=1, help="data-parallel degree N")
    p.add_argument("--zero-stage", type=int, choices=[0, 1, 2, 3], default=0)
    args = p.parse_args(argv)

    psi = count_params(PRESETS[args.model])["total"]
    m = zero_memory_bytes(psi, args.dp, args.zero_stage)
    print(f"{args.model}: {psi:,} params | DP={args.dp} ZeRO-{args.zero_stage} | per GPU:")
    for key in ("weights", "grads", "optimizer", "total"):
        print(f"  {key:<10} {m[key] / GB:8.2f} GB")


if __name__ == "__main__":
    main()
