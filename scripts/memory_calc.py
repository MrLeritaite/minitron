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
