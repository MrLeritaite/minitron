from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int
    hidden: int
    n_layers: int
    n_heads: int
    n_kv_heads: int
    ffn_hidden: int
    max_seq_len: int
    rope_theta: float = 10000.0
    norm_eps: float = 1e-5
    tie_embeddings: bool = False

    def __post_init__(self):
        if self.hidden % self.n_heads != 0:
            raise ValueError(
                "The number of hidden should be divisible by the number of heads"
            )
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError(
                "The number of heads should be divisible by the number of kv heads"
            )


@dataclass
class TrainConfig:
    """Everything about the run that isn't the model's shape.

    W2+ will add parallelism fields here (dp_size, zero_stage, ...).
    """

    seed: int = 1337
    batch_size: int = 8
    seq_len: int = 128
    max_steps: int = 50
    lr: float = 1e-3
    min_lr: float = 1e-4
    weight_decay: float = 0.1
    betas: tuple[float, float] = (0.9, 0.95)
    eps: float = 1e-8
    warmup_steps: int = 5
    grad_clip: float = 1.0
    data_path: str = "data/input.txt"

    def __post_init__(self):
        if not 0 <= self.warmup_steps <= self.max_steps:
            raise ValueError("warmup_steps must be between 0 and max_steps")
        if not 0 <= self.min_lr <= self.lr:
            raise ValueError("min_lr must be between 0 and lr")


def tiny_preset(vocab_size: int) -> tuple[ModelConfig, TrainConfig]:
    """The single-device reference config (W1D6). Every parallel run reuses it.

    Model: L=4, h=128, heads=4, kv_heads=2, s=128. vocab_size comes from the dataset.
    """
    tc = TrainConfig()
    mc = ModelConfig(
        vocab_size=vocab_size,
        hidden=128,
        n_layers=4,
        n_heads=4,
        n_kv_heads=2,
        ffn_hidden=384,
        max_seq_len=tc.seq_len,
    )
    return mc, tc
