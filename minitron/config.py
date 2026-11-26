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
            raise ValueError("The number of hidden should be divisible by the number of heads")
        if self.n_heads % self.n_kv_heads != 0:
            raise ValueError("The number of heads should be divisible by the number of kv heads")