"""Day 2 tests for scripts/memory_calc.py.

Run:  .venv/bin/pytest tests/test_memory_calc.py -v

Only the INTERFACE is fixed here; every formula is yours to derive. Units: bytes, GB = 1e9.

    ModelSpec(n_layers, hidden, n_heads, vocab_size, ffn_hidden=None, n_kv_heads=None,
              arch="gpt2" | "llama", tied_embeddings=False, max_seq_len=0)
        arch="gpt2"  -> the GPT-2 architecture (as in HF `gpt2`)
        arch="llama" -> the Llama architecture (as in HF Llama-2 / Llama-3)

    count_params(spec)                  -> dict: embedding, attention, mlp, norm, lm_head, total
    state_memory_bytes(n_params)        -> dict: weights, grads, master, adam_m, adam_v, total
                                           (bf16 mixed precision + Adam, as in the Playbook)
    activation_memory_bytes(spec, seq_len, batch_size, flash=False) -> bytes
    training_flops(n_params, tokens)    -> FLOPs
    gpu_hours(flops, peak_tflops, mfu)  -> GPU-hours
    fits(spec, seq_len, batch_size, gpu_mem_gb, flash=False) -> bool

Expected numbers are published parameter counts or values derived from the readings.
"""
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))

from memory_calc import (  # noqa: E402
    ModelSpec,
    activation_memory_bytes,
    count_params,
    fits,
    gpu_hours,
    state_memory_bytes,
    training_flops,
)

# ---------------------------------------------------------------- reference models
GPT2_SMALL = ModelSpec(n_layers=12, hidden=768, n_heads=12, vocab_size=50257,
                       arch="gpt2", tied_embeddings=True, max_seq_len=1024)
LLAMA2_7B = ModelSpec(n_layers=32, hidden=4096, n_heads=32, vocab_size=32000,
                      ffn_hidden=11008, arch="llama")
LLAMA2_70B = ModelSpec(n_layers=80, hidden=8192, n_heads=64, n_kv_heads=8, vocab_size=32000,
                       ffn_hidden=28672, arch="llama")
LLAMA3_8B = ModelSpec(n_layers=32, hidden=4096, n_heads=32, n_kv_heads=8, vocab_size=128256,
                      ffn_hidden=14336, arch="llama")


# ---------------------------------------------------------------- 1. parameter counts
@pytest.mark.parametrize("spec, expected", [
    (GPT2_SMALL, 124_439_808),     # HF gpt2
    (LLAMA2_7B, 6_738_415_616),    # meta-llama/Llama-2-7b-hf
    (LLAMA2_70B, 68_976_648_192),  # meta-llama/Llama-2-70b-hf  (exercises GQA)
    (LLAMA3_8B, 8_030_261_248),    # meta-llama/Meta-Llama-3-8B (GQA + big vocab)
], ids=["gpt2-small", "llama2-7b", "llama2-70b", "llama3-8b"])
def test_total_params(spec, expected):
    assert count_params(spec)["total"] == expected


def test_breakdown_sums_to_total():
    for spec in (GPT2_SMALL, LLAMA2_7B, LLAMA2_70B):
        p = count_params(spec)
        parts = p["embedding"] + p["attention"] + p["mlp"] + p["norm"] + p["lm_head"]
        assert parts == p["total"]


def test_gpt2_breakdown():
    p = count_params(GPT2_SMALL)
    assert p["embedding"] == 39_383_808
    assert p["attention"] == 28_348_416
    assert p["mlp"] == 56_669_184
    assert p["norm"] == 38_400
    assert p["lm_head"] == 0


def test_llama2_7b_breakdown():
    p = count_params(LLAMA2_7B)
    assert p["embedding"] == 131_072_000
    assert p["lm_head"] == 131_072_000
    assert p["attention"] == 2_147_483_648
    assert p["mlp"] == 4_328_521_728
    assert p["norm"] == 266_240


def test_playbook_formula_gap():
    """The Playbook's formula N = h*V + L*(12h^2 + 13h) + 2h undercounts GPT-2.
    Explain the gap in your notes."""
    h, V, L = 768, 50257, 12
    playbook = h * V + L * (12 * h * h + 13 * h) + 2 * h
    assert count_params(GPT2_SMALL)["total"] - playbook == 786_432


def test_gqa_shrinks_only_attention():
    mha = ModelSpec(n_layers=2, hidden=512, n_heads=8, vocab_size=1000, ffn_hidden=1376, arch="llama")
    gqa = ModelSpec(n_layers=2, hidden=512, n_heads=8, n_kv_heads=2, vocab_size=1000, ffn_hidden=1376,
                    arch="llama")
    a, b = count_params(mha), count_params(gqa)
    assert b["attention"] < a["attention"]
    assert (a["mlp"], a["embedding"], a["norm"]) == (b["mlp"], b["embedding"], b["norm"])
    assert a["attention"] - b["attention"] == 786_432


def test_tying_removes_lm_head():
    untied = count_params(ModelSpec(n_layers=1, hidden=64, n_heads=4, vocab_size=100, arch="llama",
                                    ffn_hidden=172))
    tied = count_params(ModelSpec(n_layers=1, hidden=64, n_heads=4, vocab_size=100, arch="llama",
                                  ffn_hidden=172, tied_embeddings=True))
    assert untied["lm_head"] == 6_400 and tied["lm_head"] == 0
    assert untied["total"] - tied["total"] == 6_400


# ---------------------------------------------------------------- 2. weights / grads / optimizer
def test_bytes_per_param():
    m = state_memory_bytes(1_000)
    assert m["total"] == 16_000
    assert m["total"] == m["weights"] + m["grads"] + m["master"] + m["adam_m"] + m["adam_v"]


def test_7b_states_do_not_fit_on_80gb():
    n = count_params(LLAMA2_7B)["total"]
    total = state_memory_bytes(n)["total"]
    assert total == pytest.approx(107.8e9, rel=1e-3)
    assert total > 80e9


# ---------------------------------------------------------------- 3. activations
def test_activation_formula_llama2_7b():
    assert activation_memory_bytes(LLAMA2_7B, seq_len=4096, batch_size=1) == pytest.approx(104_152_956_928)


def test_flash_drops_attention_scores():
    with_scores = activation_memory_bytes(LLAMA2_7B, 4096, 1)
    flash = activation_memory_bytes(LLAMA2_7B, 4096, 1, flash=True)
    assert flash == pytest.approx(18_253_611_008)
    assert flash < with_scores


def test_activation_scaling():
    base = activation_memory_bytes(LLAMA2_7B, 2048, 1)
    assert activation_memory_bytes(LLAMA2_7B, 2048, 4) == pytest.approx(4 * base)
    assert activation_memory_bytes(LLAMA2_7B, 4096, 1) > 2 * base
    assert activation_memory_bytes(LLAMA2_7B, 4096, 1, flash=True) == pytest.approx(
        2 * activation_memory_bytes(LLAMA2_7B, 2048, 1, flash=True))


# ---------------------------------------------------------------- 4. fits on a GPU?
def test_fits():
    assert fits(GPT2_SMALL, seq_len=1024, batch_size=8, gpu_mem_gb=80)
    assert not fits(LLAMA2_7B, seq_len=1, batch_size=1, gpu_mem_gb=80, flash=True)


# ---------------------------------------------------------------- 5. FLOPs and GPU-hours
def test_training_flops():
    assert training_flops(1e9, 1e12) == pytest.approx(6e21)


def test_llama2_7b_gpu_hours_matches_meta():
    """Llama-2-7B: 2T tokens on A100 (312 bf16 TFLOPs). Meta reported 184,320 GPU-hours."""
    n = count_params(LLAMA2_7B)["total"]
    hours = gpu_hours(training_flops(n, 2e12), peak_tflops=312, mfu=0.40)
    assert hours == pytest.approx(180_000, rel=0.01)
    assert hours == pytest.approx(184_320, rel=0.05)   # within 5% of the real number


# ---------------------------------------------------------------- 6. CLI
def test_cli_help_runs():
    r = subprocess.run([sys.executable, str(SCRIPTS / "memory_calc.py"), "--help"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
