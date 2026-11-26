# minitron: project context

I'm learning Megatron-LM and Nanotron deeply by building **minitron**, a 4D-parallel LLM training
framework, from scratch. **I write the code myself**: help me understand and debug, but don't write
implementations for me (tests and specs are fine). The plan and tracker were built with another
assistant (Hermes); the full conversation is in `notes/hermes/hermes-conversation-full.md` (large,
git-ignored). Search it, don't read it whole.

## Plan (Nov 16 – Dec 31, 2026; Jan 2027 extension)
- W1 Nov 16–22: single-device reference model (Llama-style: RMSNorm, RoPE, GQA, SwiGLU), memory calculator, autograd.Function, deterministic training loop + golden losses/grads, hand-written ring all-reduce
- W2 Nov 23–29: DDP (bucketed, overlapped), ZeRO-1/2/3, bf16 mixed precision
- W3 Nov 30–Dec 6: tensor parallelism (Column/Row parallel, f/g ops), vocab-parallel CE, sequence parallelism, recompute
- W4 Dec 7–13: pipeline parallelism (AFAB, 1F1B, interleaved), DP×TP×PP grid, first GPU profiling
- W5 Dec 14–20: context parallelism (ring attention, zigzag), sharded checkpoints, ⭐ MoE + EP
- W6 Dec 21–27: read Nanotron + Megatron-Core end to end, mapping doc
- W7 Dec 28–31: capstone on 8×H100 vs Nanotron, blog post
- W8–W11 Jan 4–31: CUDA → Triton kernels → FlashAttention in Triton → custom comm layer

**Golden rule:** every parallel feature must match the single-device reference (loss and grads) before moving on.
Main reading: The Ultra-Scale Playbook (huggingface.co/spaces/nanotron/ultrascale-playbook).

## Where things are
- Tracker (main): Google Sheet https://docs.google.com/spreadsheets/d/1aK8NVGs_Fu5sVhdAuzRlBzI15Mx3HVdb9SO4AvZvecY
  (Daily Plan tab: Read / Derive / Build / Done when per day). Plan source: `~/minitron/` (build_tracker.py, schedule.json).
- Daily notes + detailed build specs: Obsidian `~/Desktop/Obsidian-Notes/Zettelkasten/minitron/Week N/WnDm <date> <phase>.md`
  (one page per day; the "🎯 Build spec" section says exactly what to build for that day).
- Repo layout: `minitron/` framework · `scripts/` entrypoints · `tests/` · `notes/` · `refs/` reference repos
  (picotron, nanotron, Megatron-LM, nanoGPT; git-ignored; read them only after my own attempt) · `drills/` (has its own CLAUDE.md).

## Tests (written for me; they fix the interface only, never reveal formulas)
- `tests/test_memory_calc.py`: Day 2, `scripts/memory_calc.py`
- `tests/test_layers.py`: Day 3, `minitron/config.py`, `minitron/layers.py` (Embedding, RMSNorm, RoPE)
- Run: `.venv/bin/pytest tests/<file> -v` (pytest.ini sets `pythonpath = .`)
- Don't change tests to make them pass. Don't put formulas or solutions in test comments/docstrings.

## Environment
- macOS, CPU only; Python 3.12 venv at `.venv` (torch 2.15).
- Multi-process: `scripts/run.sh <nproc> <script.py>`. Plain `torchrun --standalone` hangs on macOS;
  run.sh pins 127.0.0.1 and `GLOO_SOCKET_IFNAME=lo0`.
- Git: personal account. Remote `git@github-mrleritaite:MrLeritaite/minitron.git` (public), commit email mrleritaite@gmail.com.
