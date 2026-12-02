#!/usr/bin/env bash
# Launch N local processes with torchrun, rendezvous + gloo bound to loopback
# (plain `torchrun --standalone` hangs on macOS resolving the IPv6 hostname).
# Works on macOS (lo0) and Linux (lo); uses .venv/bin/torchrun if present, else torchrun on PATH.
# Usage: scripts/run.sh <nproc> <script.py> [args...]
set -euo pipefail
NPROC=${1:?usage: scripts/run.sh <nproc> <script.py> [args...]}; shift
cd "$(dirname "$0")/.."
if [[ "$(uname)" == "Darwin" ]]; then LOOPBACK=lo0; else LOOPBACK=lo; fi
export GLOO_SOCKET_IFNAME=${GLOO_SOCKET_IFNAME:-$LOOPBACK}
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
TORCHRUN=.venv/bin/torchrun; [[ -x "$TORCHRUN" ]] || TORCHRUN=torchrun
exec "$TORCHRUN" --nnodes=1 --nproc_per_node="$NPROC" \
  --master_addr=127.0.0.1 --master_port="${MASTER_PORT:-29500}" "$@"
