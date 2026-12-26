#!/usr/bin/env bash
# Standard low-load single-thread launcher for cymbal-lab experiments.
set -euo pipefail

export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
export BLIS_NUM_THREADS=1
export MPLBACKEND="Agg"

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

exec nice -n 15 nix develop path:. --override-input nixpkgs nixpkgs --no-write-lock-file --command "$@"
