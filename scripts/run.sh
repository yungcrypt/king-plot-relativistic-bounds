#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON_BIN:-$HOME/.cache/boltzmann_venv/bin/python}"
if [ ! -x "$PY" ]; then
  PY="python3"
fi

case "${1:---all}" in
  --test)
    "$PY" "$ROOT/tests/test_king_plot_paper3.py"
    ;;
  --figures)
    "$PY" "$ROOT/scripts/generate_paper3_figures.py"
    ;;
  --all)
    "$PY" "$ROOT/experiments/01_ca_yb_experimental_king_plot_audit.py"
    "$PY" "$ROOT/experiments/02_dks_king_plot_moments_and_fifth_force.py"
    "$PY" "$ROOT/experiments/03_finite_nucleus_casimir_spin_orbit_and_bulk.py"
    "$PY" "$ROOT/experiments/04_relativistic_king_plot_scaling_laws.py"
    "$PY" "$ROOT/scripts/generate_paper3_figures.py"
    "$PY" "$ROOT/tests/test_king_plot_paper3.py"
    ;;
  *)
    echo "Usage: $0 [--all|--test|--figures]" >&2
    exit 1
    ;;
esac
