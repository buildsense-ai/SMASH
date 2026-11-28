#!/bin/sh
# Usage: run.sh index|retrieve|answer|grade [opts] — v4.1 PATH/PYTHONPATH, native threads capped.
cd "$(dirname "$0")"
export PATH="$HOME/.local/share/mise/installs/node/latest/bin:$PATH"
export PYTHONPATH="$(ls recovery/wheels/*.whl | tr '\n' ':')"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 ORT_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
exec python3 -u flat_rag.py "$@"
