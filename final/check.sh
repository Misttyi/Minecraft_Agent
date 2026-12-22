#!/bin/bash
set -eu
base=$PWD
export PATH="$HOME/miniconda3/envs/mc/bin:$PATH" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONWARNINGS=ignore
unset PYTHONPATH
tree=$(python -B -c "import json; print(json.load(open('$1/manifest.json'))['clean'])")
cd "$tree"
exec > "$base/$1/checks.log" 2>&1
python -B - < "$base/verify_clean.py"
python -B -m unittest discover -s tests -v
