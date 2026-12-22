#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/Minecraft_V15"
export JAVA_HOME="$HOME/miniconda3/envs/mc"
export PATH="$JAVA_HOME/bin:$HOME/mc_real_v120/x11-tools/usr/bin:$PATH"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 LP_NUM_THREADS=2 LIBGL_ALWAYS_SOFTWARE=1
unset PYTHONPATH
exec xvfb-run -a -s '-screen 0 1024x768x24 +extension GLX +extension RANDR -noreset' python -B "$@"