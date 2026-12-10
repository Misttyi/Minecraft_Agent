#!/bin/bash
set -eu
export JAVA_HOME="$HOME/.local/share/mc-lwy/jdk8"
export PATH="$HOME/.local/share/mc-lwy/py38/bin:$JAVA_HOME/bin:/usr/local/bin:/usr/bin:/bin"
export PYTHONUNBUFFERED=1
export LIBGL_ALWAYS_SOFTWARE=1
exec xvfb-run -a python -m evidence.agent2.phase0.collect_v2 "$@"
