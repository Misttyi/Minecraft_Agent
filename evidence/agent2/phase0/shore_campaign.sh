#!/bin/bash
set -eu
here=evidence/agent2/phase0
export JAVA_HOME="$HOME/.local/share/mc-lwy/jdk8"
export PATH="$HOME/.local/share/mc-lwy/py38/bin:$JAVA_HOME/bin:/usr/local/bin:/usr/bin:/bin"
export LIBGL_ALWAYS_SOFTWARE=1 PYTHONUNBUFFERED=1
while ! flock -n runs/demo/phase0_v1/raw/live/run.lock true; do sleep 10; done
for seed in 61301 61300 61303 61302 61305 61304 61307 61306; do
  set +e
  python -m evidence.agent2.phase0.next_world "$seed"
  rc=$?
  set -e
  if [ "$rc" = 3 ]; then continue; fi
  if [ "$rc" = 4 ]; then break; fi
  if [ "$rc" != 0 ]; then exit "$rc"; fi
  xvfb-run -a python -m evidence.agent2.phase0.shore_collect minerl "$seed" > "$here/live_$seed.log" 2>&1
done
