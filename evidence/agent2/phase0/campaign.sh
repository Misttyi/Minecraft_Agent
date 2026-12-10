#!/bin/bash
# Continues a single live campaign. The exclusive collector lock is held across reset/step/close.
set -eu
here=evidence/agent2/phase0
live=runs/demo/phase0_v1/raw/live
while ! flock -n "$live/run.lock" true; do sleep 8; done
for seed in 61241 61243 61244 61245 61242 61246 61247; do
  # Skip an allocated world if all its target chains already meet the split quota.
  set +e
  "$HOME/.local/share/mc-lwy/py38/bin/python" -m evidence.agent2.phase0.next_world "$seed"
  status=$?
  set -e
  if [ "$status" = 3 ]; then continue; fi
  if [ "$status" = 4 ]; then break; fi
  if [ "$status" != 0 ]; then exit "$status"; fi
  bash "$here/launch.sh" minerl "$seed" > "$here/live_$seed.log" 2>&1
done
