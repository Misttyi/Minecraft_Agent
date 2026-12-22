#!/bin/bash
set -eu
cd "$(dirname "$0")"
test ! -e Minecraft_V15/results/replay/craft_83.html
export _JAVA_OPTIONS='-Xmx1024m -XX:ActiveProcessorCount=4 -XX:+UseSerialGC'
bash run.sh -m scripts.v15_replay --seed 83 --rng 44717 > replay.log 2>&1
tail -2 replay.log
