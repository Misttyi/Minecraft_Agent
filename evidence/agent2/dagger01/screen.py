"""Select independent natural shore spawns, preserving each reset and every accepted run."""

import argparse
import json
from pathlib import Path

import numpy as np

from evidence.agent2.collect import observed_factory
from evidence.agent2.dagger01.collect import Lesson
from evidence.agent2.table_lessons.collect import run
from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv


def survey(seeds, folder, limit):
    if min(seeds) < 3960 or max(seeds) > 4050:
        raise ValueError("Use the dedicated fresh seed range")
    folder.mkdir(exist_ok=True, parents=True)
    packets = []
    lesson = None

    def observe(info):
        packets[:] = [info]
        lesson.observe_items(info)

    env = TaskEnv(observed_factory([], observe), expert=Expert(seeds[0]), record=True)
    accepted = 0
    try:
        for seed in seeds:
            lesson = Lesson("water", False)
            lesson.water_only = True
            env.expert = Expert(seed)
            obs = env.reset("survive_day", seed)
            g = np.asarray(env.priv["grid"]).reshape(9, 21, 21)
            surface = np.any(g[1:5] == 7, axis=0)
            deep = (g[1:4] == 7).sum(axis=0) >= 2
            forest = len(env.priv["logs"])
            use = bool(surface.sum() >= 4 and deep.any() and forest)
            entry = dict(
                seed=seed,
                water_columns=int(surface.sum()),
                deep_columns=int(deep.sum()),
                logs=forest,
                accepted=use,
            )
            with (folder / f"screen_{seeds[0]}.jsonl").open("a", encoding="utf8") as out:
                out.write(json.dumps(entry) + "\n")
            print(entry, flush=True)
            if use:
                run(seed, folder, "water", 230, lesson, (env, obs, packets))
                accepted += 1
                if accepted >= limit:
                    break
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seeds", nargs="+", type=int)
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--limit", type=int, default=1)
    a = p.parse_args()
    survey(a.seeds, a.folder, a.limit)
