"""Collect targeted real lessons at natural resource spawns and log every reset."""

import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from evidence.agent2.collect import DATA, EVIDENCE, ROOT, observed_factory, record_episode
from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv
from survive_day.constants import EVAL_SEEDS


def run(seeds, limit, task="torch", max_accepted=4):
    if set(seeds).intersection(EVAL_SEEDS):
        raise ValueError("Official evaluation seeds are reserved")
    packet = []
    env = TaskEnv(observed_factory(packet), expert=Expert(seeds[0]), record=True)
    revision = hashlib.sha256((ROOT / "mc_rl/expert.py").read_bytes()).hexdigest()
    successes = accepted_episodes = 0
    try:
        for seed in seeds:
            tag = "ore" if task == "torch" else "herd"
            stem = f"{task}_{seed}_{tag}"
            marker = DATA / (stem + ".jsonl")
            if marker.exists():
                successes += int(json.loads(marker.read_text())["success"])
                if successes >= limit:
                    break
                continue
            obs = env.reset(task, seed)
            grid = np.asarray(env.priv["grid"]).reshape(9, 21, 21)
            exposed = 0
            for h, z, x in np.argwhere(grid == 6):
                if 0 < h < 8 and 0 < x < 20 and 0 < z < 20:
                    exposed += int(
                        any(
                            grid[h + dh, z + dz, x + dx] == 1
                            for dh, dz, dx in ((1, 0, 0), (0, 0, 1), (0, 0, -1), (0, 1, 0), (0, -1, 0))
                        )
                    )
            logs = sum(-1 <= p[1] <= 4 for p in env.priv["logs"])
            herd = sum(
                e["name"] in ("Cow", "Pig") and e["dx"] ** 2 + e["dz"] ** 2 <= 24**2
                for e in env.priv["entities"]
            )
            accepted = bool(logs and (exposed if task == "torch" else herd >= 2))
            with (EVIDENCE / f"{tag}_screen_{seeds[0]}.jsonl").open("a", encoding="utf8") as f:
                f.write(
                    json.dumps(dict(seed=seed, logs=logs, exposed=exposed, herd=herd, accepted=accepted))
                    + "\n"
                )
            if accepted:
                accepted_episodes += 1
                record_episode(env, packet, obs, "minerl", DATA, stem, marker, revision)
                successes += int(json.loads(marker.read_text())["success"])
                if successes >= limit or accepted_episodes >= max_accepted:
                    break
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("seeds", nargs="+", type=int)
    p.add_argument("--successes", default=1, type=int)
    p.add_argument("--task", choices=("eat", "torch"), default="torch")
    p.add_argument("--max-accepted", type=int, default=4)
    args = p.parse_args()
    run(args.seeds, args.successes, args.task, args.max_accepted)
