"""Run one complete real teacher episode per (task, seed); reuse one client."""
import argparse
import json
from pathlib import Path

import numpy as np

from mc_rl.expert import Expert
from mc_rl.macros import MACROS
from mc_rl.render import save_replay
from mc_rl.task_env import TaskEnv, make_base_factory
from survive_day.constants import EVAL_SEEDS


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs/demo/repair_v1"
EVIDENCE = ROOT / "evidence/agent2/repair_v1"


def collect(env, task, seed):
    stem = f"{task}_{seed}"
    report = DATA / (stem + ".json")
    if report.exists():
        return
    obs = env.reset(task, seed)
    rows = {key: [] for key in ("vec", "mask", "pov", "labels")}
    meals = []
    done = False
    while not done:
        choice = env.expert.act(env.state, env.priv, env.mem, env.tracker)
        action = MACROS.index(choice)
        if not obs["mask"][action]:
            raise ValueError(f"{stem} illegal teacher label {choice} at {env.mem.ticks}")
        for key in ("vec", "mask", "pov"):
            rows[key].append(obs[key].copy())
        rows["labels"].append(action)
        before = env.state
        obs, _, done, info = env.step(action)
        after = env.state
        if choice == "eat":
            meals.append({k: [before[k], after[k]] for k in ("ticks", "food", "meat", "hand")})
    ep = info["episode"]
    path = DATA / (stem + ".npz")
    np.savez_compressed(path, **{key: np.stack(values) for key, values in rows.items()})
    save_replay(str(EVIDENCE), stem, {"episode": ep, "seed": seed, "trace": env.trace,
                                      "frames": np.stack(env.frames)})
    row = dict(ep, complete=True, file=path.name, start=0, stop=len(rows["labels"]), meals=meals)
    report.write_text(json.dumps(row, ensure_ascii=False), encoding="utf8")
    print(stem, ep["success"], ep["decisions"], ep["milestones"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("tasks", nargs="+", choices=["wood", "craft", "tools", "hunt", "eat"])
    args = parser.parse_args()
    if args.seed in EVAL_SEEDS:
        parser.error("use a training seed")
    DATA.mkdir(parents=True, exist_ok=True)
    env = TaskEnv(make_base_factory("minerl"), expert=Expert(seed=args.seed), record=True)
    try:
        for task in args.tasks:
            collect(env, task, args.seed)
    finally:
        env.close()
