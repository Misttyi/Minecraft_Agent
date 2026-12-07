"""Collect complete natural episodes with the project TaskEnv, one file per world and task."""
import argparse
import json
from pathlib import Path

import numpy as np

from mc_rl.expert import Expert
from mc_rl.macros import MACROS
from mc_rl.render import save_replay
from mc_rl.task_env import TaskEnv, make_base_factory
from survive_day.constants import EVAL_SEEDS

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "runs/demo/route3_fresh"
EVIDENCE = ROOT / "evidence/agent2"


def extras(env):
    st = env.state
    priv = env.priv or {}
    names = ("cobblestone", "sealed", "air", "table_near", "dist", "raw_meat")
    frame = {k: float(st[k]) for k in names}
    frame.update(shaft=env.expert.shaft_depth(st),
                 table_pos=env.mem.table_pos, targets=priv.get("entities", []))
    return frame


def collect(kind, seed, tasks):
    if seed in EVAL_SEEDS:
        raise ValueError("Official evaluation seed")
    env = TaskEnv(make_base_factory(kind), expert=Expert(seed), record=True)
    folder = DATA if kind == "minerl" else EVIDENCE / "mock"
    folder.mkdir(parents=True, exist_ok=True)
    try:
        for task in tasks:
            stem = f"{task}_{seed}"
            marker = folder / (stem + ".jsonl")
            if marker.exists():
                continue
            obs = env.reset(task, seed)
            env.trace[-1].update(extras(env))
            rows = {k: [] for k in ("labels", "pov", "vec", "mask")}
            done = False
            while not done:
                name = env.expert.act(env.state, env.priv, env.mem, env.tracker)
                index = MACROS.index(name)
                if not obs["mask"][index]:
                    raise ValueError((stem, env.mem.ticks, name))
                for key in ("pov", "vec", "mask"):
                    rows[key].append(obs[key].copy())
                rows["labels"].append(index)
                obs, _, done, info = env.step(index)
                env.trace[-1].update(extras(env))
            ep = info["episode"]
            if kind == "minerl":
                np.savez_compressed(folder / (stem + ".npz"), **{k: np.stack(v) for k,v in rows.items()})
            save_replay(str(EVIDENCE if kind == "minerl" else folder), stem,
                        dict(trace=env.trace, frames=np.stack(env.frames), episode=ep, seed=seed))
            marker.write_text(json.dumps(ep) + "\n", encoding="utf8")
            print(stem, ep["success"], ep["survival_steps"], ep["score"], ep["milestones"], flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=("mock", "minerl"))
    p.add_argument("seed", type=int)
    p.add_argument("tasks", nargs="+")
    args = p.parse_args()
    collect(args.kind, args.seed, args.tasks)

