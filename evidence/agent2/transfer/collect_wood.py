"""Bounded, natural-start recovery lessons. Setup actions are kept out of all BC rows."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np

from evidence.agent2.collect import ROOT, extras, observed_factory
from mc_rl.expert import Expert
from mc_rl.macros import MACROS
from mc_rl.task_env import TaskEnv
from survive_day.constants import EVAL_SEEDS


def record(seed, scenario, folder, limit):
    if seed in EVAL_SEEDS or seed in (3860, 3861, 3862):
        raise ValueError("Reserved evaluation world")
    task = "shelter" if scenario == "shelter" else "survive_day"
    name = f"{task}_{seed}_{scenario}"
    folder.mkdir(parents=True, exist_ok=True)
    if (folder / (name + ".npz")).exists():
        raise FileExistsError(name)
    packet = []
    env = TaskEnv(observed_factory(packet), expert=Expert(seed), record=True)
    try:
        obs = env.reset(task, seed)
        rows = {k: [] for k in ("pov", "vec", "mask", "labels")}
        setup = []
        swings = 0
        correcting = scenario == "natural"
        active = False
        wet_seen = False
        dry_steps = 0
        for i in range(limit + 1):
            st, priv = env.state, env.priv
            grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
            logs = priv.get("logs", [])
            frame = env.trace[-1]
            frame.update(extras(env, packet))
            frame.update(foot=int(grid[3, 10, 10]), ground=int(grid[2, 10, 10]),
                         near_water=bool(np.any(grid[2:5, 5:16, 5:16] == 7)),
                         relief=int(np.ptp(np.argmax(grid[:, 7:14, 7:14] == 1, axis=0))),
                         generic_items=sum(e["name"] == "item" for e in priv.get("entities", [])))
            dry = frame["foot"] == 1 and frame["ground"] not in (1, 3, 7, 8)
            wet_seen |= frame["foot"] == 7 and st["air"] < 295
            dry_steps = dry_steps + 1 if wet_seen and dry and st["air"] >= 300 else 0
            stop = scenario == "water" and dry_steps >= 5
            if scenario == "dusk":
                stop = (st["sealed"] and st["ticks"] >= 10800) or st["ticks"] >= 12200
            elif scenario == "shelter":
                stop = st["sealed"] and (env.expert.shaft_depth(st) or 0) >= 2.95
            elif scenario != "water":
                stop = st["wooden_pickaxe"] and st["wooden_sword"]
            if i == limit or (i and (done or stop)):
                break
            ray = priv.get("ray") or {}
            close = any(math.hypot(p[0], p[2]) < 5 and abs(p[1]) < 4 for p in logs)
            move = None
            if scenario == "water" and not wet_seen and len(setup) < 90:
                if frame["foot"] == 7:
                    # A shallow shelf keeps the player's head above water. Approach a deeper column.
                    deep = np.argwhere((grid[1] == 7) & (grid[2] == 7) & (grid[3] == 7))
                    if frame["ground"] == 7 or not len(deep):
                        move = "noop"
                    else:
                        dz, dx = min(deep - 10, key=lambda a: a[0]**2 + a[1]**2)
                        yaw = math.degrees(math.atan2(-dx, dz))
                        move = env.expert._turn_towards(st, yaw) or "forward"
                else:
                    pool = np.argwhere(np.any(grid[1:5] == 7, axis=0))
                    if len(pool):
                        dz, dx = min(pool - 10, key=lambda a: a[0]**2 + a[1]**2)
                        yaw = math.degrees(math.atan2(-dx, dz))
                        move = env.expert._turn_towards(st, yaw) or "forward"
            if scenario in ("down", "slope") and not correcting and not st["log"] and (active or close):
                active = True
                if len(setup) >= 12:
                    correcting = True
                elif st["pitch"] < 60:
                    move = "look_down"
                elif scenario == "slope" and swings < 2 and ray.get("type") in ("dirt", "sand", "stone"):
                    swings += 1
                    move = "chop"
                else:
                    correcting = True
            if move is None:
                move = env.expert.act(st, priv, env.mem, env.tracker)
            else:
                setup.append(i)
            action = MACROS.index(move)
            if not obs["mask"][action]:
                raise ValueError((i, move))
            for key in ("vec", "mask", "pov"):
                rows[key].append(obs[key].copy())
            rows["labels"].append(action)
            obs, _, done, _ = env.step(action)
        trace = env.trace
        metadata = dict(seed=seed, scenario=scenario, setup=setup, swings=swings, task=task,
                        teacher_sha256=hashlib.sha256((ROOT / "mc_rl/expert.py").read_bytes()).hexdigest(),
                        end_tick=trace[-1]["ticks"], first_log=next((r["ticks"] for r in trace if r["log"]), None))
        np.savez_compressed(folder / (name + ".npz"), **{k: np.stack(v) for k, v in rows.items()},
                            trace=json.dumps(trace), metadata=json.dumps(metadata), final_pov=env.frames[-1])
        print(name, metadata["first_log"], metadata["end_tick"], "setup", setup, flush=True)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("scenario", choices=("natural", "slope", "down", "water", "dusk", "shelter"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    record(args.seed, args.scenario, args.folder, args.limit)
