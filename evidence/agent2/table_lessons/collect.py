"""Record survive_day with the actual observations on either side of each placement click."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from evidence.agent2.collect import observed_factory
from mc_rl.expert import Expert, block_at, sight_cells
from mc_rl.features import pov_array, snapshot
from mc_rl.macros import MACROS
from mc_rl.task_env import TaskEnv
from survive_day.constants import EVAL_SEEDS

MATERIALS = ("log", "planks", "stick", "crafting_table", "wooden_sword", "wooden_pickaxe", "dirt", "cobblestone")


def camera_step(state, grid, teacher):
    """Walk to an existing nearby trunk or bank for the recovery exercise."""
    body = tuple(math.floor(state[k]) for k in ("x", "y", "z"))
    previous = None
    for cell, _ in sight_cells(state, state["yaw"], 50):
        if block_at(grid, state, cell) not in (1, 7, 8):
            if previous and previous[0::2] == body[0::2] and body[1] <= previous[1] <= body[1] + 1:
                return None
            break
        previous = cell
    choices = []
    for y, z, x in np.argwhere(np.isin(grid[3:5], (2, 4, 5))):
        dx, dz = body[0] + x - 9.5 - state["x"], body[2] + z - 9.5 - state["z"]
        dist = math.hypot(dx, dz)
        if 0.2 < dist < 7:
            choices.append((dist + (0 if grid[y+3, z, x] == 2 else .8), dx, dz))
    if not choices:
        return None
    _, dx, dz = min(choices)
    return teacher._turn_towards(state, math.degrees(math.atan2(-dx, dz))) or "forward"


def recover(state, grid, teacher, last_pose):
    """Find an empty, reachable cell on a block face clear of the player's body."""
    choices = []
    for offset in range(-180, 180, 15):
        yaw = state["yaw"] + offset
        previous = None
        for cell, distance in sight_cells(state, yaw, 50):
            code = block_at(grid, state, cell)
            if code != 1:
                if previous is not None and code in (2, 3, 4, 5, 9):
                    x, y, z = previous
                    overlaps = (x < state["x"]+.3 and x+1 > state["x"]-.3 and
                                z < state["z"]+.3 and z+1 > state["z"]-.3 and
                                y < state["y"]+1.8 and y+1 > state["y"])
                    same_pose = (math.dist(last_pose[:3], (state["x"], state["y"], state["z"])) < .4
                                 and abs((yaw-last_pose[3]+180)%360-180) < 12)
                    if not overlaps and not same_pose and distance < 3.8:
                        choices.append((int(previous[1] <= cell[1]), abs(offset), yaw))
                break
            previous = cell
    if choices:
        return teacher._turn_towards(state, min(choices)[2]) or "place_table"
    return "back"


def audit_frame(state, info, ticks):
    pos = [state[k] for k in ("x", "y", "z")]
    x, y, z = map(math.floor, pos)
    blocks = np.asarray(info["priv_grid"]).reshape(9, 21, 21)
    tables = [[x+int(ix)-10, y+int(iy)-3, z+int(iz)-10]
              for iy, iz, ix in np.argwhere(blocks == "crafting_table")]
    sight = info.get("LineOfSight") or {}
    return dict(ticks=int(ticks), xyz=pos, pitch=state["pitch"], yaw=state["yaw"], sight=sight,
                tables=tables, inventory={k: int(state[k]) for k in MATERIALS})


def run(seed, folder, mode, limit, lesson=None, started=None):
    if seed in EVAL_SEEDS or seed in (3860, 3861, 3862):
        raise ValueError("Reserved world")
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"survive_day_{seed}_{mode}.npz"
    if path.exists():
        raise FileExistsError(path)
    raw_packets = []

    def observed(info):
        raw_packets[:] = [info]
        if lesson is not None:
            lesson.observe_items(info)

    if started is None:
        env = TaskEnv(observed_factory([], observed), record=True, expert=Expert(seed))
    else:
        env, obs, raw_packets = started
    base_step = None
    try:
        if started is None:
            obs = env.reset("survive_day", seed)
        if lesson is not None:
            lesson.observe(env, raw_packets[0])
        base_step = env.base.step
        stages, intermediate, setup, correction, rows = [], [], [], [], []
        current = {}

        def record_step(action):
            raw, reward, done, info = base_step(action)
            if current:
                phase = "after_look" if len(current["phases"]) == 1 else "after_place"
                r = audit_frame(snapshot(raw), raw_packets[0], info["survival_steps"])
                current["phases"].append(dict(phase=phase, **r))
                if phase == "after_look":
                    intermediate.append(pov_array(raw, env.pov_size).copy())
            return raw, reward, done, info
        env.base.step = record_step
        failed_pose = None
        for i in range(limit):
            st = env.state
            setup_move = lesson.setup_move(env) if lesson is not None else None
            if setup_move:
                move = setup_move
                setup.append(i)
            elif lesson is not None and (wood_move := lesson.pick_up(env)) is not None:
                move = wood_move
                correction.append(i)
            elif lesson is not None and not stages and (place_move := lesson.first_placement(env)) is not None:
                move = place_move
                correction.append(i)
            elif failed_pose is not None:
                grid = np.asarray(env.priv["grid"]).reshape(9, 21, 21)
                move = recover(st, grid, env.expert, failed_pose)
                correction.append(i)
            elif ((mode == "bank" or getattr(lesson, "bank", False)) and st["crafting_table"] and not stages and
                  sum(env.trace[row]["crafting_table"] > 0 for row in setup) < 20):
                grid = np.asarray(env.priv["grid"]).reshape(9, 21, 21)
                move = camera_step(st, grid, env.expert)
                if move:
                    setup.append(i)
                else:
                    move = env.expert.act(st, env.priv, env.mem, env.tracker)
            else:
                move = env.expert.act(st, env.priv, env.mem, env.tracker)
            idx = MACROS.index(move)
            assert obs["mask"][idx]
            if move == "place_table":
                before = audit_frame(st, raw_packets[0], st["ticks"])
                current = dict(row=i, phases=[dict(phase="before", **before)])
                stages.append(current)
            rows.append((obs["vec"].copy(), obs["mask"].copy(), idx))
            obs, _, done, _ = env.step(idx)
            if lesson is not None:
                lesson.observe(env, raw_packets[0])
            if current:
                if len(current["phases"]) == 3:
                    prev, _, post = current["phases"]
                    existing = set(map(tuple, prev["tables"]))
                    current["new_table"] = [p for p in post["tables"] if tuple(p) not in existing]
                    if post["inventory"]["crafting_table"] < prev["inventory"]["crafting_table"] and current["new_table"]:
                        break
                    if (mode == "bank" or getattr(lesson, "bank", False)) and post["inventory"]["crafting_table"] > 0:
                        failed_pose = (*post["xyz"], post["yaw"])
                current = {}
            if done or len(stages) >= 7 or (lesson is not None and lesson.finished(env)):
                break
        v, m, a = zip(*rows)
        meta = dict(seed=seed, task="survive_day", mode=mode, setup=setup, correction=correction,
                    attempts=stages, limit=limit)
        if lesson is not None:
            meta.update(lesson.details())
        # Standard replay has all decision boundaries. The look-frame belongs between these boundaries.
        np.savez_compressed(path, vec=np.stack(v), mask=np.stack(m), labels=np.asarray(a),
                            pov=np.stack(env.frames[:-1]), final_pov=env.frames[-1],
                            look_pov=np.asarray(intermediate), trace=json.dumps(env.trace), metadata=json.dumps(meta))
        print(path.name, len(a), [(s["row"], s.get("new_table")) for s in stages], flush=True)
    finally:
        if base_step is not None:
            env.base.step = base_step
        if started is None:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("mode", choices=("normal", "bank"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--limit", type=int, default=240)
    args = parser.parse_args()
    run(args.seed, args.folder, args.mode, args.limit)
