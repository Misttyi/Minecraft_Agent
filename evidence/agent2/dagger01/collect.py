"""Bounded natural survive_day lessons with audit-only block and item observations."""

import argparse
import hashlib
import math
from pathlib import Path

import numpy as np

from evidence.agent2.collect import ROOT
from evidence.agent2.table_lessons.collect import recover, run
from mc_rl.expert import target_angles, wrap
from survive_day.constants import EVAL_SEEDS


class Lesson:
    def __init__(self, scenario, bank):
        self.scenario = scenario
        self.bank = bank
        self.done_setup = False
        self.swings = 0
        self.started = None
        self.exploring = 0
        self.setup_steps = 0
        self.item_sightings = {}
        self.water_only = scenario == "shore_entry"
        self.start_bank = None
        self.wet = False
        self.landed = None

    def finished(self, env):
        if not self.water_only or self.scenario == "shore_entry" and not self.done_setup:
            return False
        t = env.trace
        r = t[-1]
        self.wet |= r["air"] < 295 and r["foot"] == 7
        if (
            self.wet
            and self.landed is None
            and r["ground"] in (2, 4, 5, 6, 9)
            and r["foot"] == 1
            and r["air"] >= 300
        ):
            self.landed = len(t) - 1
        return (
            self.landed is not None
            and r["log"] > t[-2]["log"]
            and any(
                t[i]["macro"] == "chop" and t[i - 1]["sight"].get("type") in ("log", "log2")
                for i in range(self.landed + 1, len(t))
            )
        )

    def details(self):
        return dict(
            scenario=self.scenario,
            bank=self.bank,
            water_only=self.water_only,
            setup_swings=self.swings,
            start_bank=self.start_bank,
            teacher_sha256=hashlib.sha256((ROOT / "mc_rl/expert.py").read_bytes()).hexdigest(),
        )

    def observe_items(self, raw):
        for e in raw.get("priv_entities", []):
            if str(e.get("name", "")).lower() in ("item", "log", "log2", "minecraft:log", "minecraft:log2"):
                key = e.get("id") or (e.get("x"), e.get("z"))
                self.item_sightings[key] = {
                    k: e[k] for k in ("name", "id", "x", "y", "z", "item", "quantity", "variant") if k in e
                }

    def observe(self, env, raw):
        st = env.state
        grid = np.asarray(env.priv["grid"]).reshape(9, 21, 21)
        x, y, z = (math.floor(st[k]) for k in ("x", "y", "z"))
        logs = [
            [x + int(ix) - 10, y + int(iy) - 3, z + int(iz) - 10] for iy, iz, ix in np.argwhere(grid == 2)
        ]
        items = [
            {k: e[k] for k in ("name", "id", "x", "y", "z", "item", "quantity", "variant") if k in e}
            for e in raw.get("priv_entities", [])
            if str(e.get("name", "")).lower() in ("item", "log", "log2", "minecraft:log", "minecraft:log2")
        ]
        wet = np.argwhere(grid[1:5] == 7)
        water = min((math.hypot(ix - 10, iz - 10) for iy, iz, ix in wet), default=None)
        r = env.trace[-1]
        r.update(
            air=st["air"],
            cobblestone=st["cobblestone"],
            foot=int(grid[3, 10, 10]),
            ground=int(grid[2, 10, 10]),
            water_distance=water,
            logs=logs,
            items=items,
            sight=raw.get("LineOfSight") or {},
            items_during=list(self.item_sightings.values()),
        )
        self.item_sightings.clear()

    def pick_up(self, env):
        # Briefly follow an actual item near the recently hit trunk before chopping the next block.
        # Only inventory can confirm the type of a generic Item.
        t = env.trace
        if len(t) < 2 or env.state["log"] > 3 or env.state["planks"] >= 11 or not t[-1]["items"]:
            return None
        for i in range(len(t) - 1, max(0, len(t) - 7), -1):
            before, after = t[i - 1 : i + 1]
            hit = before["sight"]
            if after["macro"] != "chop" or hit.get("type") not in ("log", "log2"):
                continue
            near = [
                e
                for e in t[-1]["items"]
                if math.dist([e[k] for k in ("x", "y", "z")], [hit[k] for k in ("x", "y", "z")]) < 3.0
            ]
            if not near:
                return None
            st = env.state
            best = min(near, key=lambda e: math.hypot(e["x"] - st["x"], e["z"] - st["z"]))
            dx, dy, dz = (best[k] - st[k] for k in ("x", "y", "z"))
            if st["air"] < 300 or t[-1]["foot"] == 7:
                return None
            return (
                env.expert.approach_on_land(st, env.priv, dx, dy, dz)
                or env.expert._turn_towards(st, target_angles(dx, dy, dz)[0])
                or "forward"
            )
        return None

    def first_placement(self, env):
        if self.scenario != "direct" or not env.state["crafting_table"]:
            return None
        grid = np.asarray(env.priv["grid"]).reshape(9, 21, 21)
        # On the paired control, choose a reachable face clear of the body before the first click.
        return recover(env.state, grid, env.expert, (float("inf"), 0, 0, 0))

    def setup_move(self, env):
        if self.scenario == "direct":
            return None
        st = env.state
        tick = st["ticks"]
        if self.done_setup or tick > (2400 if self.scenario == "water" else 1300) or self.setup_steps >= 65:
            return None
        grid = np.asarray(env.priv["grid"]).reshape(9, 21, 21)
        if self.scenario in ("water", "shore_entry"):
            if self.scenario == "shore_entry" and self.start_bank is None:
                r = env.trace[-1]
                if r["foot"] != 1 or r["ground"] not in (2, 4, 5, 6, 9) or r["air"] != 300:
                    return None
                self.start_bank = len(env.trace) - 1
            if st["air"] < 295 and grid[3, 10, 10] == 7:
                self.wet = True
                self.done_setup = True
                return None
            wet = np.argwhere(grid[2:5] == 7)
            if not len(wet):
                # Search outside the spawn grid before building a table on a dry site.
                self.exploring += 1
                if self.exploring <= 70:
                    return env.expert.explore_land(st, env.priv)
                return None
            if grid[3, 10, 10] == 7 and (grid[2, 10, 10] == 7 or not np.any(grid[2] == 7)):
                move = "noop"
            else:
                deep = np.argwhere((grid[2] == 7) & (grid[3] == 7))
                pool = deep if len(deep) else wet[:, 1:]
                dz, dx = min(pool - 10, key=lambda d: d[0] ** 2 + d[1] ** 2)
                move = env.expert._turn_towards(st, math.degrees(math.atan2(-dx, dz))) or "forward"
        else:
            if st["log"] or self.swings >= 2:
                self.done_setup = True
                return None
            logs = env.priv.get("logs", [])
            if not logs:
                return None
            p = min(logs, key=lambda q: math.dist(q, (0, 1, 0)))
            yaw, pitch, h = target_angles(*p)
            if self.started is None and (h > 8 or self.scenario == "obstacle" and h > 5):
                return None
            self.started = tick if self.started is None else self.started
            ray = env.priv.get("ray") or {}
            if self.swings:
                move = "attack"
            elif self.scenario == "range":
                turn = env.expert._turn_towards(st, yaw)
                move = turn or ("back" if h < 4.8 and tick - self.started < 96 else "attack")
            elif self.scenario == "offset":
                move = "turn_right_big" if abs(wrap(st["yaw"] - yaw)) < 45 else "attack"
            else:
                move = (
                    "attack"
                    if ray.get("type") in ("dirt", "stone", "leaves", "sand")
                    else ("look_down" if st["pitch"] < 60 else "attack")
                )
            self.swings += int(move == "attack")
        self.setup_steps += 1
        return move


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("seed", type=int)
    parser.add_argument("scenario", choices=("water", "shore_entry", "offset", "range", "obstacle", "direct"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("--bank", action="store_true")
    parser.add_argument("--limit", type=int, default=240)
    args = parser.parse_args()
    if args.seed in (*EVAL_SEEDS, 3860, 3861, 3862, 3863, 3876, 3884, 3885, 3886):
        raise ValueError("Reserved evaluation world")
    run(args.seed, args.folder, args.scenario, args.limit, Lesson(args.scenario, args.bank))
