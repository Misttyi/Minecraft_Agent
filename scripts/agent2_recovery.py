"""Cut a safe step or commit to an open passage after verified stalled movement."""

import math
from collections import deque

import numpy as np

from mc_rl.expert import target_angles, wrap
from mc_rl.features import MEAT_ITEMS
from scripts.agent2_inland import InlandExpert


class RecoveryExpert(InlandExpert):
    def reset(self, task):
        super().reset(task)
        self.positions = deque()
        self.escape_plan = None
        self.tried_exits = {}
        self.inventory_mark = None
        self.recovery_counts = [0, 0, 0]

    def choose_exit(self, state, grid):
        x, y, z = (math.floor(state[k]) for k in ("x", "y", "z"))
        tick = state["ticks"]
        candidates = []
        for dx, dz in ((0, 1), (1, 0), (0, -1), (-1, 0)):
            col = grid[:, 10 + dz, 10 + dx]
            if col[3] in (7, 8) or col[4] in (7, 8):
                continue
            h = next((v + 1 for v in (3, 2, 1) if col[v] not in (1, 7, 8)), None)
            if h is None:
                continue
            blocks = []
            if h > 3 and grid[5, 10, 10] != 1:
                blocks.append((x, y + 2, z))
            for height in (h, h + 1):
                if col[height] != 1:
                    blocks.append((x + dx, y + height - 3, z + dz))
            cost = 0
            for tx, ty, tz in blocks:
                val = grid[3 + ty - y, 10 + tz - z, 10 + tx - x]
                if val in (7, 8):
                    cost += 80
                elif val in (5, 6, 0):
                    cost += 4.0
                else:
                    cost += 1.0
            heading = math.degrees(math.atan2(-dx, dz))
            line, _ = self.strip(state, grid, heading, 7)
            # Prefer an already open exit. When enclosed, shelter the current
            # floor and cut headroom over the adjacent step before trying to jump.
            score = (2.0 * min(line, 5) if line >= 4 else 0.45 * line) - cost + 0.35 * (h - 3)
            score -= min(0.9, abs(wrap(heading - state["yaw"])) / 160)
            if self.tried_exits.get((x // 3, y // 2, z // 3, dx, dz), 0) > tick:
                score -= 30
            candidates.append((score, dx, dz, heading, blocks))
        if not candidates:
            return None
        _, dx, dz, heading, blocks = max(candidates, key=lambda p: p[0])
        self.tried_exits[x // 3, y // 2, z // 3, dx, dz] = tick + 660
        return dict(x=state["x"], z=state["z"], heading=heading, blocks=blocks, end=tick + 336, walk=0)

    def follow_exit(self, state, priv, grid):
        plan = self.escape_plan
        x, y, z = (state[k] for k in ("x", "y", "z"))
        if math.hypot(x - plan["x"], z - plan["z"]) >= 3.4:
            self.recovery_counts[1] += 1
            self.escape_plan = None
            self.positions.clear()
            self.reset_navigation()
            self.destination = None
            return None
        if state["ticks"] >= plan["end"] or plan["walk"] >= 10:
            self.escape_plan = None
            # Keep history so that a different side can be tried immediately.
            return None
        for tx, ty, tz in plan["blocks"]:
            i, h, j = 10 + tx - math.floor(x), 3 + ty - math.floor(y), 10 + tz - math.floor(z)
            if not (0 <= i < 21 and 0 <= j < 21 and 0 <= h < 9) or grid[h, j, i] == 1:
                continue
            if grid[h, j, i] in (7, 8):
                self.escape_plan = None
                return None
            dx, dy, dz = tx + 0.5 - x, ty + 0.5 - y, tz + 0.5 - z
            heading, pitch, dist = target_angles(dx, dy, dz)
            turn = self._turn_towards(state, heading) if dist > 0.42 else None
            if turn:
                return turn
            aim = self._pitch_towards(state, pitch, tolerance=9)
            if aim:
                return aim
            self.recovery_counts[2] += 1
            return "chop"
        turn = self._turn_towards(state, plan["heading"])
        if turn:
            return turn
        if abs(state["pitch"]) > 25:
            return "look_level"
        plan["walk"] += 1
        return "forward_jump"

    def act(self, state, priv, mem, tracker):
        if self.task.name not in ("hunt", "eat") or (priv or {}).get("grid") is None:
            return super().act(state, priv, mem, tracker)
        grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
        tick = state["ticks"]
        mark = (state["log"], state["wooden_sword"], state["meat"], state["hand"])
        ray = priv.get("ray")
        eating = state["meat"] > 0 and (state["hand"] not in MEAT_ITEMS or state["food"] < 20)
        striking = (
            ray
            and ray["hit"] == "entity"
            and ray["type"] in ("Pig", "Cow")
            and ray["distance"] < 3.1
            and state["hand"] == "wooden_sword"
        )
        hurt = self.health is not None and state["life"] < self.health
        if (
            hurt
            or mark != self.inventory_mark
            or eating
            or striking
            or state["air"] < 290
            or grid[3, 10, 10] in (7, 8)
        ):
            self.inventory_mark = mark
            self.escape_plan = None
            self.positions.clear()
            return super().act(state, priv, mem, tracker)
        self.positions.append((tick, state["x"], state["z"], getattr(mem, "last_macro", None)))
        while self.positions and tick - self.positions[0][0] > 180:
            self.positions.popleft()
        if not self.escape_plan and self.positions and tick - self.positions[0][0] >= 128:
            _, px, pz, _ = self.positions[0]
            spread = max(math.hypot(sx - px, sz - pz) for _, sx, sz, _ in self.positions)
            walking = sum(
                action in ("forward", "forward_jump", "sprint_jump", "back")
                for _, _, _, action in self.positions
            )
            if (
                spread < 2.9
                and (walking >= 3 or sum("turn" in str(a) for _, _, _, a in self.positions) >= 9)
                and grid[2, 10, 10] not in (1, 7, 8)
                and abs(state["y"] - round(state["y"])) < 0.16
            ):
                self.escape_plan = self.choose_exit(state, grid)
                if self.escape_plan:
                    self.recovery_counts[0] += 1
        if self.escape_plan:
            action = self.follow_exit(state, priv, grid)
            if action:
                return action
        return super().act(state, priv, mem, tracker)
