"""Teacher-only wood acquisition. Visibility is a conservative approximation, audited against the RGB."""

import math
import numpy as np
from mc_rl.expert import REACH, aimed_block, block_at, sight_cells, target_angles, wrap


def candidates(state, priv):
    grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
    result = []
    for dx, dy, dz in priv.get("logs", ()):
        yaw, pitch, h = target_angles(dx, dy, dz)
        side, vertical = wrap(yaw - state["yaw"]), pitch - state["pitch"]
        distance = math.hypot(h, 1.62 - dy)
        if h < 0.25 or distance > 9.5 or abs(side) > 28 or abs(vertical) > 28 or abs(pitch) > 72:
            continue
        cell = tuple(math.floor(state[k] + d) for k, d in zip(("x", "y", "z"), (dx, dy, dz)))
        # Opaque leaves, unknown blocks and out-of-grid cells stop the sight line.
        first = next(
            (c for c, _ in sight_cells(state, yaw, pitch, distance + 0.03) if block_at(grid, state, c) != 1),
            None,
        )
        if first == cell and block_at(grid, state, cell) == 2:
            result.append((abs(side) + 0.65 * abs(vertical) + 2 * distance, cell, side, vertical, distance))
    return sorted(result)


class WoodLesson:
    def __init__(self):
        self.last = None
        self.last_tick = None
        self.last_action = None
        self.last_pos = None
        self.hit = None
        self.hit_stock = 0
        self.hits = 0
        self.search = 0
        self.pickup = 0
        self.reposition = 0
        self.cooldown = {}
        self.audit = {}

    def choose(self, state, priv):
        now = int(state["ticks"])
        if self.last_tick == now:
            return self.last_action
        if self.last_tick is not None and now - self.last_tick > 48:
            self.__init__()
        old = self.last_action
        self.last_tick = now
        x, z = state["x"], state["z"]
        moved = math.dist((x, z), self.last_pos) if self.last_pos is not None else None
        self.last_pos = (x, z)
        ray = priv.get("ray") or {}
        grid = np.asarray(priv["grid"]).reshape(9, 21, 21)

        def act(name, why, **info):
            self.last_action = name
            self.audit = dict(reason=why, action=name, ray=ray, **info)
            return name

        hit = aimed_block(state, priv) if ray.get("type") == "log" and ray.get("hit") == "block" else None
        if self.hit is not None and block_at(grid, state, self.hit) == 1 and state["log"] == self.hit_stock:
            self.pickup = 2
        if (
            old == "chop"
            and self.hit == hit
            and self.hits >= 3
            and hit is not None
            and state["log"] == self.hit_stock
        ):
            self.cooldown[hit] = now + 1200
            self.hit = None
            self.hits = 0
            self.reposition = 2
        if self.reposition:
            self.reposition -= 1
            return act("back" if self.reposition else "turn_right", "retry_position")
        if self.pickup:
            self.hit = None
            if (
                state["log"] == self.hit_stock
                and (old != "forward" or moved is None or moved > 0.12)
                and ray.get("type") not in ("water", "lava")
            ):
                self.pickup -= 1
                return act("forward", "collect_after_break")
            self.pickup = 0
        if hit is not None and self.cooldown.get(hit, -1) < now:
            self.hits = self.hits + 1 if hit == self.hit and state["log"] == self.hit_stock else 1
            self.hit, self.hit_stock = hit, state["log"]
            self.search = 0
            return act("chop", "center_reachable", cell=hit, distance=ray["distance"], consecutive=self.hits)
        self.hit = None
        choices = [c for c in candidates(state, priv) if self.cooldown.get(c[1], -1) < now]
        if choices:
            _, cell, side, vertical, dist = choices[0]
            self.search = 0
            detail = dict(
                cell=cell, side=round(side, 2), vertical=round(vertical, 2), distance=round(dist, 2)
            )
            if abs(side) > 7.5:
                return act("turn_right" if side > 0 else "turn_left", "center_horizontal", **detail)
            if abs(vertical) > 7.5:
                return act("look_down" if vertical > 0 else "look_up", "center_vertical", **detail)
            if old in ("forward", "forward_jump") and moved is not None and moved < 0.14:
                if old == "forward_jump":
                    self.reposition = 1
                    return act("back", "blocked_after_jump", **detail)
                return act("forward_jump", "blocked_step", **detail)
            if ray.get("type") in ("water", "lava") and ray.get("distance", 99) < 3:
                return act("turn_right_big", "water_in_front", **detail)
            return act("forward", "approach_visible", **detail)
        if hit is not None and self.cooldown.get(hit, -1) >= now:
            return act("turn_right_big", "leave_failed_trunk")
        if abs(state["pitch"]) > 15:
            return act("look_level", "level_for_search")
        # Fixed order independent of all hidden timber locations. After a sweep, walk before scanning again.
        step = self.search % 27
        self.search += 1
        if step < 24:
            return act("turn_right", "consistent_scan")
        if ray.get("type") in ("water", "lava") and ray.get("distance", 99) < 4:
            return act("turn_right_big", "water_in_front")
        if old == "forward" and moved is not None and moved < 0.14:
            return act("forward_jump", "blocked_step")
        return act("forward", "explore_after_scan")
