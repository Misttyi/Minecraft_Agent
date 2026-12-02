"""Short, persistent terrain decisions for the two animal courses."""

import math

import numpy as np

from mc_rl.expert import target_angles, wrap
from mc_rl.features import MEAT_ITEMS
from mc_rl.privileged import HOSTILES
from scripts.agent2_tracking import TrackingExpert


class FieldExpert(TrackingExpert):
    def reset(self, task):
        super().reset(task)
        self.approach_sample = None
        self.pass_until = 0
        self.pass_yaw = None
        self.block_attempts = {}
        self.health = None
        self.retreat = None
        self.field_cells = {}
        self.field_goal = None
        self.field_sample = None

    def act(self, state, priv, mem, tracker):
        tick = state["ticks"]
        health = state["life"]
        hurt = self.health is not None and health < self.health
        self.health = health
        threats = [
            e
            for e in (priv or {}).get("entities", [])
            if e["name"] in HOSTILES and abs(e["dy"]) < 3 and math.hypot(e["dx"], e["dz"]) <= 6
        ]
        if hurt and threats:
            threat = min(threats, key=lambda e: math.hypot(e["dx"], e["dz"]))
            self.retreat = tick + 112, math.degrees(math.atan2(threat["dx"], -threat["dz"]))
        if self.retreat and tick < self.retreat[0] and state["air"] >= 290:
            if state["food"] < 20 and state["hand"] in MEAT_ITEMS and health >= 10:
                return self.eat(state)
            heading = self.retreat[1]
            dx, dz = -math.sin(math.radians(heading)), math.cos(math.radians(heading))
            return (
                self.travel_to(
                    state, priv, (state["x"] + 16 * dx, state["y"], state["z"] + 16 * dz), "escape"
                )
                or self._turn_towards(state, heading)
                or "sprint_jump"
            )
        return super().act(state, priv, mem, tracker)

    @staticmethod
    def strip(state, grid, bearing, limit=6):
        """Number of supported dry blocks ahead and whether the first step rises."""
        x, z = state["x"], state["z"]
        sx, sz = -math.sin(math.radians(bearing)), math.cos(math.radians(bearing))
        h = next((v for v in (3, 2, 1, 4) if grid[v - 1, 10, 10] not in (1, 7, 8)), 3)
        length, step_up = 0, False
        for distance in range(1, limit + 1):
            ax, az = x + sx * distance, z + sz * distance
            i, j = 10 + math.floor(ax) - math.floor(x), 10 + math.floor(az) - math.floor(z)
            levels = (h, h + 1, h - 1)
            nh = next(
                (
                    v
                    for v in levels
                    if 1 <= v <= 7
                    and grid[v - 1, j, i] not in (1, 7, 8)
                    and grid[v, j, i] == grid[v + 1, j, i] == 1
                ),
                None,
            )
            if nh is None or (nh > h and grid[h + 2, 10, 10] != 1 and distance == 1):
                break
            if distance <= 2 and nh > h:
                step_up = True
            length, h = distance, nh
        return length, step_up

    def terrain_search(self, state, priv, timber):
        if timber or (priv or {}).get("grid") is None:
            return super().terrain_search(state, priv, timber)
        tick, x, z = state["ticks"], state["x"], state["z"]
        grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
        cell = math.floor(x / 16), math.floor(z / 16)
        self.field_cells[cell] = tick
        if self.field_sample is None:
            self.field_sample = x, z, tick
        px, pz, then = self.field_sample
        failed = False
        if tick - then >= 176:
            failed = math.hypot(x - px, z - pz) < 5
            self.field_sample = x, z, tick
        if not self.field_goal or math.dist(self.field_goal, (x, z)) < 7 or failed:
            best = None
            for heading in range(0, 360, 30):
                dx, dz = -math.sin(math.radians(heading)), math.cos(math.radians(heading))
                line, _ = self.strip(state, grid, heading, 8)
                # Count distant and intermediate cells; a short detour should not
                # reset the direction of a long search through an unfamiliar biome.
                fresh = sum(
                    min(
                        1,
                        (
                            tick
                            - self.field_cells.get(
                                (math.floor((x + d * dx) / 16), math.floor((z + d * dz) / 16)), -5000
                            )
                        )
                        / 2400,
                    )
                    for d in (16, 32, 48, 64)
                )
                score = 3 * fresh + 0.28 * line + 0.6 * math.cos(math.radians(heading - state["yaw"]))
                if failed and self.field_goal:
                    old = math.degrees(math.atan2(x - self.field_goal[0], self.field_goal[1] - z))
                    score -= 3 * max(0, math.cos(math.radians(heading - old)))
                if best is None or score > best[0]:
                    best = score, (x + 64 * dx, z + 64 * dz)
            self.field_goal = best[1]
            self.route_waypoint = None
        gx, gz = self.field_goal
        heading = math.degrees(math.atan2(x - gx, gz - z))
        if grid[3, 10, 10] == 7 or state["air"] < 300:
            return self._turn_towards(state, heading) or "forward_jump"
        length, _ = self.strip(state, grid, heading)
        if length >= 5:
            return self._turn_towards(state, heading) or "sprint_jump"
        return self.travel_to(state, priv, (gx, state["y"], gz), "field") or super().terrain_search(
            state, priv, False
        )

    def hunt(self, state, priv):
        if state["hand"] != "wooden_sword" or (priv or {}).get("grid") is None:
            return super().hunt(state, priv)
        drops = [e for e in priv["entities"] if e["name"] in ("beef", "porkchop")]
        animals = [e for e in priv["entities"] if e["name"] in ("Cow", "Pig")]
        if not (animals or drops):
            self.approach_sample = None
            return super().hunt(state, priv)
        ray = priv.get("ray")
        if (
            not drops
            and ray
            and ray["hit"] == "entity"
            and ray["type"] in ("Cow", "Pig")
            and ray["distance"] <= 3.1
        ):
            self.pass_until = 0
            return "attack"
        x, z, tick = state["x"], state["z"], state["ticks"]

        def distance(e):
            cost = math.hypot(e["dx"], e["dz"]) + abs(e["dy"])
            if self.track_position and not drops:
                cost += min(6, math.dist(self.track_position, (x + e["dx"], z + e["dz"])))
            return cost

        target = min(drops or animals, key=distance)
        dx, dy, dz = (target["d" + k] for k in ("x", "y", "z"))
        self.track_position = x + dx, z + dz
        heading, pitch, dist = target_angles(dx, dy + 0.65, dz)
        grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
        if not drops and dist < 2.8 and abs(dy) < 1.7:
            aim = self._turn_towards(state, heading) or self._pitch_towards(state, pitch, tolerance=8)
            if aim:
                return aim
            if not ray or ray["hit"] != "block":
                return "attack" if dist < 2.2 else "forward"
        if self.pass_until > tick:
            turn = self._turn_towards(state, self.pass_yaw)
            if turn:
                return turn
            length, up = self.strip(state, grid, self.pass_yaw)
            if length:
                return "forward_jump" if up or length < 3 else "forward"
            self.pass_until = 0
        if abs(state["pitch"]) > 18 and dist > 3:
            return "look_level"
        if not self.approach_sample:
            self.approach_sample = x, z, dist, tick
        px, pz, old_dist, then = self.approach_sample
        stalled = tick - then >= 96 and (math.hypot(x - px, z - pz) < 1.5 or old_dist - dist < 0.55)
        aligned = abs(wrap(state["yaw"] - heading)) < 24
        if (
            aligned
            and ray
            and ray["hit"] == "block"
            and ray["type"] in ("leaves", "log", "dirt", "sand")
            and ray["distance"] < 1.85
            and abs(state["pitch"]) < 35
        ):
            key = (
                math.floor(x),
                math.floor(state["y"]),
                math.floor(z),
                round(state["yaw"] / 30) % 12,
                ray["type"],
            )
            n, then_cut = self.block_attempts.get(key, (0, -10000))
            if n < 2 or tick - then_cut > 360:
                self.block_attempts[key] = (1 if tick - then_cut > 360 else n + 1), tick
                return "chop"
        if stalled:
            candidates = [
                (self.strip(state, grid, heading + o)[0] - 0.012 * abs(o), heading + o)
                for o in (-60, 60, -90, 90, -120, 120)
            ]
            score, side = max(candidates)
            self.approach_sample = x, z, dist, tick
            if score > 0:
                self.pass_yaw, self.pass_until = side, tick + 72
                self.chase = None
                return self._turn_towards(state, side) or "forward_jump"
        elif tick - then >= 96:
            self.approach_sample = x, z, dist, tick
        length, up = self.strip(state, grid, heading)
        if length >= min(3, max(1, int(dist))) and abs(dy) < max(1.6, dist * 0.6):
            return self._turn_towards(state, heading) or (
                "sprint_jump" if dist > 6 else "forward_jump" if up else "forward"
            )
        goal = (x + dx, state["y"] + dy, z + dz)
        return (
            self.attack_position(state, priv, goal, bool(drops))
            or self._turn_towards(state, heading)
            or "forward_jump"
        )
