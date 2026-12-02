"""Pursue a visible animal from a reachable attack position."""

import heapq
import math

import numpy as np

from mc_rl.expert import target_angles
from scripts.agent2_endurance import EnduranceExpert


class TrackingExpert(EnduranceExpert):
    def reset(self, task):
        super().reset(task)
        self.chase = None
        self.chase_step = None
        self.blocked_steps = {}
        self.last_clear = -1000
        self.track_position = None
        self.previous_run = None
        self.run_avoid = {}

    def running_step(self, state, priv):
        """Maintain real displacement towards clear ground, without waiting in a dead end."""
        grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
        x, z, tick = state["x"], state["z"], state["ticks"]
        bx, bz = math.floor(x), math.floor(z)
        current = round(state["yaw"] / 15) % 24
        stalled = False
        slow = False
        if self.previous_run:
            px, pz, then, bearing, macro = self.previous_run
            speed = math.hypot(x - px, z - pz) / max(1, tick - then)
            if speed < 0.055:
                self.run_avoid[(math.floor(px / 3), math.floor(pz / 3), bearing)] = tick + 160
                stalled = True
            slow = macro == "forward" and speed < 0.24
            self.previous_run = None
        h = next((v for v in (3, 2, 1, 4) if grid[v - 1, 10, 10] not in (1, 7, 8)), None)
        if h is None:
            return None
        # Choose a piece of runnable terrain, not merely empty space at eye level.
        # Preference for the present heading keeps sprinting continuous on open land.
        best = None
        for offset in (0, 1, -1, 2, -2, 4, -4, 6, -6, 9, -9, 12):
            heading = (current + offset) % 24
            if self.run_avoid.get((math.floor(x / 3), math.floor(z / 3), heading), 0) > tick:
                continue
            yaw = math.radians(heading * 15)
            dx, dz = -math.sin(yaw), math.cos(yaw)
            level = h
            length = 0
            smooth = True
            for distance in range(1, 10):
                ax, az = x + dx * distance, z + dz * distance
                i, j = 10 + math.floor(ax) - bx, 10 + math.floor(az) - bz
                new = next(
                    (
                        v
                        for v in (level, level + 1, level - 1)
                        if 1 <= v <= 7
                        and grid[v - 1, j, i] not in (1, 7, 8)
                        and grid[v, j, i] == grid[v + 1, j, i] == 1
                    ),
                    None,
                )
                if new is None:
                    break
                # Diagonal corner clipping can stop a run even when its centre is clear.
                if any(
                    grid[new, 10 + math.floor(az + oz) - bz, 10 + math.floor(ax + ox) - bx]
                    not in (1, 7)
                    for ox, oz in ((-0.26, -0.26), (0.26, 0.26), (-0.26, 0.26), (0.26, -0.26))
                ):
                    break
                if new != level and distance <= 5:
                    smooth = False
                level, length = new, distance
            if length < 4:
                continue
            score = length - 0.28 * abs(offset) + 1.2 * smooth
            if not best or score > best[0]:
                best = score, heading, smooth
            if offset == 0 and length >= 7 and not stalled:
                break
        if best is None:
            return None
        _, heading, smooth = best
        turn = self._turn_towards(state, heading * 15)
        if turn:
            self.last_sprint = -1000
            return turn
        macro = "forward"
        if not smooth or slow or tick - self.last_sprint >= 80:
            macro = "sprint_jump"
            self.last_sprint = tick
        self.previous_run = x, z, tick, heading, macro
        return macro

    def act(self, state, priv, mem, tracker):
        if (
            self.task.name == "eat"
            and state["meat"]
            and state["food"] >= 20
            and state["hand"] in ("beef", "porkchop", "cooked_beef", "cooked_porkchop")
            and state["air"] >= 290
            and (priv or {}).get("grid") is not None
        ):
            move = self.running_step(state, priv)
            if move:
                return move
        return super().act(state, priv, mem, tracker)

    def attack_position(self, state, priv, goal, collect):
        x, y, z = (state[k] for k in ("x", "y", "z"))
        tick = state["ticks"]
        if self.chase_step:
            origin, cell = self.chase_step
            if math.hypot(x - origin[0], z - origin[1]) < 0.18:
                self.blocked_steps[cell] = tick + 160
                self.chase = None
            self.chase_step = None
        if self.chase:
            old_goal, until, waypoint = self.chase
            if (
                until <= tick
                or math.dist(goal, old_goal) > 2
                or math.hypot(waypoint[0] - x, waypoint[2] - z) < 1.05
            ):
                self.chase = None
        if self.chase is None:
            waypoint = self.plan_stance(state, priv, goal, collect)
            if waypoint is None:
                return None
            self.chase = goal, tick + 88, waypoint
        waypoint = self.chase[2]
        dx, dz = waypoint[0] - x, waypoint[2] - z
        yaw = math.degrees(math.atan2(-dx, dz))
        turn = self._turn_towards(state, yaw)
        if turn:
            return turn
        length = max(math.hypot(dx, dz), 1)
        self.chase_step = (x, z), (math.floor(x + dx / length), math.floor(z + dz / length))
        if length > 4 and abs(waypoint[1] - y) < 1.3:
            return "sprint_jump"
        return "forward_jump" if waypoint[1] > y + 0.35 or state["stuck"] >= 2 else "forward"

    def plan_stance(self, state, priv, goal, collect):
        grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
        x, y, z = (state[k] for k in ("x", "y", "z"))
        ox, oy, oz = math.floor(x) - 10, math.floor(y) - 3, math.floor(z) - 10
        stand = np.zeros_like(grid, dtype=bool)
        stand[1:-1] = ~np.isin(grid[:-2], (1, 7, 8)) & (grid[1:-1] == 1) & (grid[2:] == 1)
        h = next((v for v in (3, 2, 1, 4) if stand[v, 10, 10]), 3)
        start = (10, h, 10)
        parents = {start: None}
        costs = {start: 0.0}
        queue = [(0.0, 0.0, start)]
        nearest = start
        best = float("inf")
        while queue:
            _, cost, node = heapq.heappop(queue)
            if cost != costs[node]:
                continue
            i, h, j = node
            ax, ay, az = ox + i + 0.5, oy + h, oz + j + 0.5
            dx, dy, dz = goal[0] - ax, goal[1] - ay, goal[2] - az
            distance = math.sqrt(dx * dx + dz * dz + 2 * dy * dy)
            score = distance + 0.09 * cost
            if score < best:
                nearest, best = node, score
            in_range = math.hypot(dx, dz) < (0.95 if collect else 2.3) and abs(dy) < 1.6
            if in_range:
                # Look from eye height towards the torso. A nearer tile behind
                # a trunk is less useful than a slightly longer unobstructed path.
                clear = True
                for fraction in (0.25, 0.5, 0.75):
                    a = math.floor(i + 0.5 + dx * fraction)
                    b = math.floor(h + 1.62 + (dy - 0.97) * fraction)
                    c = math.floor(j + 0.5 + dz * fraction)
                    if 0 <= a < 21 and 0 <= b < 9 and 0 <= c < 21 and grid[b, c, a] not in (1, 7):
                        clear = False
                        break
                if clear:
                    nearest = node
                    break
            for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                a, c = i + di, j + dj
                if not (0 <= a < 21 and 0 <= c < 21):
                    continue
                nh = next((v for v in (h, h + 1, h - 1, h - 2) if 1 <= v <= 7 and stand[v, c, a]), None)
                if nh is None or (nh > h and grid[h + 2, j, i] != 1):
                    continue
                hh = max(nh, h)
                if di and dj and not (grid[hh : hh + 2, j, a] == 1).all():
                    continue
                if di and dj and not (grid[hh : hh + 2, c, i] == 1).all():
                    continue
                nxt = (a, nh, c)
                penalty = 5 if self.blocked_steps.get((ox + a, oz + c), 0) > state["ticks"] else 0
                new_cost = cost + math.hypot(di, dj) + 0.45 * abs(nh - h) + penalty
                if new_cost >= costs.get(nxt, float("inf")):
                    continue
                parents[nxt], costs[nxt] = node, new_cost
                heuristic = math.hypot(ox + a + 0.5 - goal[0], oz + c + 0.5 - goal[2])
                heapq.heappush(queue, (new_cost + heuristic, new_cost, nxt))
        path = []
        while nearest != start:
            path.append(nearest)
            nearest = parents[nearest]
        if not path:
            return None
        path.reverse()
        i, h, j = path[0]
        for a, nh, c in path[1:6]:
            if (i - 10) * (c - 10) != (j - 10) * (a - 10) or abs(nh - h) > 1:
                break
            i, h, j = a, nh, c
        return ox + i + 0.5, oy + h, oz + j + 0.5

    def hunt(self, state, priv):
        if (priv or {}).get("grid") is None or state["hand"] != "wooden_sword":
            return super().hunt(state, priv)
        entities = priv.get("entities", [])
        drops = [e for e in entities if e["name"] in ("beef", "porkchop")]
        animals = [e for e in entities if e["name"] in ("Cow", "Pig")]
        if not (drops or animals):
            self.chase = None
            return super().hunt(state, priv)
        ray = priv.get("ray")
        if (
            not drops
            and ray
            and ray["hit"] == "entity"
            and ray["type"] in ("Cow", "Pig")
            and ray["distance"] <= 3.1
        ):
            return "attack"

        def cost(e):
            result = math.hypot(e["dx"], e["dz"]) + abs(e["dy"])
            if self.track_position and not drops:
                wx, wz = self.track_position
                result += min(5, math.hypot(state["x"] + e["dx"] - wx, state["z"] + e["dz"] - wz))
            return result

        target = min(drops or animals, key=cost)
        dx, dy, dz = (target["d" + k] for k in ("x", "y", "z"))
        goal = (state["x"] + dx, state["y"] + dy, state["z"] + dz)
        self.track_position = goal[0], goal[2]
        yaw, pitch, distance = target_angles(dx, dy + 0.65, dz)
        if not drops and distance < 2.7 and abs(dy) < 1.6:
            aim = self._turn_towards(state, yaw) or self._pitch_towards(state, pitch, tolerance=8)
            if aim:
                return aim
            if not ray or ray["hit"] != "block":
                return "attack" if distance < 2.1 else "forward"
            if ray["type"] == "leaves" and state["ticks"] - self.last_clear >= 96:
                self.last_clear = state["ticks"]
                return "chop"
        return (
            self.attack_position(state, priv, goal, bool(drops))
            or self._turn_towards(state, yaw)
            or "forward_jump"
        )
