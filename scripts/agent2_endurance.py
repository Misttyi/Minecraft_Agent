"""Teacher for the eat course: remember good running ground during the hunt."""

import math

import numpy as np

from mc_rl.expert import Expert
from mc_rl.features import MEAT_ITEMS
from mc_rl.privileged import GRID_CELLS


class EnduranceExpert(Expert):
    def reset(self, task):
        super().reset(task)
        self.clearing = None
        self.next_survey = 0
        self.running_line = None
        self.line_end = 0
        self.run_progress = None
        self.bad_ground = {}
        self.last_sprint = -1000

    def survey_line(self, state, priv):
        raw = (priv or {}).get("grid")
        if raw is None or len(raw) != GRID_CELLS:
            return None
        grid = np.asarray(raw).reshape(9, 21, 21)
        x, z = state["x"], state["z"]
        bx, bz = math.floor(x), math.floor(z)
        floor = next((h for h in (2, 1, 0) if grid[h, 10, 10] not in (1, 7, 8)), None)
        if floor is None:
            return None
        # Two blocks of headroom suffice for running. Treat wet floors and drops
        # as boundaries; evaluate both ends from the same surveyed height.
        clear = ~np.isin(grid[floor], (1, 7, 8)) & (grid[floor + 1 : floor + 3] == 1).all(axis=0)
        if not clear[10, 10]:
            return None
        best = None
        for deg in range(0, 180, 15):
            dx, dz = -math.sin(math.radians(deg)), math.cos(math.radians(deg))
            ends = []
            for sign in (-1, 1):
                length = 0
                for dist in np.arange(0.5, 9.6, 0.5):
                    gx, gz = x + sign * dx * dist, z + sign * dz * dist
                    # Check the player's body width as well as its centre.
                    if not all(
                        clear[10 + math.floor(gz + oz) - bz, 10 + math.floor(gx + ox) - bx]
                        for ox, oz in ((-0.29, -0.29), (0.29, 0.29), (-0.29, 0.29), (0.29, -0.29))
                    ):
                        break
                    length = dist
                ends.append(length)
            span = sum(ends)
            if span >= 9 and (best is None or span > best[0]):
                a = (x - dx * max(0, ends[0] - 0.8), z - dz * max(0, ends[0] - 0.8))
                b = (x + dx * max(0, ends[1] - 0.8), z + dz * max(0, ends[1] - 0.8))
                best = span, (a, b)
        return best

    def act(self, state, priv, mem, tracker):
        if self.task.name != "eat" or (priv or {}).get("grid") is None:
            return super().act(state, priv, mem, tracker)
        self.mem = mem
        x, z, tick = state["x"], state["z"], state["ticks"]
        cell = math.floor(x / 4), math.floor(z / 4)
        has_food = state["meat"] >= 1 and state["hand"] in MEAT_ITEMS
        if tick >= self.next_survey:
            self.next_survey = tick + (48 if has_food else 96)
            line = self.survey_line(state, priv)
            if line and tick - self.bad_ground.get(cell, -10000) > 600:
                width, ends = line
                if (
                    self.clearing is None
                    or width >= self.clearing[0] - 1
                    or math.dist((x, z), self.clearing[1]) > 60
                ):
                    self.clearing = width, (x, z), state["y"], ends
                if has_food and self.running_line is None:
                    self.running_line = ends
                    self.line_end = int(math.dist((x, z), ends[1]) > math.dist((x, z), ends[0]))
                    self.run_progress = float("inf"), tick
        if not has_food or state["food"] < 20 or state["air"] < 290:
            return super().act(state, priv, mem, tracker)
        if self.running_line:
            gx, gz = self.running_line[self.line_end]
            distance = math.hypot(gx - x, gz - z)
            best, last = self.run_progress
            if distance < 1.5:
                self.line_end = 1 - self.line_end
                gx, gz = self.running_line[self.line_end]
                self.run_progress = float("inf"), tick
            elif distance < best - 0.45:
                self.run_progress = distance, tick
            elif tick - last > 112:
                self.bad_ground[cell] = tick
                self.running_line = None
                self.clearing = None
            if self.running_line:
                angle = math.degrees(math.atan2(x - gx, gz - z))
                turn = self._turn_towards(state, angle)
                if turn:
                    self.last_sprint = -1000
                    return turn
                # Start sprinting with the existing macro. Keep forward pressed
                # on the flat part to preserve ground sprinting between jumps.
                if tick - self.last_sprint >= 48 or state["stuck"] >= 2:
                    self.last_sprint = tick
                    return "sprint_jump"
                return "forward"
        if self.clearing:
            _, (cx, cz), cy, ends = self.clearing
            if math.hypot(cx - x, cz - z) > 2.5:
                move = self.travel_to(state, priv, (cx, cy, cz), "running ground")
                if move:
                    return move
            else:
                self.running_line = ends
                self.run_progress = float("inf"), tick
        return self.terrain_search(state, priv, timber=False)
