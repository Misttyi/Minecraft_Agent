"""Navigate between actual animal sightings and previously unsearched habitat."""

import math
import numpy as np
from mc_rl.expert import target_angles, wrap
from scripts.agent2_field import FieldExpert


class HabitatExpert(FieldExpert):
    def reset(self, task):
        super().reset(task)
        self.covered = {}
        self.sector_samples = []
        self.destination = None
        self.move_origin = None
        self.blocked = 0
        self.bypass = None
        self.goal_check = None
        self.bad_sites = {}
        self.escape_side = 1
        self.cut_count = {}
        self.anchor = None
        self.ice_attempt = None
        self.carcass = None
        self.prey_id = None
        self.close_step = None

    def swim_ashore(self, state, priv):
        if (priv or {}).get("grid") is None:
            return super().swim_ashore(state, priv)
        grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
        if state["air"] >= 290 or grid[4, 10, 10] != 7:
            return super().swim_ashore(state, priv)
        # A vertical water column open to air is the nearest way to surface.
        for h in (5, 6, 7, 8):
            if grid[h, 10, 10] == 1:
                return super().swim_ashore(state, priv) if state["air"] > 220 else "forward_jump"
            if grid[h, 10, 10] != 7:
                break
        else:
            return "forward_jump"
        open_water = (grid[4] == 7) & (grid[5] == 1)
        for h in (6, 7, 8):
            open_water |= (grid[4:h] == 7).all(axis=0) & (grid[h] == 1)
        zz, xx = np.nonzero(open_water)
        if len(xx):
            i = np.argmin((xx - 10) ** 2 + (zz - 10) ** 2)
            angle = math.degrees(math.atan2(10 - int(xx[i]), int(zz[i]) - 10))
            return self._turn_towards(state, angle) or "forward_jump"
        # Ice is encoded as "other". Only attempt to mine the roof when truly submerged.
        if state["pitch"] > -74:
            return "look_up"
        ray = priv.get("ray")
        cell = (math.floor(state["x"]), math.floor(state["z"]))
        if (
            ray
            and ray["hit"] == "block"
            and ray["distance"] < 3
            and (
                self.ice_attempt is None
                or self.ice_attempt[0] != cell
                or state["ticks"] - self.ice_attempt[1] > 160
            )
        ):
            self.ice_attempt = cell, state["ticks"]
            return "chop"
        return "forward_jump"

    def reset_navigation(self):
        self.move_origin = None
        self.blocked = 0
        self.bypass = None
        self.route_waypoint = None

    def walk_bearing(self, state, priv, heading, dist):
        """Try the direct walk first; use the measured displacement to recover from a collision."""
        x, z, tick = state["x"], state["z"], state["ticks"]
        grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
        if self.move_origin:
            ox, oz = self.move_origin
            moved = math.hypot(x - ox, z - oz)
            self.blocked = self.blocked + 1 if moved < 0.34 else 0
            self.move_origin = None
        if self.bypass:
            bx, bz, until = self.bypass
            if tick >= until or math.hypot(x - bx, z - bz) < 1.6 or self.blocked >= 2:
                self.bypass = None
            else:
                heading = math.degrees(math.atan2(x - bx, bz - z))
        wet = grid[3, 10, 10] == 7 or grid[4, 10, 10] == 7
        turn = self._turn_towards(state, heading)
        if turn:
            return turn
        ray = priv.get("ray")
        if not wet and self.blocked:
            if (
                ray
                and ray["hit"] == "block"
                and ray["type"] in ("leaves", "dirt", "sand", "log")
                and ray["distance"] < 2.3
                and abs(state["pitch"]) < 48
            ):
                cell = (
                    math.floor(x),
                    math.floor(z),
                    int(state["yaw"] // 30),
                    round(state["pitch"] / 15),
                )
                n, when = self.cut_count.get(cell, (0, -1000))
                if n < 2 or tick - when > 320:
                    self.cut_count[cell] = (n + 1 if tick - when <= 320 else 1), tick
                    return "chop"
            if self.blocked == 1 and abs(state["pitch"]) < 12 and ray is None:
                dx = -math.sin(math.radians(heading))
                dz = math.cos(math.radians(heading))
                i = 10 + math.floor(x + 1.2 * dx) - math.floor(x)
                j = 10 + math.floor(z + 1.2 * dz) - math.floor(z)
                if grid[3, j, i] in (2, 3, 4, 9):
                    self.blocked = 2
                    return "look_down"
        if abs(state["pitch"]) > 22 and not self.blocked:
            return "look_level"
        length, up = self.strip(state, grid, heading)
        if self.blocked >= 2 or (not wet and self._hazard_ahead(state, priv) and length < 2):
            choices = []
            for off in (30, -30, 60, -60, 90, -90, 120, -120, 165, -165):
                side = heading + off
                line, _ = self.strip(state, grid, side)
                score = line - 0.018 * abs(off) + (0.45 if self.escape_side * off > 0 else 0)
                choices.append((score, side, line))
            _, angle, line = max(choices)
            if line:
                span = min(line, 5)
                self.bypass = (
                    x - span * math.sin(math.radians(angle)),
                    z + span * math.cos(math.radians(angle)),
                    tick + 104,
                )
                self.blocked = 0
                self.escape_side *= -1
                return self._turn_towards(state, angle) or "forward_jump"
        self.move_origin = x, z
        if wet:
            return "forward_jump"
        if dist >= 5 and length >= 4:
            return "sprint_jump"
        return "forward_jump" if length < 3 or up or self.blocked else "forward"

    def terrain_search(self, state, priv, timber):
        if timber or (priv or {}).get("grid") is None:
            return super().terrain_search(state, priv, timber)
        x, y, z, tick = (state[k] for k in ("x", "y", "z", "ticks"))
        cell = math.floor(x / 16), math.floor(z / 16), round(y / 10)
        # One entity observation surveys a whole patch, even when no cow or pig is present.
        for dx in (-1, 0, 1):
            for dz in (-1, 0, 1):
                self.covered[cell[0] + dx, cell[1] + dz, cell[2]] = tick
        if self.anchor is None:
            self.anchor = x, z, tick
        ax, az, then = self.anchor
        if tick - then >= 192:
            if math.dist((ax, az), (x, z)) < 5:
                self.destination = None
                self.reset_navigation()
            self.anchor = x, z, tick
        if self.destination is not None:
            gx, gz, end = self.destination
            distance = math.hypot(x - gx, z - gz)
            if tick < end and distance > 6:
                return self.walk_bearing(
                    state, priv, math.degrees(math.atan2(x - gx, gz - z)), distance
                )
            self.destination = None
        if abs(state["pitch"]) > 8:
            return "look_level"
        grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
        image = (priv or {}).get("teacher_view")
        barren = priv.get("biome", -1) in (
            0,
            2,
            7,
            10,
            11,
            12,
            13,
            14,
            15,
            16,
            17,
            24,
            25,
            26,
            30,
            31,
            32,
            33,
            37,
            38,
            39,
        )
        for left, offset in ((3, -21), (22, 0), (41, 21)):
            heading = state["yaw"] + offset
            dx, dz = -math.sin(math.radians(heading)), math.cos(math.radians(heading))
            open_path, _ = self.strip(state, grid, heading, 8)
            green = wet = snow = sand = canopy = pig_colour = 0
            if image is not None:
                red, green_ch, blue = image[19:47, left : left + 19].astype(float).transpose(2, 0, 1)
                plants = (green_ch > red * 1.04) & (green_ch > blue * 1.22)
                green = plants[9:24].mean()
                pink = (
                    (red - green_ch > 24)
                    & (np.abs(green_ch - blue) < 14)
                    & (red > 93)
                    & (green_ch > 0.47 * red)
                    & (green_ch < 0.79 * red)
                )
                paired = (pink[:, 1:] & pink[:, :-1]).sum() + (pink[1:] & pink[:-1]).sum()
                pig_colour = min(1.1, float(paired) * 0.22)
                canopy = (plants[:12] & (green_ch[:12] < 95)).mean()
                wet = ((blue > green_ch * 1.25) & (blue > red * 1.32))[10:].mean()
                snow = ((red > 170) & (green_ch > 170) & (blue > 170))[9:24].mean()
                sand = ((red > 155) & (green_ch > 139) & (blue < green_ch * 0.82))[10:].mean()
            fresh = 0
            for r in (24, 40, 56, 72):
                key = (math.floor((x + dx * r) / 16), math.floor((z + dz * r) / 16), cell[2])
                fresh += min(1.0, (tick - self.covered.get(key, -4000)) / 2400)
            score = (
                2.5 * fresh
                + 0.20 * open_path
                + (5 if barren else 2.0) * green
                - 2 * canopy
                - 4 * wet
                - 2 * snow
                - sand
            )
            self.sector_samples.append((score + pig_colour, heading))
        if len(self.sector_samples) < 18:
            return "turn_right_big"
        _, heading = max(self.sector_samples, key=lambda p: p[0])
        self.sector_samples.clear()
        span = 88 if barren else 56
        self.destination = (
            x - span * math.sin(math.radians(heading)),
            z + span * math.cos(math.radians(heading)),
            tick + 800,
        )
        self.reset_navigation()
        return self.walk_bearing(state, priv, heading, span)

    def hunt(self, state, priv):
        if state["hand"] != "wooden_sword" or (priv or {}).get("grid") is None:
            return super().hunt(state, priv)
        entities = priv.get("entities", [])
        drops = [e for e in entities if e["name"] in ("beef", "porkchop")]
        animals = [e for e in entities if e["name"] in ("Cow", "Pig")]
        if not drops and self.carcass:
            cx, cy, cz, until = self.carcass
            distance = math.hypot(cx - state["x"], cz - state["z"])
            if state["ticks"] < until and distance > 0.65:
                bearing = math.degrees(math.atan2(state["x"] - cx, cz - state["z"]))
                return self.walk_bearing(state, priv, bearing, distance)
            self.carcass = None
        dead = [e for e in animals if e.get("life", 1) <= 0]
        if dead and not drops:
            e = min(dead, key=lambda v: math.hypot(v["dx"], v["dz"]))
            self.carcass = (
                state["x"] + e["dx"],
                state["y"] + e["dy"],
                state["z"] + e["dz"],
                state["ticks"] + 56,
            )
            heading = math.degrees(math.atan2(-e["dx"], e["dz"]))
            return self.walk_bearing(state, priv, heading, math.hypot(e["dx"], e["dz"]))
        if not (drops or animals):
            self.goal_check = None
            return super().hunt(state, priv)
        ray = priv.get("ray")
        if (
            not drops
            and ray
            and ray["hit"] == "entity"
            and ray["type"] in ("Pig", "Cow")
            and ray["distance"] <= 3.2
        ):
            return "attack"
        x, y, z, tick = (state[k] for k in ("x", "y", "z", "ticks"))
        grid = np.asarray(priv["grid"]).reshape(9, 21, 21)

        def entry(e):
            dx, dy, dz = (e["d" + k] for k in ("x", "y", "z"))
            site = math.floor((x + dx) / 5), math.floor((y + dy) / 4), math.floor((z + dz) / 5)
            yaw, pitch, distance = target_angles(dx, dy + 0.65, dz)
            line, _ = self.strip(state, grid, yaw, 5)
            cost = distance + 2.5 * abs(dy) - 0.55 * line
            if self.prey_id and self.prey_id == e.get("id") and not drops:
                cost -= 4
            if not drops and "life" in e:
                cost -= min(9, max(0, 10 - e["life"]) * 1.3)
            if self.track_position and not drops:
                cost += min(4, math.dist(self.track_position, (x + dx, z + dz)))
            if self.bad_sites.get(site, 0) > tick:
                cost += 36
            return cost, site, yaw, pitch, distance, dx, dy, dz, e.get("id")

        _, site, heading, pitch, dist, dx, dy, dz, identity = min(
            (entry(e) for e in drops or animals), key=lambda a: a[0]
        )
        self.prey_id = identity
        self.track_position = x + dx, z + dz
        if self.goal_check is None:
            self.goal_check = dist, tick
            self.reset_navigation()
            self.destination = None
            self.sector_samples.clear()
        best, when = self.goal_check
        if dist < best - 1.2:
            self.goal_check = dist, tick
        elif tick - when >= 176:
            self.bad_sites[site] = tick + 480
            self.goal_check = None
            self.escape_side *= -1
        if not drops and dist <= 2.75 and abs(dy) < 1.7:
            turn = self._turn_towards(state, heading) or self._pitch_towards(state, pitch, tolerance=8)
            if turn:
                return turn
            # Grass and flowers are encoded as air by the block table, yet can
            # intercept the crosshair. A single strike clears them before pursuit.
            if ray and ray["hit"] == "block" and ray["type"] == "air" and ray["distance"] < dist:
                return "attack"
            if not ray and dist < 1.05:
                return "back"
            if not ray and dist < 2.3:
                # At most one unaimed swing in the same position; then close the gap.
                if self.close_step is None or math.dist(self.close_step, (x, z)) > 0.5:
                    self.close_step = (x, z)
                    return "attack"
                return "forward"
        return self.walk_bearing(state, priv, heading, dist)
