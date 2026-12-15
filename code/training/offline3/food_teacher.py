import numpy as np
from math import atan2, cos, degrees, hypot, radians, sin, tan
from mc_rl.expert import target_angles, wrap
from mc_rl.privileged import ANIMALS, GRID_MIN, GRID_SHAPE, MEAT_DROPS, extract, grid_index
HEIGHTS = {"Cow": 1.4, "Pig": 0.9, "Sheep": 1.3, "Chicken": 0.7, "Rabbit": 0.5}


def animals(priv):
    return [entry for entry in priv["entities"] if entry["name"] in (*ANIMALS, *MEAT_DROPS)]


def clear_ray(priv, target):
    grid = priv["grid"]
    if len(grid) != np.prod(GRID_SHAPE):
        return True
    offset = np.asarray(priv["grid_offset"])
    eye = np.array([0, 1.62, 0])
    delta = np.asarray(target) - eye
    distance = np.linalg.norm(delta)
    for fraction in np.arange(0.65, distance - 0.5, 0.4) / max(distance, 0.01):
        block = np.floor(eye + delta * fraction - offset).astype(int)
        index = block - GRID_MIN
        if np.all(index >= 0) and np.all(index < GRID_SHAPE):
            if grid[grid_index(*block)] not in (1, 7):
                return False
    return True


def targets(state, priv):
    yaw, pitch = radians(state["yaw"]), radians(state["pitch"])
    focal = 32 / tan(radians(35))
    labels = []
    for entity in animals(priv):
        x, y, z = (entity[k] for k in ("dx", "dy", "dz"))
        kind = int(entity["name"] in MEAT_DROPS)
        h = HEIGHTS.get(entity["name"], 0.25)
        center_y = y + h * 0.55
        front = z * cos(yaw) - x * sin(yaw)
        right = -x * cos(yaw) - z * sin(yaw)
        height = center_y - 1.62
        depth = front * cos(pitch) - height * sin(pitch)
        up = front * sin(pitch) + height * cos(pitch)
        if depth < 0.65 or depth > 25:
            continue
        col, row = 32 + focal * right / depth, 32 - focal * up / depth
        if 1 <= col < 63 and 1 <= row < 63 and clear_ray(priv, (x, center_y, z)):
            labels.append((col, row, min(h * focal / depth, 50), hypot(x, z), kind))
    return labels


class Teacher:
    def __init__(self, seed):
        self.rng = np.random.default_rng(seed)
        self.heading = 0.0
        self.last_hit = -30
        self.previous = None
        self.stall = 0
        self.last_ground = None

    def act(self, state, priv, ticks):
        located = np.asarray((state["x"], state["z"]))
        if self.previous is not None:
            self.stall = self.stall + 1 if np.linalg.norm(located - self.previous) < 0.12 else 0
        self.previous = located
        visible = [e for e in animals(priv) if abs(e["dy"]) <= 5 and
                   clear_ray(priv, (e["dx"], e["dy"] + HEIGHTS.get(e["name"], 0.2) * 0.6, e["dz"]))]
        if visible and self.stall < 6:
            e = min(visible, key=lambda a: hypot(a["dx"], a["dz"]) + (0 if a["name"] in MEAT_DROPS else 3))
            h = HEIGHTS.get(e["name"], 0.2)
            yaw, pitch, distance = target_angles(e["dx"], e["dy"] + h * 0.64, e["dz"])
            delta = wrap(yaw - state["yaw"])
            action = aim(state, yaw, pitch)
            ray = priv.get("ray") or {}
            direct_hit = ray.get("hit") == "entity" and ray.get("type") in ANIMALS
            if direct_hit and ticks - self.last_hit >= 24:
                action["attack"] = 1
                self.last_hit = ticks
            if abs(delta) < 22 and (distance > 1.4 or e["name"] in MEAT_DROPS):
                action["forward"] = 1
                if distance > 4:
                    action["jump"] = 1
            return action
        if self.stall >= 6 or ticks % 176 == 0:
            self.heading = state["yaw"] + self.rng.choice((-1, 1)) * self.rng.integers(55, 145)
            self.stall = 0
        action = aim(state, self.heading, 6)
        if abs(wrap(self.heading - state["yaw"])) < 45:
            action.update(forward=1, jump=1, sprint=1)
        return action


def aim(state, yaw, pitch):
    camera = np.clip((pitch - state["pitch"], wrap(yaw - state["yaw"])), -48, 48)
    return {"camera": np.asarray(camera / 8, dtype=np.float32)}


