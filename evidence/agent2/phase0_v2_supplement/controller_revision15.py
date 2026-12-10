# Recording-only adaptation of frozen Expert from integration/phase0@2f82e0e.
# ANIMALS / MEAT_DROPS updated to current five species; MEAT_ITEMS is current ten meat inventory.
# All hidden geometry remains teacher_only. Original source is preserved alongside this file.
"""模仿学习的老师：看特权观测（方块网格、实体、准星）的脚本专家。

输出宏动作名字。学生策略只拿标准观测去模仿它，所以评测时不需要特权信息。
没有特权观测时退化成盲走 + 时钟循环。
"""

import math
from collections import defaultdict, deque

import numpy as np

from mc_rl.features import MEAT_ITEMS
from mc_rl.privileged import ANIMALS, MEAT_DROPS, HOSTILES

EYE = 1.62
REACH = 4.0
NIGHT_START = 13000


def wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


def target_angles(dx, dy, dz):
    """MC 约定：yaw 0 朝 +z，yaw 90 朝 -x；pitch 正值向下看。"""
    yaw = math.degrees(math.atan2(-dx, dz))
    horiz = math.hypot(dx, dz)
    pitch = math.degrees(math.atan2(EYE - dy, max(horiz, 1e-3)))
    return yaw, pitch, horiz


def block_at(grid, state, cell):
    x, y, z = (v - math.floor(state[k]) for v, k in zip(cell, ("x", "y", "z")))
    if -10 <= x <= 10 and -3 <= y <= 5 and -10 <= z <= 10:
        return int(grid[y + 3, z + 10, x + 10])
    return None


def sight_cells(state, yaw, pitch, reach=REACH):
    """Traverse actual voxels from the eye, in order, including their entry distances."""
    yaw, pitch = math.radians(yaw), math.radians(pitch)
    direction = (-math.sin(yaw) * math.cos(pitch), -math.sin(pitch), math.cos(yaw) * math.cos(pitch))
    eye = (state["x"], state["y"] + EYE, state["z"])
    cell = [math.floor(v) for v in eye]
    step = [1 if v > 0 else -1 for v in direction]
    stride = [1 / abs(v) if abs(v) > 1e-9 else math.inf for v in direction]
    edges = [(cell[i] + int(step[i] > 0) - eye[i]) / v if abs(v) > 1e-9 else math.inf
             for i, v in enumerate(direction)]
    distance = 0.0
    while distance <= reach:
        yield tuple(cell), distance
        distance = min(edges)
        for i in range(3):
            if edges[i] <= distance + 1e-9:
                cell[i] += step[i]
                edges[i] += stride[i]


def aimed_block(state, priv):
    ray = (priv or {}).get("ray") or {}
    if ray.get("hit") != "block" or ray["distance"] > REACH or priv.get("grid") is None:
        return None
    from mc_rl.privileged import CODE_NAMES
    grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
    for cell, _ in sight_cells(state, state["yaw"], state["pitch"]):
        code = block_at(grid, state, cell)
        if code != 1:
            return cell if CODE_NAMES.get(code) == ray["type"] else None
    return None


class Expert:
    def __init__(self, seed=0, eat_below=15, shelter_tick=10800, hunt_until=9000, safe_shelter_tick=2400):
        self.rng = np.random.default_rng(seed)
        self.safe_shelter_tick = safe_shelter_tick
        self.eat_below = eat_below
        self.shelter_tick = shelter_tick
        self.hunt_until = hunt_until

    def reset(self, task):
        self.task = task
        self.wander_turns = 0
        self.wander_steps = 0
        self.seal_tries = 0
        self.target = None
        self.best_dist = 0.0
        self.no_progress = 0
        self.chops = 0
        self.blacklist = set()
        self.attempts = defaultdict(int)
        self.last_gain = 0.0
        self.turn_dir = 1
        self.hazard_turns = 0
        self.hazard_cooldown = 0
        self.place_tries = 0
        self.mem = None
        self.shaft_anchor = None
        self.committed = False
        self.ground_search = 0
        self.bank_wait = None
        self.sighting = None
        self.chase_progress = None
        self.dig_progress = None
        self.bad_sites = set()
        self.running_strip = None
        self.strip_retry = 0
        self.mine_heading = None
        self.mine_mark = None
        self.mine_relief_until = 0
        self.mine_bypass_until = 0
        self.last_mine_stall = None
        self.coal_sites = {}
        self.ore_pickup = None
        self.torch_attempt = None
        self.meal_attempt = None
        self.meal_failures = 0
        self.ore_target = None
        self.shaft_ledge = None
        self.search_path = deque()
        self.search_visits = {}
        self.blocked_steps = {}
        self.search_bearing = None
        self.bearing_origin = None
        self.search_progress = None
        self.swim_mark = None
        self.swim_avoid = {}
        self.lower_wood_ground = False

    # ------------------------------------------------------------ 基础动作
    def _turn_towards(self, state, yaw_target):
        diff = wrap(yaw_target - state["yaw"])
        if abs(diff) >= 40:
            return "turn_right_big" if diff > 0 else "turn_left_big"
        if abs(diff) >= 9:
            return "turn_right" if diff > 0 else "turn_left"
        return None

    def _pitch_towards(self, state, pitch_target, tolerance=10.0):
        diff = pitch_target - state["pitch"]
        if diff > tolerance:
            return "look_down"
        if diff < -tolerance:
            return "look_up"
        return None

    def _go(self, state, priv=None):
        if state["stuck"] >= 2:
            ray = (priv or {}).get("ray")
            # 被树叶、泥土、沙子挡住：直接挖开（徒手挖这些很快），石头挖不动就绕。
            if ray and ray["hit"] == "block" and ray["type"] in ("leaves", "dirt", "sand") and ray["distance"] <= 2.0:
                return "chop"
            if state["stuck"] >= 3 and state["stuck"] % 4 == 3:
                return "look_up" if state["pitch"] > -10 else "look_level"
            # 转身不会移动，stuck 会一直涨；所以每 4 拍转一次，其余时间跳着往前顶。
            if state["stuck"] % 4 == 0:
                if state["stuck"] >= 16:
                    self.turn_dir = -self.turn_dir
                return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
            return "forward_jump"
        return "forward"

    def _hazard_ahead(self, state, priv):
        """正前方是水、岩浆，或者紧挨着一个至少 4 格深的坑。连续转了一圈都有危险就不再管（避免原地打转）。"""
        from mc_rl.privileged import GRID_MIN, GRID_SHAPE, grid_index

        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_SHAPE[0] * GRID_SHAPE[1] * GRID_SHAPE[2]:
            return False
        if self.hazard_turns >= 6:
            self.hazard_cooldown = 12
            self.hazard_turns = 0
        if self.hazard_cooldown > 0:
            self.hazard_cooldown -= 1
            return False
        yaw = math.radians(state["yaw"])
        hazard = False
        for dist in (1.2, 2.2):
            gx = int(math.floor(-math.sin(yaw) * dist + state["x"])) - int(math.floor(state["x"]))
            gz = int(math.floor(math.cos(yaw) * dist + state["z"])) - int(math.floor(state["z"]))
            column = [int(grid[grid_index(gx, gy, gz)]) for gy in (-3, -2, -1, 0)]
            if column[2] in (7, 8) or column[3] in (7, 8):
                hazard = True
            if dist < 2 and all(code == 1 for code in column):
                hazard = True
        self.hazard_turns = self.hazard_turns + 1 if hazard else 0
        return hazard

    def go_home(self, state, mem):
        """在水里或掉到出生点以下太深：朝出生点方向边跳边走（跳可以游泳、爬坡）。"""
        if mem is None or mem.spawn is None:
            return "forward_jump"
        dx, dz = mem.spawn[0] - state["x"], mem.spawn[2] - state["z"]
        turn = self._turn_towards(state, math.degrees(math.atan2(-dx, dz)))
        if turn and math.hypot(dx, dz) > 2:
            return turn
        if abs(state["pitch"]) > 20:
            return "look_level"
        return "forward_jump"

    def swim_to_shore(self, state, grid):
        """Swim up toward a low dry bank; change direction when a bank is impassable."""
        x, z, tick = state["x"], state["z"], state["ticks"]
        yaw = state["yaw"]
        if self.swim_mark:
            px, pz, since, heading = self.swim_mark
            if math.hypot(x - px, z - pz) >= 1.5:
                self.swim_mark = None
            elif tick - since >= 88:
                self.swim_avoid[heading] = tick + 280
                self.swim_mark = None
        if self.swim_mark is None:
            choices = []
            for heading in range(0, 360, 30):
                angle = math.radians(heading)
                score = -14.0 - abs(wrap(heading - yaw)) / 180
                for dist in range(1, 10):
                    dx = math.floor(x - math.sin(angle) * dist) - math.floor(x)
                    dz = math.floor(z + math.cos(angle) * dist) - math.floor(z)
                    col = grid[:, 10 + dz, 10 + dx]
                    if 8 in col[2:7]:
                        score -= 20
                        break
                    surface = next((h for h in range(2, 7) if col[h] == 1 and col[h + 1] == 1
                                    and col[h - 1] not in (1, 3, 7, 8)), None)
                    if surface is not None:
                        score = -dist - 2.5 * abs(surface - 3) - abs(wrap(heading - yaw)) / 180
                        break
                if self.swim_avoid.get(heading, 0) > tick:
                    score -= 30
                choices.append((score, heading))
            heading = max(choices)[1]
            self.swim_mark = x, z, tick, heading
        heading = self.swim_mark[3]
        turn = self._turn_towards(state, heading)
        if turn and state["air"] > 80:
            return turn
        if state["pitch"] > 20:
            return "look_level"
        return "forward_jump"

    def sprint_jump(self, state, priv):
        if self.in_danger(state) or self._hazard_ahead(state, priv):
            return self.go_home(state, self.mem) if self.in_danger(state) else "turn_right_big"
        if abs(state["pitch"]) > 20:
            return "look_level"
        return "sprint_jump"

    def follow_running_strip(self, state, grid):
        """Extend a verified straight sprint lane even while the player is airborne."""
        x, y, z = (state[k] for k in ("x", "y", "z"))
        tick = state["ticks"]

        def clearance(dx, dz, foot):
            if not 1 <= foot <= 6:
                return 0
            for step in range(1, 10):
                nx, nz = dx * step, dz * step
                columns = [(nx, nz)]
                if dx and dz:
                    columns.extend(((nx - dx, nz), (nx, nz - dz)))
                for gx, gz in columns:
                    col = grid[:, 10 + gz, 10 + gx]
                    if col[foot - 1] in (1, 3, 7, 8) or any(col[h] != 1 for h in range(foot, foot + 3)):
                        return step - 1
            return 9

        route = self.running_strip
        if not route:
            if tick < self.strip_retry or abs(y - round(y)) > 0.12:
                return None
            best = None
            for dx, dz in ((1, 0), (0, 1), (1, 1), (1, -1)):
                lo = max(0, clearance(-dx, -dz, 3) - 1)
                hi = max(0, clearance(dx, dz, 3) - 1)
                width = (lo + hi) * math.hypot(dx, dz)
                if width >= 11 and (best is None or width > best[0]):
                    best = width, dx, dz, lo, hi
            if best is None:
                self.strip_retry = tick + 48
                return None
            _, dx, dz, lo, hi = best
            route = self.running_strip = dict(
                origin=(math.floor(x) + 0.5, math.floor(z) + 0.5),
                floor=round(y), direction=(dx, dz), bounds=[-lo, hi],
                sign=(1 if hi >= lo else -1), last=None, since=tick,
            )
        ox, oz = route["origin"]
        dx, dz = route["direction"]
        norm = math.hypot(dx, dz)
        along = ((x - ox) * dx + (z - oz) * dz) / (norm * norm)
        across = abs((x - ox) * dz - (z - oz) * dx) / norm
        if across > 1.8 or abs(y - route["floor"]) > 2:
            self.running_strip = None
            return None
        sign = route["sign"]
        side = int(sign > 0)
        remaining = sign * (route["bounds"][side] - along) * norm
        if remaining < 8:
            foot = 3 + route["floor"] - math.floor(y)
            extra = max(0, clearance(sign * dx, sign * dz, foot) - 1)
            if extra * norm > remaining + 1.5:
                route["bounds"][side] = along + sign * extra
                remaining = extra * norm
        if remaining < 2.8:
            sign = route["sign"] = -sign
            route["last"], route["since"] = None, tick
            remaining = sign * (route["bounds"][int(sign > 0)] - along) * norm
        if route["last"] is None or abs(along - route["last"]) * norm >= 1.5:
            route["last"], route["since"] = along, tick
        elif tick - route["since"] > 100:
            self.running_strip, self.strip_retry = None, tick + 100
            return None
        turn = self._turn_towards(state, math.degrees(math.atan2(-sign * dx, sign * dz)))
        if turn:
            return turn
        if abs(state["pitch"]) > 16:
            return "look_level"
        return "sprint_jump" if remaining >= 5 else "forward"

    def run_with_meat(self, state, priv):
        """Choose a stretch of traversable ground and verify that sprinting moves the player."""
        if (priv or {}).get("grid") is None:
            return self.sprint_jump(state, priv)
        grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
        move = self.follow_running_strip(state, grid)
        if move:
            return move
        return self.explore_land(state, priv)

    def in_danger(self, state):
        return state["air"] < 290 or (state["dy"] < -8 and not self.lower_wood_ground)

    def _safe_lower_wood_ground(self, state, priv):
        """A daylight hillside below spawn is not itself an emergency.

        Relax only the altitude trigger during early wood collection. Verify
        actual dry footing; falling, submerged, unobserved and dark positions
        retain the original escape policy. Never change dusk/shelter dispatch.
        """
        if (self.task.name != "survive_day" or self.committed
                or state["ticks"] >= self.shelter_tick
                or (state["wooden_sword"] and state["wooden_pickaxe"])
                or state["air"] < 290 or state["dy"] >= -8
                or state["sky_light"] < 0.5
                or abs(state["y"] - round(state["y"])) > 0.03):
            return False
        raw = (priv or {}).get("grid")
        if raw is None or np.asarray(raw).size != 9 * 21 * 21:
            return False
        grid = np.asarray(raw).reshape(9, 21, 21)
        return bool(grid[2, 10, 10] in (2, 3, 4, 5, 6, 9)
                    and grid[3, 10, 10] == grid[4, 10, 10] == 1)

    def wander(self, state, priv=None):
        """没有目标时的探索：沿一个方向走，躲开水和悬崖，偶尔换方向，撞墙就跳或绕开。"""
        if self.in_danger(state):
            return self.go_home(state, self.mem)
        if abs(state["pitch"]) > 20:
            return "look_level"
        self.wander_steps += 1
        if self._hazard_ahead(state, priv):
            return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
        if self.wander_steps % 150 == 0:
            self.turn_dir = 1 if self.rng.random() < 0.5 else -1
            return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
        if self.wander_steps % 30 == 0:
            return "turn_right" if self.rng.random() < 0.5 else "turn_left"
        return self._go(state, priv)

    # ------------------------------------------------------------ 技能
    def _key(self, state, point):
        return tuple(math.floor(state[k] + v) for k, v in zip(("x", "y", "z"), point))

    def chop_toward(self, state, priv, kinds=("log",)):
        """走到最近的可达目标方块前，对准并砍。没有进展的目标拉黑，被挡住就砍掉挡路的方块。"""
        ray = (priv or {}).get("ray")
        gained = state["log"] + state["cobblestone"] + state["coal"]
        if gained > self.last_gain:
            self.attempts.clear()
            self.chops = 0
        self.last_gain = gained
        if ray and ray["hit"] == "block" and ray["type"] in kinds and ray["distance"] <= REACH:
            key = aimed_block(state, priv)
            if key is None:
                # The mock and gridless observations still provide a ray distance.
                cells = sight_cells(state, state["yaw"], state["pitch"], ray["distance"] + 0.02)
                key = list(cells)[-1][0]
            if self.target != key:
                self.target, self.chops, self.no_progress = key, 0, 0
                self.best_dist = ray["distance"]
            self.chops += 1
            self.attempts[key] += 1
            if self.chops <= 10 and self.attempts[key] <= 30 and key not in self.blacklist:
                return "chop"
            self.blacklist.add(key)
        points = (priv or {}).get("logs") if kinds == ("log",) else self._blocks(priv, kinds, state)
        reachable = [p for p in (points or []) if -0.5 <= p[1] <= 3.6 and self._key(state, p) not in self.blacklist]
        if not reachable:
            if ray and ray.get("type") in kinds and self.target in self.blacklist:
                return "turn_right_big"
            if self.task.name in ("eat", "hunt", "torch"):
                return self.explore_land(state, priv)
            return self.wander(state, priv)
        best = min(reachable, key=lambda p: math.hypot(p[0], p[2]) + 0.6 * abs(p[1] - 1.0))
        key = self._key(state, best)
        # 每个目标累计尝试次数（跨目标切换也不清零），太多次还没拿到就拉黑——防止在两根原木之间来回切换卡死
        self.attempts[key] += 1
        if self.attempts[key] > 30:
            self.blacklist.add(key)
            self.target = None
            return "turn_left_big" if self.rng.random() < 0.5 else "turn_right_big"
        yaw, pitch, horiz = target_angles(*best)
        if key != self.target:
            self.target, self.best_dist, self.no_progress, self.chops = key, horiz, 0, 0
        elif horiz < self.best_dist - 0.25:
            self.best_dist, self.no_progress = horiz, 0
        else:
            self.no_progress += 1
        if self.no_progress > 24:
            self.blacklist.add(key)
            self.target = None
            return "turn_left_big" if self.rng.random() < 0.5 else "turn_right_big"
        turn = self._turn_towards(state, yaw)
        if turn:
            return turn
        if horiz > 2.4:
            if abs(state["pitch"]) > 25:
                return "look_level"
            if state["stuck"] >= 2:
                if ray and ray["hit"] == "block" and ray["type"] not in ("air", "water", "lava") and ray["distance"] <= 2.0:
                    return "chop"  # 树叶、泥土挡路：砍开
                return "forward_jump"
            if self._hazard_ahead(state, priv):
                self.blacklist.add(key)
                self.target = None
                return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
            if self.task.name in ("hunt", "eat") and horiz > 5 and priv.get("grid") is not None:
                return "sprint_jump"
            return "forward"
        look = self._pitch_towards(state, pitch)
        if look:
            return look
        self.chops += 1
        if ray and ray["hit"] == "block" and ray["type"] == "leaves":
            return "chop"
        return "forward" if self.chops % 5 == 4 else "chop"

    def _blocks(self, priv, kinds, state=None):
        from mc_rl.privileged import CODE_NAMES, GRID_MIN, GRID_SHAPE

        grid = (priv or {}).get("grid")
        if grid is None:
            return []
        codes = [code for code, name in CODE_NAMES.items() if name in kinds]
        out = []
        off = priv.get("grid_offset")
        if off is None:
            off = tuple(math.floor(state[k]) - state[k] for k in ("x", "y", "z")) if state else (0, 0, 0)
        for flat in np.flatnonzero(np.isin(grid, codes)):
            flat = int(flat)
            x = flat % GRID_SHAPE[0]
            z = (flat // GRID_SHAPE[0]) % GRID_SHAPE[2]
            y = flat // (GRID_SHAPE[0] * GRID_SHAPE[2])
            out.append((x + GRID_MIN[0] + 0.5 + off[0], y + GRID_MIN[1] + 0.5 + off[1], z + GRID_MIN[2] + 0.5 + off[2]))
        return out

    def approach_on_land(self, state, priv, dx, dy, dz):
        """Choose the first traversable step toward a visible goal in the local grid."""
        if not priv or priv.get("grid") is None:
            return None
        grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
        x, z = state["x"], state["z"]
        tx, tz = x - math.floor(x) + dx, z - math.floor(z) + dz
        start = (0, 3, 0)
        queue = deque([(start, None, 0)])
        seen = {start}
        best = (float("inf"), None)
        while queue:
            (cx, h, cz), first, cost = queue.popleft()
            if first:
                remaining = math.hypot(cx + 0.5 - tx, cz + 0.5 - tz)
                score = remaining + 0.4 * abs(h - 3 - dy) + 0.2 * cost
                if score < best[0]:
                    best = (score, first)
                if remaining < 0.8 and abs(h - 3 - dy) < 1.5:
                    break
            for ax, az in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nx, nz = cx + ax, cz + az
                if abs(nx) > 8 or abs(nz) > 8:
                    continue
                col = grid[:, 10 + nz, 10 + nx]
                nh = next(
                    (
                        v
                        for v in (h, h + 1, h - 1)
                        if 1 <= v <= 6 and col[v - 1] not in (1, 7, 8) and col[v] == 1 and col[v + 1] == 1
                    ),
                    None,
                )
                key = (nx, nh, nz)
                if nh is None or key in seen:
                    continue
                seen.add(key)
                queue.append((key, first or key, cost + 1))
        if best[1] is None:
            return None
        nx, nh, nz = best[1]
        heading = math.degrees(math.atan2(-(nx + 0.5 - (x % 1)), nz + 0.5 - (z % 1)))
        turn = self._turn_towards(state, heading)
        if turn:
            return turn
        if abs(state["pitch"]) > 23:
            return "look_level"
        return "forward_jump" if nh > 3 else "forward"

    def get_sword(self, state, priv, tracker):
        """打猎前先做木剑：徒手一下只掉 1 点血，被打的动物还会被击退、逃跑；木剑约 4 点，3 下就够。"""
        if state["wooden_sword"] >= 1:
            return None
        if (
            tracker.events.get("table_placed")
            and not state["table_near"]
            and state.get("table_offset")
            and state["planks"] >= 2
            and state["stick"]
        ):
            dx, dy, dz = state["table_offset"]
            path = self.approach_on_land(state, priv, dx, dy, dz)
            return path or self._turn_towards(state, target_angles(dx, dy, dz)[0]) or self._go(state, priv)
        if tracker.collected["log"] < 3 and state["planks"] < 6:
            return self.chop_toward(state, priv)
        return self.craft_chain(state, want_tools=True, tracker=tracker) or self.chop_toward(state, priv)

    def explore_land(self, state, priv, destination=None):
        """Follow connected walkable cells, giving recently visited ground a lower priority."""
        if not priv or priv.get("grid") is None:
            return self.wander(state, priv)
        x, y, z = (state[k] for k in ("x", "y", "z"))
        tick = state["ticks"]
        bx, by, bz = map(math.floor, (x, y, z))
        self.search_visits[bx // 4, bz // 4] = tick
        foraging = self.task.name in ("hunt", "eat")
        if foraging and self.search_bearing is None:
            self.search_bearing = state["yaw"]
            self.bearing_origin = x, z, tick
        if foraging and tick - self.bearing_origin[2] >= 240:
            ox, oz, _ = self.bearing_origin
            angle = math.radians(self.search_bearing)
            advance = -(x - ox) * math.sin(angle) + (z - oz) * math.cos(angle)
            if advance < 5:
                self.search_bearing = wrap(self.search_bearing + 85)
                self.search_path.clear()
            self.bearing_origin = x, z, tick
        while self.search_path:
            tx, ty, tz = self.search_path[0]
            if math.hypot(tx - x, tz - z) > 0.85:
                break
            self.search_path.popleft()
            self.search_progress = None
        if self.search_path:
            distance = math.hypot(tx - x, tz - z)
            if self.search_progress is None or distance < self.search_progress[0] - 0.25:
                self.search_progress = distance, tick
            elif tick - self.search_progress[1] >= 80 or abs(ty - y) > 2.2:
                dx, dz = tx - x, tz - z
                step = (int(math.copysign(1, dx)), 0) if abs(dx) >= abs(dz) else (0, int(math.copysign(1, dz)))
                self.blocked_steps[bx, bz, step] = tick + 400
                self.search_path.clear()
        if not self.search_path:
            self.search_progress = None
            grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
            start = (0, 3, 0)
            parent = {start: None}
            queue = deque([(start, 0)])
            if destination is not None:
                angle = math.atan2(x - destination[0], destination[1] - z)
            else:
                angle = math.radians(self.search_bearing if foraging else state["yaw"])
            best, highest = None, -float("inf")
            while queue:
                pos, steps = queue.popleft()
                cx, h, cz = pos
                if steps:
                    last = self.search_visits.get(((bx + cx) // 4, (bz + cz) // 4), -10000)
                    score = (math.hypot(cx, cz) - 0.3 * steps
                             + 0.22 * (cz * math.cos(angle) - cx * math.sin(angle))
                             - max(0, 10 - (tick - last) / 80))
                    if foraging:
                        score += 1.55 * (cz * math.cos(angle) - cx * math.sin(angle))
                    if score > highest:
                        best, highest = pos, score
                for dx, dz in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    nx, nz = cx + dx, cz + dz
                    if abs(nx) > 8 or abs(nz) > 8:
                        continue
                    if self.blocked_steps.get((bx + cx, bz + cz, (dx, dz)), 0) > tick:
                        continue
                    col = grid[:, 10 + nz, 10 + nx]
                    for nh in (h, h + 1, h - 1):
                        if not (1 <= nh <= 6 and col[nh - 1] not in (1, 7, 8)
                                and col[nh] == 1 and col[nh + 1] == 1):
                            continue
                        if nh > h and grid[h + 2, 10 + cz, 10 + cx] != 1:
                            continue
                        node = nx, nh, nz
                        if node not in parent:
                            parent[node] = pos
                            queue.append((node, steps + 1))
                        break
            if best is None:
                ray = priv.get("ray") or {}
                if ray.get("type") in ("dirt", "leaves", "sand", "log") and ray.get("distance", 9) < 2.7:
                    return "chop"
                return self._go(state, priv)
            chain = []
            while best != start:
                chain.append(best)
                best = parent[best]
            previous = start
            direction = None
            for node in reversed(chain):
                delta = tuple(b - a for a, b in zip(previous, node))
                if delta == direction:
                    self.search_path.pop()
                nx, nh, nz = node
                self.search_path.append((bx + nx + 0.5, by + nh - 3, bz + nz + 0.5))
                previous, direction = node, delta
        tx, ty, tz = self.search_path[0]
        distance = math.hypot(tx - x, tz - z)
        turn = self._turn_towards(state, math.degrees(math.atan2(x - tx, tz - z)))
        if turn:
            return turn
        if abs(state["pitch"]) > 24:
            return "look_level"
        if ty > y + 0.4:
            return "forward_jump"
        return "sprint_jump" if distance > 4.8 else "forward"

    def hunt(self, state, priv):
        if state["wooden_sword"] >= 1 and state["hand"] != "wooden_sword":
            return "equip_sword"
        entities = (priv or {}).get("entities") or []
        drops = [e for e in entities if e["name"] in MEAT_DROPS]
        animals = [e for e in entities if e["name"] in ANIMALS]
        ray = (priv or {}).get("ray")
        if not drops and ray and ray["hit"] == "entity" and ray["type"] in ANIMALS and ray["distance"] <= 3.2:
            seen = [e for e in animals if e["name"] == ray["type"]]
            if seen:
                prey = min(seen, key=lambda e: math.hypot(e["dx"], e["dz"]))
                self.sighting = state["x"] + prey["dx"], state["z"] + prey["dz"], state["ticks"]
            return "attack"
        if self.sighting and state["ticks"] - self.sighting[2] < 180:
            sx, sz, _ = self.sighting
            drops += [e for e in entities if e["name"] == "item" and math.hypot(e["dx"], e["dz"]) < 6
                      and math.hypot(state["x"] + e["dx"] - sx, state["z"] + e["dz"] - sz) < 3]
        targets = drops or animals
        if not targets:
            self.chase_progress = None
            if self.sighting:
                x, z, when = self.sighting
                dx, dz = x - state["x"], z - state["z"]
                if (self.task.name in ("hunt", "eat") and state["ticks"] - when < 4800
                        and math.hypot(dx, dz) > 7 and (priv or {}).get("grid") is not None):
                    return self.explore_land(state, priv, (x, z))
                if state["ticks"] - when < 480 and math.hypot(dx, dz) > 2:
                    turn = self._turn_towards(state, math.degrees(math.atan2(-dx, dz)))
                    path = self.approach_on_land(state, priv, dx, 0, dz)
                    return path or turn or self._go(state, priv)
                self.sighting = None
            return self.explore_land(state, priv)
        target = min(targets, key=lambda e: math.hypot(e["dx"], e["dz"]))
        if target in animals:
            self.sighting = (state["x"] + target["dx"], state["z"] + target["dz"], state["ticks"])
        yaw, pitch, horiz = target_angles(target["dx"], target["dy"] + 0.6, target["dz"])
        if target in animals and (priv or {}).get("grid") is not None and horiz > 3:
            # Keep a moving prey's position current, but measure progress toward it over time.
            tick = state["ticks"]
            last = self.chase_progress
            if last is None or last[0] != target["name"] or horiz < last[1] - 1.5:
                self.chase_progress = target["name"], horiz, tick
            elif tick - last[2] >= 120:
                dest = self.sighting[:2]
                return self.explore_land(state, priv, dest)
        else:
            self.chase_progress = None
        if horiz > 2.4 and (state["stuck"] >= 2 or abs(target["dy"]) > 1.1):
            path = self.approach_on_land(state, priv, target["dx"], target["dy"], target["dz"])
            if path:
                return path
        turn = self._turn_towards(state, yaw)
        if turn:
            return turn
        if target in drops or horiz > 2.2:
            if abs(state["pitch"]) > 30:
                return "look_level"
            if self._hazard_ahead(state, priv) and horiz > 3:
                return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
            if horiz > 5 and state["stuck"] < 2 and target in animals:
                return "sprint_jump"
            return self._go(state, priv)
        look = self._pitch_towards(state, pitch, tolerance=15)
        if look:
            return look
        if ray and ray["hit"] == "block" and ray["distance"] <= REACH:
            if ray["type"] in ("log", "leaves", "dirt", "sand"):
                return "chop"
            return "back"
        return "attack"

    def eat(self, state):
        if state["hand"] not in MEAT_ITEMS or state.get(state["hand"], 0) < 1:
            return "equip_meat"
        if self.meal_attempt:
            tick, meat, food = self.meal_attempt
            if self.mem.last_macro == "eat" and 0 < state["ticks"] - tick <= 40:
                unchanged = state["meat"] >= meat and state["food"] <= food
                self.meal_failures = self.meal_failures + 1 if unchanged else 0
            elif state["ticks"] != tick:
                self.meal_failures = 0
        if self.meal_failures >= 2:
            self.meal_failures = 0
            self.meal_attempt = None
            return "look_up" if state["pitch"] > -75 else "turn_right_big"
        self.meal_attempt = state["ticks"], state["meat"], state["food"]
        return "eat"

    def craft_chain(self, state, want_tools=False, want_table_placed=True, tracker=None):
        placed = tracker is not None and tracker.events.get("table_placed", 0) > 0
        need_planks = 4 + (5 if want_tools else 0) + (2 if state["stick"] < (3 if want_tools else 1) else 0)
        if state["log"] >= 1 and state["planks"] < need_planks:
            return "craft_planks"
        if state["crafting_table"] < 1 and not placed and state["planks"] >= 4 and \
                (not want_tools or state["planks"] >= 6 or state["log"] < 1):
            if state["stick"] < 1 and state["planks"] >= 6:
                return "craft_stick"
            return "craft_table"
        if state["stick"] < (3 if want_tools else 1) and state["planks"] >= 2:
            return "craft_stick"
        if want_table_placed and state["crafting_table"] >= 1 and not placed:
            self.place_tries += 1
            if self.place_tries % 3 == 0:
                return "turn_right_big" if self.place_tries % 6 == 0 else "back"
            return "place_table"
        if want_tools and state["table_near"] > 0.5:
            if state["wooden_sword"] < 1 and state["planks"] >= 2 and state["stick"] >= 1:
                return "craft_sword"
            if state["wooden_pickaxe"] < 1 and state["planks"] >= 3 and state["stick"] >= 2:
                return "craft_pickaxe"
        return None

    def resupply_at_table(self, state, priv, tracker):
        """Independent tool lesson: establish the table early, replenish and return."""
        if not tracker.events.get("table_placed"):
            if state["crafting_table"]:
                return self.craft_chain(state, tracker=tracker)
            if state["planks"] >= 4:
                return "craft_table"
            return "craft_planks" if state["log"] else self.chop_toward(state, priv)
        missing_sword = state["wooden_sword"] == 0
        missing_pick = state["wooden_pickaxe"] == 0
        if not (missing_pick or missing_sword):
            return "equip_sword" if state["hand"] != "wooden_sword" else "noop"
        sticks = int(missing_sword) + 2 * int(missing_pick)
        boards = 2 * int(missing_sword) + 3 * int(missing_pick) + 2 * int(state["stick"] < sticks)
        if state["planks"] < boards:
            if state["log"]:
                return "craft_planks"
            # When other timber is visible, move to that stand before resupplying.
            offset = state["table_offset"]
            if state["table_near"] and offset and priv:
                trees = [
                    p
                    for p in priv["logs"]
                    if -0.5 <= p[1] <= 3.6 and math.hypot(p[0] - offset[0], p[2] - offset[2]) > 6
                ]
                if trees:
                    point = min(trees, key=lambda p: math.hypot(p[0], p[2]))
                    yaw, _, _ = target_angles(*point)
                    if self._hazard_ahead(state, priv):
                        return "turn_right_big"
                    return self._turn_towards(state, yaw) or self._go(state, priv)
            return self.chop_toward(state, priv)
        if state["stick"] < sticks:
            return "craft_stick"
        if state["table_offset"]:
            yaw, _, distance = target_angles(*state["table_offset"])
            if not state["table_near"] or (self.place_tries > 3 and distance > 2):
                self.place_tries = 0
                return self._turn_towards(state, yaw) or self._go(state, priv)
        self.place_tries += 1
        return "craft_sword" if missing_sword else "craft_pickaxe"

    def shaft_depth(self, state):
        """当前所在竖井的深度：离自己开挖点水平 1.2 格以内才算在井里。"""
        a = self.shaft_anchor
        if a is None or math.hypot(state["x"] - a[0], state["z"] - a[2]) > 1.2:
            return None
        return a[1] - state["y"]

    def _ground(self, priv):
        """脚下方块的编码（特权网格），没有网格时返回 None。"""
        from mc_rl.privileged import GRID_SHAPE, grid_index

        grid = (priv or {}).get("grid")
        if grid is None or len(grid) != GRID_SHAPE[0] * GRID_SHAPE[1] * GRID_SHAPE[2]:
            return None
        return int(grid[grid_index(0, -1, 0)])

    def chip_from_ledge(self, state, priv, grid, target, protected):
        """Aim from a stationary ledge. Even after the target breaks, the beam must miss both floors."""
        desired, _, _ = target_angles(target[0] + .5 - state["x"], target[1] + .5 - state["y"],
                                      target[2] + .5 - state["z"])
        center = round(wrap(desired - state["yaw"]) / 15)
        choices = []
        for offset in (0, 1, -1, 2, -2, 3, -3):
            yaw = state["yaw"] + 15 * (center + offset)
            for step in range(-12, 13):
                pitch = state["pitch"] + 15 * step
                if not -90 <= pitch <= 90:
                    continue
                cells = list(sight_cells(state, yaw, pitch, 5.5))
                if any(cell in protected for cell, _ in cells):
                    continue
                for i, (cell, dist) in enumerate(cells):
                    if dist > REACH or block_at(grid, state, cell) != 1:
                        break
                if cell != target or dist > REACH or i + 1 >= len(cells):
                    continue
                length = cells[i + 1][1] - dist
                if length < 0.18:
                    continue
                effort = abs(wrap(yaw - state["yaw"])) + abs(pitch - state["pitch"])
                choices.append((effort, -length, yaw, pitch))
        if not choices:
            return None
        _, _, yaw, pitch = min(choices)
        turn = self._turn_towards(state, yaw) or self._pitch_towards(state, pitch, 7)
        if turn:
            return turn
        return "chop" if aimed_block(state, priv) == target else None

    def finish_shaft(self, state, priv, grid):
        """Stand beside the original shaft to clear its last layers without falling while attacking."""
        plan = self.shaft_ledge
        sx, floor, sz = plan["start"]
        bottom = plan["bottom"]
        cell = math.floor(state["x"]), math.floor(state["z"])
        origin = sx, sz

        def walk_to(x, z):
            yaw, _, _ = target_angles(x + .5 - state["x"], 0, z + .5 - state["z"])
            return self._turn_towards(state, yaw) or "forward"

        def safe_stop():
            if cell != origin:
                if any(block_at(grid, state, (sx, h, sz)) in (2, 4, 5, 6, 9)
                       for h in range(bottom - 1, floor)):
                    return walk_to(sx, sz)
                return "sneak"
            if state["dirt"] + state["cobblestone"] and not (state["sealed"] and state["sky"] < .5):
                return "seal_above"
            return "sneak"

        if block_at(grid, state, (sx, bottom - 1, sz)) not in (2, 4, 5, 6, 9):
            return safe_stop()
        if all(block_at(grid, state, (sx, h, sz)) == 1 for h in range(bottom, floor)):
            if cell != origin:
                return walk_to(sx, sz)
            if state["y"] > bottom + .05:
                return "sneak"  # let the player land before attempting the cap
            self.shaft_ledge = None
            return None
        if state["ticks"] - plan["since"] >= 720:
            return safe_stop()
        for dx, dz in plan["directions"]:
            px, pz = sx + dx, sz + dz
            if (px, pz) in plan["unusable"]:
                continue
            platform = (px, floor - 1, pz)
            protected = (platform, (sx, bottom - 1, sz))
            if block_at(grid, state, platform) not in (2, 4, 5, 6, 9):
                plan["unusable"].add((px, pz))
                continue
            if cell == origin:
                for h in (floor + 1, floor):
                    target = px, h, pz
                    code = block_at(grid, state, target)
                    if code == 1:
                        continue
                    if code in (2, 3, 4, 5, 6, 9):
                        move = self.chip_from_ledge(state, priv, grid, target, protected)
                        if move:
                            return move
                    plan["unusable"].add((px, pz))
                    break
                else:
                    return walk_to(px, pz)
            elif cell == (px, pz):
                for h in range(floor - 1, bottom - 1, -1):
                    target = sx, h, sz
                    code = block_at(grid, state, target)
                    if code != 1:
                        if code in (2, 3, 4, 5, 6, 9):
                            move = self.chip_from_ledge(state, priv, grid, target, protected)
                            if move:
                                return move
                        plan["unusable"].add((px, pz))
                        return walk_to(sx, sz)
            else:
                return walk_to(sx, sz)
        return safe_stop()

    def shelter(self, state, tracker, priv=None):
        """原地挖 3 格竖井并封顶。脚下是沙子、石头、水时先走到泥土地上（徒手挖不出能封顶的方块）。"""
        depth = self.shaft_depth(state)
        seal_blocks = state["dirt"] + state["cobblestone"]
        cell = (math.floor(state["x"]), math.floor(state["z"]))
        if self.shaft_anchor and (priv or {}).get("grid") is not None:
            grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
            sx, top, sz = (math.floor(v + 1e-7) for v in self.shaft_anchor)
            bottom = top - 3
            if (not self.shaft_ledge and cell == (sx, sz) and depth is not None
                    and 0.95 <= depth < 2.95 and abs(state["y"] - round(state["y"])) < .05):
                support = block_at(grid, state, (sx, bottom - 1, sz))
                if support not in (5, 6) or state["hand"] == "wooden_pickaxe":
                    directions = sorted(((1, 0), (-1, 0), (0, 1), (0, -1)), key=lambda d:
                                        abs(wrap(target_angles(d[0], 0, d[1])[0] - state["yaw"])))
                    self.shaft_ledge = dict(start=(sx, round(state["y"]), sz), bottom=bottom,
                                            directions=directions, unusable=set(), since=state["ticks"])
            if self.shaft_ledge:
                move = self.finish_shaft(state, priv, grid)
                if move:
                    return move
        if depth is not None and depth < 2.95:
            old, since = self.dig_progress or (0.0, state["ticks"])
            if depth > old + 0.25:
                self.dig_progress = (depth, state["ticks"])
            elif state["ticks"] - since >= 144:
                if depth < 1:
                    self.bad_sites.add(cell)
                    self.shaft_anchor = None
                    self.committed = False
                    depth = None
                elif state["wooden_pickaxe"] and state["hand"] != "wooden_pickaxe":
                    self.dig_progress = (depth, state["ticks"])
                    return "equip_pickaxe"
        if depth is None:
            ground = self._ground(priv)
            if not self.bank_wait or self.bank_wait[0] != cell:
                self.bank_wait = cell, state["ticks"]
            stalled = state["ticks"] - self.bank_wait[1] >= 128
            solid_site = ground in (5, 6) or (stalled and ground in (0, 9))
            if solid_site and ground != 5:
                column = np.asarray(priv["grid"]).reshape(9, 21, 21)[:3, 10, 10]
                solid_site = all(v not in (1, 7, 8) for v in column)
            stone_site = solid_site and state["wooden_pickaxe"] and seal_blocks > 0
            if stone_site and state["hand"] != "wooden_pickaxe":
                return "equip_pickaxe"
            if ground is not None:
                column = np.asarray(priv["grid"]).reshape(9, 21, 21)[:3, 10, 10]
                if any(v in (1, 7, 8) for v in column):
                    self.bad_sites.add(cell)
            if ground is not None and ((ground != 4 and not stone_site) or cell in self.bad_sites):
                grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
                if stalled:
                    ray = priv.get("ray") or {}
                    if ray.get("type") in ("stone", "coal_ore", "dirt", "sand", "leaves", "log") and ray.get("distance", 9) < 2.8:
                        if ray["type"] in ("stone", "coal_ore") and state["wooden_pickaxe"] and state["hand"] != "wooden_pickaxe":
                            return "equip_pickaxe"
                        return "chop"
                sites = []
                for dz in range(-8, 9):
                    for dx in range(-8, 9):
                        if (cell[0] + dx, cell[1] + dz) in self.bad_sites or not (dx or dz):
                            continue
                        for foot in (3, 4, 2):
                            col = grid[:, 10 + dz, 10 + dx]
                            if (col[foot - 1] == 4 and col[foot] == 1 and col[foot + 1] == 1
                                    and all(v not in (1, 7, 8) for v in col[max(0, foot - 3):foot])):
                                sites.append((dx * dx + dz * dz + 4 * abs(foot - 3), dx, foot, dz))
                                break
                if sites:
                    _, dx, foot, dz = min(sites)
                    gx = cell[0] + dx + 0.5 - state["x"]
                    gz = cell[1] + dz + 0.5 - state["z"]
                    if stalled:
                        path = self.approach_on_land(state, priv, gx, foot - 3, gz)
                        if path:
                            return path
                    yaw = math.degrees(math.atan2(-gx, gz))
                    turn = self._turn_towards(state, yaw)
                    if turn:
                        return turn
                    if abs(state["pitch"]) > 25:
                        return "look_level"
                    return self._go(state, priv)
                ray = priv.get("ray") or {}
                if ray.get("type") == "stone" and ray["distance"] < 2 and state["wooden_pickaxe"]:
                    return "chop" if state["hand"] == "wooden_pickaxe" else "equip_pickaxe"
                # Seek a new foothold even if the current position is below spawn.
                return self._go(state, priv) if state["stuck"] < 3 else "back"
            # Aim before holding attack so the six-pulse macro starts on the floor.
            if state["pitch"] < 77:
                return "look_down"
            self.shaft_anchor = (state["x"], state["y"], state["z"])
            self.seal_tries = 0
            self.dig_progress = (0.0, state["ticks"])
            return "dig_down"
        if depth >= 2:
            self.committed = True
        if state["sky"] < 0.5 and depth >= 2 and state["sealed"] >= 1:
            if state["food"] < self.eat_below and state["meat"] >= 1:
                return self.eat(state)
            return "sneak"
        if depth < 2.95:
            return "dig_down"
        self.seal_tries += 1
        if not seal_blocks or self.seal_tries % 9 == 0:
            return "back"
        return "seal_above"

    # ------------------------------------------------------------ 扩展任务的技能
    def homing(self, state, priv, tracker):
        """先背对出生点走出 24 格，再按“出生点方位”走回去。"""
        home_yaw = state["yaw"] + state.get("home_rel", 0.0)
        if tracker.max_dist < 25:
            if state["dist"] > 3:
                turn = self._turn_towards(state, home_yaw + 180.0)
                if turn:
                    return turn
            return self.wander(state, priv) if state["dist"] <= 3 else self._go(state, priv)
        turn = self._turn_towards(state, home_yaw)
        if turn:
            return turn
        if abs(state["pitch"]) > 20:
            return "look_level"
        return self._go(state, priv)

    def fight(self, state, priv):
        """夜里对付怪物：躲开苦力怕，其余靠近后挥剑。"""
        entities = (priv or {}).get("entities") or []
        creepers = [e for e in entities if e["name"] == "Creeper" and math.hypot(e["dx"], e["dz"]) < 5]
        if creepers:
            c = creepers[0]
            turn = self._turn_towards(state, math.degrees(math.atan2(c["dx"], -c["dz"])))
            return turn or self._go(state, priv)
        ray = (priv or {}).get("ray")
        if ray and ray["hit"] == "entity" and ray["type"] in ("Zombie", "Skeleton", "Spider") and ray["distance"] <= 3.2:
            return "attack"
        targets = [e for e in entities if e["name"] in ("Zombie", "Skeleton", "Spider")]
        if not targets:
            return "sneak"
        target = min(targets, key=lambda e: math.hypot(e["dx"], e["dz"]))
        yaw, pitch, horiz = target_angles(target["dx"], target["dy"] + 1.0, target["dz"])
        turn = self._turn_towards(state, yaw)
        if turn:
            return turn
        if horiz > 2.5:
            return self._go(state, priv)
        return self._pitch_towards(state, pitch, tolerance=15) or "attack"

    def combat(self, state, priv, mem, tracker):
        if state["wooden_sword"] < 1:
            if tracker.collected["log"] < 3:
                return self.chop_toward(state, priv)
            return self.craft_chain(state, want_tools=True, tracker=tracker) or self.chop_toward(state, priv)
        if state["hand"] != "wooden_sword":
            return "equip_sword"
        if self.committed or state["life"] < 8:
            return self.shelter(state, tracker, priv)
        if mem.ticks < NIGHT_START - 500:
            if state["dist"] > 12:
                return self.go_home(state, mem)
            return "sneak"
        return self.fight(state, priv)

    def cook(self, state, priv, tracker):
        """木头 -> 木镐 -> 生肉 -> 8 块圆石 -> 工作台旁合成熔炉 -> 放下 -> 烤肉。木板留一块当燃料。"""
        if state["wooden_pickaxe"] < 1:
            if tracker.collected["log"] < 4:
                return self.chop_toward(state, priv)
            return self.craft_chain(state, want_tools=True, tracker=tracker) or self.chop_toward(state, priv)
        if state["planks"] + state["log"] < 2 and state["cooked"] < 1:
            return self.chop_toward(state, priv)  # 留燃料
        # 往下挖石头之后人在竖井里出不来，所以先在地面上找肉；但最多找到 4000 刻，动物少的种子不至于整条链卡住
        if state["raw_meat"] < 1 and state["cooked"] < 1 and self.mem is not None and self.mem.ticks < 4000:
            return self.get_sword(state, priv, tracker) or self.hunt(state, priv)
        if state["furnace"] < 1 and not tracker.events.get("furnace_placed"):
            if state["cobblestone"] < 8:
                if state["hand"] != "wooden_pickaxe":
                    return "equip_pickaxe"
                reachable = [p for p in self._blocks(priv, ("stone",), state)
                             if -0.5 <= p[1] <= 3.6 and math.hypot(p[0], p[2]) < 4
                             and self._key(state, p) not in self.blacklist]
                if reachable:
                    return self.chop_toward(state, priv, kinds=("stone",))
                return "dig_down"  # 石头都在脚下：带着木镐往下挖，挖到石层后井壁就是可达的石头
            if state["table_near"] < 0.5:
                if state["crafting_table"] >= 1:
                    return "place_table"
                if state["planks"] >= 5:
                    return "craft_table"
                return "craft_planks" if state["log"] >= 1 else self.chop_toward(state, priv)
            return "craft_furnace"
        if state["furnace"] >= 1:
            return "place_furnace"
        if state["raw_meat"] < 1 and state["cooked"] < 1:
            return self.get_sword(state, priv, tracker) or self.hunt(state, priv)
        if state["furnace_near"] < 0.5:
            return self.go_to_furnace(state, priv)
        if state["planks"] < 1 and state["log"] >= 1:
            return "craft_planks"
        return "smelt_meat"

    def go_to_furnace(self, state, priv):
        """打猎跑远了：按记下的熔炉位置走回去。"""
        offset = state.get("furnace_offset")
        if not offset:
            return self.wander(state, priv)
        yaw = math.degrees(math.atan2(-offset[0], offset[2]))
        turn = self._turn_towards(state, yaw)
        if turn:
            return turn
        return self._go(state, priv)

    def coal_observation(self, state, priv, last_macro):
        """Compare the aimed ore voxel after an executed action. Item entities have no coal ID."""
        if self.ore_target is None or (priv or {}).get("grid") is None:
            return {}
        cell, tick, inventory = self.ore_target
        if last_macro not in ("dig_down", "chop") or not 0 < state["ticks"] - tick <= 48:
            return {}
        grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
        code = block_at(grid, state, cell)
        center = tuple(v + 0.5 for v in cell)
        drops = sum(e["name"] == "item" and math.dist(
            tuple(state[k] + e["d" + k] for k in ("x", "y", "z")), center) < 2.6
            for e in priv.get("entities", []))
        return dict(cell=cell, block_after=code, ore_removed=code == 1,
                    nearby_items=drops, coal_delta=int(state["coal"] - inventory))

    def mine_for_light(self, state, priv, tracker):
        """Pursue nearby ore through the tunnel face instead of repeatedly mining an empty shaft."""
        observed = self.coal_observation(state, priv, self.mem.last_macro)
        if observed.get("ore_removed") and not state["coal"]:
            self.ore_pickup = tuple(v + 0.5 for v in observed["cell"]) + (state["ticks"] + 144,)
        self.ore_target = None
        if state["coal"]:
            self.ore_pickup = None
        ores = self._blocks(priv, ("coal_ore",), state)
        for p in ores:
            self.coal_sites[self._key(state, p)] = state["ticks"]
        if state["torch"]:
            if self.torch_attempt:
                tick, stock = self.torch_attempt
                if (self.mem.last_macro == "place_torch" and 0 < state["ticks"] - tick <= 16
                        and state["torch"] >= stock):
                    self.torch_attempt = None
                    return "turn_right_big"
            self.torch_attempt = state["ticks"], state["torch"]
            return "place_torch"
        if state["wooden_pickaxe"] < 1:
            if tracker.collected["log"] < 3:
                return self.chop_toward(state, priv)
            return self.craft_chain(state, want_tools=True, tracker=tracker) or self.chop_toward(
                state, priv
            )
        if state["coal"] and state["stick"] and tracker.collected["cobblestone"]:
            return "craft_torch"
        if state["coal"] and not state["stick"]:
            if state["planks"] >= 2:
                return "craft_stick"
            return "craft_planks" if state["log"] else self.chop_toward(state, priv)
        if state["hand"] != "wooden_pickaxe":
            return "equip_pickaxe"
        if not priv or priv.get("grid") is None:
            return "dig_down"
        grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
        mineral = "coal_ore" if state["cobblestone"] else "stone"
        deposits = ores if mineral == "coal_ore" else self._blocks(priv, ("stone",), state)
        if mineral == "coal_ore" and not ores:
            for point in list(self.coal_sites):
                dx, dy, dz = (point[j] + 0.5 - state[k] for j, k in enumerate(("x", "y", "z")))
                if block_at(grid, state, point) is not None or state["ticks"] - self.coal_sites[point] >= 6000:
                    del self.coal_sites[point]
                elif dy <= 4 and state["ticks"] - self.coal_sites[point] < 6000:
                    deposits.append((dx, dy, dz))
        if self.ore_pickup and not state["coal"]:
            ox, oy, oz, until = self.ore_pickup
            drops = [
                e
                for e in priv["entities"]
                if e["name"] == "item"
                and math.dist(
                    (state["x"] + e["dx"], state["y"] + e["dy"], state["z"] + e["dz"]), (ox, oy, oz)
                )
                < 2.6
            ]
            if state["ticks"] < until and not drops and abs(oy - state["y"]) < 1.5:
                dx, dz = ox - state["x"], oz - state["z"]
                if 0.8 < math.hypot(dx, dz) <= 3.5 and not self._hazard_ahead(state, priv):
                    yaw, _, _ = target_angles(dx, 0, dz)
                    return self._turn_towards(state, yaw) or self._go(state, priv)
            if state["ticks"] < until and drops:
                target = min(drops, key=lambda e: e["dx"] ** 2 + e["dz"] ** 2 + e["dy"] ** 2)
                dx, dy, dz = (target[k] for k in ("dx", "dy", "dz"))
                yaw, _, dist = target_angles(dx, dy, dz)
                turn = self._turn_towards(state, yaw)
                if turn and dist > 0.5:
                    return turn
                ray = priv.get("ray") or {}
                if self.mem.last_macro in ("forward", "forward_jump") and state["stuck"] >= 2:
                    if ray.get("type") in ("stone", "dirt", "coal_ore") and ray["distance"] < 3:
                        return "chop"
                    if state["pitch"] < 25 and dy < 0.75:
                        return "look_down"
                return "forward_jump" if dy > 0.6 else "forward"
            if state["ticks"] >= until:
                self.ore_pickup = None
        x, y, z = (state[k] for k in ("x", "y", "z"))
        column = grid[:, 10, 10]
        can_descend = y > 18 and all(v not in (1, 7, 8) for v in column[:3])
        if state["ticks"] < self.mine_relief_until and can_descend:
            return "dig_down"
        if self.mine_heading is None:
            self.mine_heading = round(state["yaw"] / 90) * 90
        mark = self.mine_mark
        if not mark or math.dist(mark[:3], (x, y, z)) > 1.2:
            self.mine_mark = (x, y, z, state["ticks"])
        elif state["ticks"] - mark[3] >= 192:
            self.mine_heading = wrap(self.mine_heading + 90)
            self.mine_mark = (x, y, z, state["ticks"])
            # A diagonal edge can block movement while the centre ray sees only air.
            previous = self.last_mine_stall
            self.last_mine_stall = (x, y, z)
            repeated = previous is not None and math.dist(previous, (x, y, z)) < 1.5
            if repeated or not can_descend:
                # Hold an alternate heading long enough to open a new tunnel face.
                self.mine_bypass_until = state["ticks"] + 160
            elif can_descend:
                self.mine_relief_until = state["ticks"] + 144
                return "dig_down"
            return "back"
        if state["ticks"] < self.mine_bypass_until:
            yaw = self.mine_heading
        elif deposits:
            def mining_cost(p):
                cost = p[0] ** 2 + p[2] ** 2 + 1.5 * (p[1] - 1) ** 2
                if mineral == "coal_ore":
                    cx, cy, cz = self._key(state, p)
                    faces = ((1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1))
                    exposed = any(block_at(grid, state, (cx+i, cy+j, cz+k)) == 1 for i, j, k in faces)
                    if not exposed:
                        cost += 12
                return cost
            point = min(deposits, key=mining_cost)
            yaw, pitch, horiz = target_angles(*point)
            if horiz < 1.1 and point[1] < -0.8 and self._ground(priv) not in (1, 7, 8):
                return "dig_down"
            if horiz < 3.2 and abs(point[1] - 1) < 3.6:
                turn = self._turn_towards(state, yaw) if horiz > 0.45 else None
                aim = self._pitch_towards(state, pitch, 9)
                return turn or aim or "chop"
            # Excavate one face at a time instead of looking through a diagonal gap.
            if abs(point[0]) >= abs(point[2]):
                yaw = -90 if point[0] > 0 else 90
            else:
                yaw = 0 if point[2] > 0 else 180
        else:
            yaw = self.mine_heading
            # Inspect successive fresh layers until a vein enters the local grid.
            # Below this level continue with a horizontal tunnel.
            if can_descend and (not mark or state["ticks"] - mark[3] < 144):
                return "dig_down"
        turn = self._turn_towards(state, yaw)
        if turn:
            return turn
        angle = math.radians(yaw)
        dx = round(-math.sin(angle))
        dz = round(math.cos(angle))
        col = grid[:, 10 + dz, 10 + dx]
        if any(col[h] in (7, 8) for h in (2, 3, 4)) or all(col[h] == 1 for h in (0, 1, 2)):
            self.mine_heading = wrap(yaw + 90)
            return "turn_right_big"
        for h in (4, 3):
            if col[h] != 1:
                _, pitch, _ = target_angles(
                    math.floor(x) + dx + 0.5 - x, h - 3 + 0.5, math.floor(z) + dz + 0.5 - z
                )
                return self._pitch_towards(state, pitch, 9) or "chop"
        ray = priv.get("ray") or {}
        if state["stuck"] >= 2 and ray.get("hit") == "block" and ray["distance"] <= REACH:
            if ray["type"] in ("stone", "coal_ore", "dirt", "leaves"):
                return "chop"
        if abs(state["pitch"]) > 20:
            return "look_level"
        return "forward"

    # ------------------------------------------------------------ 任务入口
    def act(self, state, priv, mem, tracker):
        name = self.task.name
        self.mem = mem
        self.lower_wood_ground = self._safe_lower_wood_ground(state, priv)
        if name in ("hunt", "eat", "torch", "survive_day", "nightfall", "shelter") and (priv or {}).get("grid") is not None:
            grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
            if state["air"] < 290 or grid[3, 10, 10] == 7:
                return self.swim_to_shore(state, grid)
            self.swim_mark = None
        if state["air"] < 290 and name != "shelter":
            return self.go_home(state, mem)
        hungry = state["food"] < self.eat_below and state["meat"] >= 1
        if name == "explore":
            return self.wander(state, priv)
        if name == "wood":
            return self.chop_toward(state, priv)
        if name == "craft":
            if tracker.collected["log"] < 3 and state["planks"] < 6 and state["crafting_table"] < 1 \
                    and not tracker.events.get("table_placed"):
                return self.chop_toward(state, priv)
            return self.craft_chain(state, tracker=tracker) or self.chop_toward(state, priv)
        if name == "tools":
            return self.resupply_at_table(state, priv, tracker)
        if name in ("hunt", "eat") and state["wooden_sword"] < 1 and not state["meat"]:
            animals = [e for e in (priv or {}).get("entities", []) if e["name"] in ANIMALS]
            if animals:
                prey = min(animals, key=lambda e: math.hypot(e["dx"], e["dz"]))
                self.sighting = (state["x"] + prey["dx"], state["z"] + prey["dz"], state["ticks"])
        if name == "hunt":
            return self.get_sword(state, priv, tracker) or self.hunt(state, priv)
        if name == "eat":
            if state["meat"] >= 1 and state["food"] < 20:
                return self.eat(state)
            if state["meat"] >= 1:
                if state["hand"] not in MEAT_ITEMS:
                    return "equip_meat"
                return self.run_with_meat(state, priv)  # 满饥饿值吃不下：疾跑跳跃消耗饥饿值
            return self.get_sword(state, priv, tracker) or self.hunt(state, priv)
        if name == "shelter":
            return self.shelter(state, tracker, priv)
        if name == "homing":
            return self.homing(state, priv, tracker)
        if name == "combat":
            return self.combat(state, priv, mem, tracker)
        if name == "cook":
            return self.cook(state, priv, tracker)
        if name == "torch":
            action = self.mine_for_light(state, priv, tracker)
            if action in ("chop", "dig_down") and state["hand"] == "wooden_pickaxe":
                ray = (priv or {}).get("ray") or {}
                if ray.get("type") == "coal_ore" and (action == "chop" or state["pitch"] >= 77):
                    cell = aimed_block(state, priv)
                    if cell is not None:
                        self.ore_target = cell, state["ticks"], state["coal"]
            return action
        # nightfall / survive_day
        return self.survival_strategy(state, priv, mem, tracker, hungry)

    def survival_strategy(self, state, priv, mem, tracker, hungry):
        """nightfall / survive_day 两个任务里老师怎么安排这一天，返回宏动作名。

        可用的技能：chop_toward / craft_chain / hunt / eat / shelter / wander / go_home。
        有用的量：mem.ticks（当前刻）、state["dist"]（离出生点）、priv["nearest_log"/"nearest_animal"]、
        tracker.collected / tracker.events、self.committed（已经挖下去了）。
        """
        meal_threshold = 19 if mem.ticks >= 22600 else 17
        if state["meat"] and (
            state["food"] <= 12 or (state["food"] <= meal_threshold and state["meat"] >= 2)
        ):
            return self.eat(state)
        if mem.ticks >= self.shelter_tick or self.committed:
            return self.shelter(state, tracker, priv)
        if self.in_danger(state):
            ray = (priv or {}).get("ray") or {}
            if (
                state["air"] >= 290
                and ray.get("type") == "stone"
                and ray["distance"] < 2
                and state["wooden_pickaxe"]
            ):
                return "chop" if state["hand"] == "wooden_pickaxe" else "equip_pickaxe"
            return self.go_home(state, mem)
        if not state["wooden_sword"] or not state["wooden_pickaxe"]:
            placed = tracker.events.get("table_placed", 0)
            planks = (
                2 * int(not state["wooden_sword"])
                + 3 * int(not state["wooden_pickaxe"])
                + 4 * int(not placed and not state["crafting_table"])
            )
            sticks = int(not state["wooden_sword"]) + 2 * int(not state["wooden_pickaxe"])
            if state["stick"] < sticks:
                planks += 2
            if state["planks"] < planks:
                if state["log"] > 3:
                    return "craft_planks"
                return self.chop_toward(state, priv)
            if state["stick"] < sticks:
                return "craft_stick"
            if placed and not state["table_near"] and state["table_offset"]:
                yaw, _, _ = target_angles(*state["table_offset"])
                return self._turn_towards(state, yaw) or self._go(state, priv)
            # Keep the three reserved logs intact while using the existing recipes.
            step = self.craft_chain(dict(state, log=0), want_tools=True, tracker=tracker)
            return step or self.chop_toward(state, priv)
        herd_in_reach = any(e["name"] in ANIMALS for e in (priv or {}).get("entities", []))
        goal = 5 if mem.ticks >= 6000 or herd_in_reach else 2
        if state["meat"] < goal:
            return self.hunt(state, priv)
        if tracker.max_dist < 32:
            return self.sprint_jump(state, priv)
        return self.wander(state, priv)


class SupplementTeacher(Expert):
    def _go(self, state, priv=None):
        if state['stuck'] < 2:
            self.escape_calls = 0
            return super()._go(state, priv)
        # Observed stuck stays fixed during turn-only actions. Advance the existing
        # four-action escape cadence with public call history instead of freezing it.
        self.escape_calls = getattr(self,'escape_calls',0) + 1
        return super()._go(dict(state,stuck=state['stuck'] + self.escape_calls % 4),priv)

    def cook(self, state, priv, tracker):
        action = super().cook(state, priv, tracker)
        if action not in ('place_table', 'place_furnace') or not priv or priv.get('grid') is None:
            return action
        # Existing place macros aim50deg. Clear only an adjacent mineable obstruction
        # when the prospective placed voxel intersects the actual player body.
        from mc_rl.privileged import CODE_NAMES
        grid = np.asarray(priv['grid']).reshape(9, 21, 21)
        previous = None
        for cell, distance in sight_cells(state, state['yaw'], 50.0):
            code = block_at(grid, state, cell)
            if code == 1:
                previous = cell
                continue
            if previous is None or CODE_NAMES.get(code) not in ('stone','dirt','sand','gravel'):
                return action
            body = ((state['x']-.3,state['x']+.3),(state['y'],state['y']+1.8),(state['z']-.3,state['z']+.3))
            overlaps = all(c < hi and c+1 > lo for c,(lo,hi) in zip(previous,body))
            own_column = cell[0] == math.floor(state['x']) and cell[2] == math.floor(state['z'])
            if not overlaps or (own_column and cell[1] < math.floor(state['y'])):
                return action
            if state['hand'] != 'wooden_pickaxe':
                return 'equip_pickaxe' if state['wooden_pickaxe'] >= 1 else action
            return self._pitch_towards(state,50.0,tolerance=5) or 'chop'
        return action

    def __init__(self, seed=0):
        super().__init__(seed)
        self.try_cooked = True
        self.preferred_animal = {
            720114:'Cow',720115:None,720116:None,720117:'Chicken',
            720119:'Rabbit',720120:'Pig',720121:'Sheep',720122:'Chicken',
        }.get(seed)

    def in_danger(self, state):
        # Spawn-relative altitude alone is not a hazard; terrain routing checks actual footing.
        return state['air'] < 290

    def reset(self, task):
        super().reset(task)
        self.intent = None
        self.escape_calls = 0
        self.hunt_started = None
        self.search_steps = 0
        self.cool_until = 0
        self.outcomes = []
        self.cook_started = None
        self.cook_prep_done = False
        self.preferred_filter_initialized = False

    def label(self, action, skill, phase, basis, eligibility='teacher_only'):
        self.intent = dict(skill_id=skill, phase_id=phase, basis=basis,
                           eligibility=eligibility, setup=False,
                           visual_target_verified=False)
        return action

    def hunt(self, state, priv):
        tick = self.mem.ticks
        if self.hunt_started is None:
            self.hunt_started = tick
            self.search_steps = 0
            self.outcomes.append(dict(event='hunt_start', tick=tick, food=state['food'],
                                     meat=sum(state[k] for k in MEAT_ITEMS), weapon=state['hand']))
        if tick - self.hunt_started >= 640:
            self.outcomes.append(dict(event='hunt_timeout', tick=tick))
            self.hunt_started = None
            self.cool_until = tick + 80
            return self.label('turn_right_big', 'navigation', 'search', 'public_hunt_timeout', 'candidate')
        # The initial scan is independent of hidden animal positions, including when one is nearby.
        if self.search_steps < 4:
            action = ('look_level', 'turn_right_big', 'turn_right_big', 'look_level')[self.search_steps]
            self.search_steps += 1
            return self.label(action, 'hunting', 'find', 'fixed_scan_public_history', 'candidate')
        if self.preferred_animal:
            # A predeclared species target stays fixed even when another animal is nearer.
            # Otherwise hunt-task termination on an unrelated cow would exhaust the rabbit/sheep slot.
            if not getattr(self,'preferred_filter_initialized',False):
                self.sighting=None
                self.preferred_filter_initialized=True
            meat=dict(zip(ANIMALS,MEAT_DROPS))[self.preferred_animal]
            priv=dict(priv or {},entities=[e for e in (priv or {}).get('entities',[])
                if (e['name'] not in ANIMALS or e['name']==self.preferred_animal)
                and (e['name'] not in MEAT_DROPS or e['name']==meat)])
        action = super().hunt(state, priv)
        entities = (priv or {}).get('entities', [])
        drops = [e for e in entities if e['name'] in MEAT_DROPS]
        animals = [e for e in entities if e['name'] in ANIMALS]
        if action == 'attack' and animals:
            target=min(animals,key=lambda e:math.hypot(e['dx'],e['dz']))
            ray=(priv or {}).get('ray') or {}
            if target['name'] in ('Chicken','Rabbit') and not (
                    ray.get('hit')=='entity' and ray.get('type')==target['name'] and ray.get('distance',100)<=3.2):
                # Small prey needs a narrower vertical aim than the old cow/pig tolerance.
                center=.35 if target['name']=='Chicken' else .25
                yaw,pitch,horiz=target_angles(target['dx'],target['dy']+center,target['dz'])
                action=self._turn_towards(state,yaw) or self._pitch_towards(state,pitch,tolerance=7.5)
                if action is None:
                    # A discrete15-degree camera can still miss; change viewing distance instead of swinging forever.
                    action='forward' if horiz>1.3 else 'back'
        if action == 'attack': phase = 'strike'
        elif drops: phase = 'pickup'
        elif animals: phase = 'track' if action.startswith(('turn_', 'look_')) else 'approach'
        else: phase = 'find'
        # This is teacher intent, NOT proof that prey is visible in the POV.
        return self.label(action, 'hunting', phase, 'teacher_entities_ray_or_grid')

    def act(self, state, priv, mem, tracker):
        self.mem = mem
        self.intent = None
        self.escape_calls = 0
        self.outcomes = []
        if self.hunt_started is not None and state['meat'] > 0:
            self.outcomes.append(dict(event='hunt_has_meat', tick=mem.ticks))
            self.hunt_started = None
        if state['air'] < 290:
            if self.hunt_started is not None:
                self.outcomes.append(dict(event='hunt_preempted_air_or_depth', tick=mem.ticks))
                self.hunt_started = None
            return self.label(self.swim_to_shore(state, np.asarray(priv['grid']).reshape(9,21,21)) if priv and priv.get('grid') is not None else self.go_home(state, mem), 'recovery',
                              'restore_air',
                              'teacher_grid_shore_recovery')
        # Generic 'mob' also encodes XPOrb; it is not proof of a hostile, even after fall damage.
        # Preserve named-hostile priority; raw generic entities remain in diagnostic evidence.
        enemies = [e for e in (priv or {}).get('entities', [])
                   if e['name'] in HOSTILES and e['name'] != 'mob'
                   and math.hypot(e['dx'], e['dz']) < 6]
        if enemies:
            target = min(enemies, key=lambda e: math.hypot(e['dx'], e['dz']))
            yaw = math.degrees(math.atan2(target['dx'], -target['dz']))
            if self.hunt_started is not None:
                self.outcomes.append(dict(event='hunt_preempted_threat', tick=mem.ticks))
                self.hunt_started = None
            return self.label(self._turn_towards(state, yaw) or self.sprint_jump(state, priv),
                              'combat', 'retreat', 'teacher_hostile_position')
        if (self.try_cooked and state['raw_meat'] > 0 and state['cooked'] == 0
                and 5 < state['food'] < 20 and state['life'] >= 10 and not self.committed):
            if self.cook_started is None:self.cook_started = mem.ticks
            if mem.ticks-self.cook_started < (4800 if state['wooden_pickaxe'] else 1200):
                action = self.cook(state, priv, tracker)
                return self.label(action, 'crafting', 'make_supplies', 'teacher_cooking_resources')
        if state['meat'] > 0 and state['food'] < 20:
            # Auto-selected meat can persist through full-food running. Use explicit equip after hunger occurs.
            # Record a legal explicit equip_meat next; the temporary tool selection is setup-only.
            if (mem.last_macro != 'equip_meat' and state['hand'] in MEAT_ITEMS
                    and state['food'] > 5 and state['life'] >= 8):
                switch='equip_sword' if state['wooden_sword'] else 'equip_pickaxe' if state['wooden_pickaxe'] else None
                if switch:
                    action=self.label(switch,'food','prepare','standard_auto_selected_cooked_output_prepare_explicit_equip','diagnostic')
                    self.intent['setup']=True
                    return action
            action = self.eat(state)
            return self.label(action, 'food', 'equip' if action == 'equip_meat' else 'consume',
                              'standard_hand_species_inventory_food', 'candidate')
        if self.committed or (mem.ticks >= 13000 and not (state['food'] <= 15 and state['meat'] == 0)):
            action = self.shelter(state, tracker, priv)
            phase = 'dig' if action == 'dig_down' else 'seal' if action == 'seal_above' else 'site'
            return self.label(action, 'shelter', phase, 'teacher_ground_public_shaft_history')
        if (self.try_cooked and not self.cook_prep_done and state['food']>15
                and (mem.ticks<2000 or (mem.ticks<3200 and tracker.collected.get('log',0)>=4
                    and (state['log']>=1 or state['planks']>=2 or state['crafting_table']>=1)))):
            # Gather/craft legally before leaving the first table; stop preparing at the bounded tick or hunger trigger.
            prep=None
            if tracker.collected.get('log',0)<4:
                prep=self.chop_toward(state,priv)
            elif state['wooden_sword']<1 or state['wooden_pickaxe']<1:
                prep=self.resupply_at_table(state,priv,tracker)
            elif state['crafting_table']<1:
                prep=('craft_planks' if state['log'] else self.chop_toward(state,priv)) if state['planks']<5 else 'craft_table'
            elif state['planks']+4*state['log']<2:
                prep=self.chop_toward(state,priv)
            else:
                self.cook_prep_done=True
            if prep is not None:
                phases=dict(craft_planks='process_materials',craft_stick='process_materials',craft_table='make_table',
                            place_table='place_table',craft_pickaxe='make_tools',craft_sword='make_tools')
                return self.label(prep,'crafting' if prep in phases else 'gathering',
                    phases.get(prep,'harvest' if prep=='chop' else 'locate'),'teacher_resource_geometry_bounded_cooking_preparation')
        if state['wooden_sword'] < 1 and state['food'] > 15 and mem.ticks < 1600:
            action = self.get_sword(state, priv, tracker)
            phases = dict(craft_planks='process_materials', craft_stick='process_materials',
                          craft_table='make_table', place_table='place_table',
                          craft_pickaxe='make_tools', craft_sword='make_tools')
            return self.label(action, 'crafting' if action in phases else 'gathering',
                              phases.get(action, 'harvest' if action=='chop' else 'locate'),
                              'teacher_resource_geometry')
        wants_hunt = self.task.name == 'hunt' or (self.task.name == 'eat' and state['meat'] == 0)
        wants_hunt = wants_hunt or (self.task.name == 'survive_day' and state['food'] <= 15 and state['meat'] == 0)
        if wants_hunt and mem.ticks >= self.cool_until:
            return self.hunt(state, priv)
        # Use existing legal recovery/obstacle handling while consuming food naturally.
        return self.label(self.run_with_meat(state, priv), 'navigation', 'search',
                          'teacher_connected_ground_running_strip_standard_food')
