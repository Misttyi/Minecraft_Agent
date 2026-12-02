"""模仿学习的老师：看特权观测（方块网格、实体、准星）的脚本专家。

输出宏动作名字。学生策略只拿标准观测去模仿它，所以评测时不需要特权信息。
没有特权观测时退化成盲走 + 时钟循环。
"""

import math
from collections import defaultdict, deque

import numpy as np

from mc_rl.features import MEAT_ITEMS

EYE = 1.62
REACH = 4.0
NIGHT_START = 13000


def wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


def timber_sector_features(image):
    red, green, blue = image.astype(np.float32).transpose(2,0,1)
    foliage = (green > red*1.03) & (green > blue*1.22)
    channels = (foliage & (green<85),foliage & (green>=85),blue>1.12*green,
                (red>1.12*green)&(green>1.13*blue),green/255,np.abs(np.diff(green,axis=1))/64)
    return np.array([channel[lo:lo+5].mean() for lo in range(9,44,5) for channel in channels])


def target_angles(dx, dy, dz):
    """MC 约定：yaw 0 朝 +z，yaw 90 朝 -x；pitch 正值向下看。"""
    yaw = math.degrees(math.atan2(-dx, dz))
    horiz = math.hypot(dx, dz)
    pitch = math.degrees(math.atan2(EYE - dy, max(horiz, 1e-3)))
    return yaw, pitch, horiz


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
        self.last_animal = None
        self.hunt_detour = 0
        self.trail = defaultdict(int)
        self.travel_heading = None
        self.previous_cell = None
        self.patrol_endpoints = None
        self.patrol_goal = 0
        self.patrol_progress = None
        self.route_waypoint = None
        self.search_heading = None
        self.search_checkpoint = None
        self.search_cells = {}
        self.search_bad_headings = {}
        self.scan = []
        self.next_scan = 0
        self.active_goal = None
        self.herd = {}
        self.prey_lock = None
        self.wood_approach = None
        self.shore = None
        self.known_trees = {}
        self.cut_block = None

    def swim_ashore(self,state,priv):
        """Aim at a visible bank and keep jumping to regain air."""
        raw = (priv or {}).get("grid")
        if raw is None:
            return self.go_home(state,self.mem)
        grid = np.asarray(raw).reshape(9,21,21)
        ground = ~np.isin(grid[:-2], (1,7,8))
        standing = ground & (grid[1:-1] == 1) & (grid[2:] == 1)
        h,k,i = np.nonzero(standing)
        if len(i):
            # Prefer nearby low banks; avoid repeatedly steering to an overhang.
            scores = (i-10)**2 + (k-10)**2 + 8*(h-2)**2
            best = int(np.argmin(scores))
            self.shore = math.floor(state["x"])+i[best]-9.5, math.floor(state["z"])+k[best]-9.5
        if state["air"] < 220:
            return "forward_jump"
        if self.shore:
            yaw = math.degrees(math.atan2(state["x"]-self.shore[0],self.shore[1]-state["z"]))
            return self._turn_towards(state,yaw) or "forward_jump"
        return "forward_jump"

    def travel_to(self, state, priv, goal, purpose):
        """Reuse local waypoints only while approaching the same destination."""
        if (self.active_goal is None or self.active_goal[0] != purpose or
                math.dist(self.active_goal[1], goal) > 3):
            self.route_waypoint = None
            self.active_goal = purpose, goal
        return self.land_route(state, priv, goal, sprint=True)

    def terrain_search(self, state, priv, timber):
        """Search fresh terrain, retaining a heading until the ground proves impassable."""
        frame = (priv or {}).get("teacher_view")
        x, z, tick = state["x"], state["z"], state["ticks"]
        cell = math.floor(x/12), math.floor(z/12)
        self.search_cells[cell] = tick
        if self.search_heading is None:
            self.search_heading = state["yaw"]
        if self.search_checkpoint is None:
            self.search_checkpoint = x, z, tick
        px, pz, start = self.search_checkpoint
        if tick - start >= 128:
            if math.hypot(x-px,z-pz) < 4:
                self.search_bad_headings[round(self.search_heading/30)%12] = tick
                self.search_heading = wrap(self.search_heading + 105)
                self.next_scan = min(self.next_scan, tick)
                self.route_waypoint = None
            self.search_checkpoint = x,z,tick
        if frame is not None and tick >= self.next_scan:
            if abs(state["pitch"]) > 8:
                return "look_level"
            red, green, blue = frame.astype(np.float32).transpose(2,0,1)
            grass = (green > 1.03*red) & (green > 1.22*blue) & (green < 160)
            water = (blue > 1.32*green) & (blue > 1.4*red)
            # High foliage silhouettes lead to timber. Open grass and animal colours
            # are search cues only; pursuit always requires a real entity observation.
            for offset, left in ((-20,4),(0,22),(20,40)):
                columns = slice(left,left+20)
                foliage = grass[13:32,columns].mean()
                ground = grass[33:48,columns].mean()
                wet = water[33:48,columns].mean()
                pink = ((red > 120) & (red > 1.45*green) & (blue > 0.8*green))[23:39,columns]
                angle = state["yaw"] + offset
                heading = math.radians(angle)
                cx = math.floor((x-30*math.sin(heading))/12)
                cz = math.floor((z+30*math.cos(heading))/12)
                visited = tick - self.search_cells.get((cx,cz),-10000) < 1200
                blocked = tick - self.search_bad_headings.get(round(angle/30)%12,-10000) < 360
                score = (4*foliage if timber else ground - foliage + min(0.7,8*pink.mean()))
                if timber and "timber_weights" in priv:
                    evidence = timber_sector_features(frame[:,columns]) @ priv["timber_weights"]
                    score = foliage + float(np.clip(evidence,-3,3))
                score += 0.6*math.cos(math.radians(angle-self.search_heading)) - 2*wet - 2*visited - 2*blocked
                self.scan.append((score,angle))
            if len(self.scan) < 18:
                return "turn_right_big"
            self.search_heading = max(self.scan, key=lambda pair:pair[0])[1]
            self.scan.clear()
            self.next_scan = tick + (440 if timber else 640)
        yaw = math.radians(self.search_heading)
        target = x-30*math.sin(yaw),state["y"],z+30*math.cos(yaw)
        grid = (priv or {}).get("grid")
        if grid is None:
            return self.wander(state,priv)
        terrain = np.asarray(grid).reshape(9,21,21)
        if state["air"] < 300 or 7 in terrain[2:4,10,10]:
            return self._turn_towards(state,self.search_heading) or "forward_jump"
        # Use the full sprint window on a clear strip instead of alternating between
        # one-cell waypoints. Check support and body/head clearance at each column.
        height = next((h for h in (3,2,1,4) if terrain[h-1,10,10] not in (1,7,8)), 3)
        for step in range(1,8):
            i = 10+math.floor(x-step*math.sin(yaw))-math.floor(x)
            j = 10+math.floor(z+step*math.cos(yaw))-math.floor(z)
            height = next((h for h in (height,height+1,height-1) if 1<=h<=7 and
                           terrain[h-1,j,i] not in (1,7,8) and terrain[h,j,i]==terrain[h+1,j,i]==1),None)
            if height is None:
                break
        else:
            return self._turn_towards(state,self.search_heading) or "sprint_jump"
        return self.travel_to(state,priv,target,"search") or self.wander(state,priv)

    def food_patrol(self, state, priv):
        """Sprint on a surveyed dry strip and turn back before its boundary."""
        from mc_rl.privileged import GRID_CELLS

        raw = (priv or {}).get("grid")
        if raw is None or len(raw) != GRID_CELLS:
            return None
        grid = np.asarray(raw).reshape(9, 21, 21)
        x, z, ticks = state["x"], state["z"], state["ticks"]
        if self.patrol_endpoints:
            gx, gz = self.patrol_endpoints[self.patrol_goal]
            distance = math.hypot(gx-x, gz-z)
            best, last = self.patrol_progress
            if distance < best - 0.6:
                self.patrol_progress = distance, ticks
            if distance < 2.2:
                # Extend the proven strip on level ground. Long straights avoid
                # spending three camera actions on every short return trip.
                other_x, other_z = self.patrol_endpoints[1-self.patrol_goal]
                dx = int(np.sign(gx-other_x))
                dz = int(np.sign(gz-other_z))
                floor = next((h for h in (2,1,0) if grid[h,10,10] not in (1,7,8)),None)
                if floor is not None and math.hypot(gx-other_x,gz-other_z) < 64:
                    advance = 0
                    for n in range(1,10):
                        i,j = 10+dx*n,10+dz*n
                        if grid[floor,j,i] in (1,7,8) or not (grid[floor+1:floor+4,j,i]==1).all():
                            break
                        advance = n
                    if advance >= 6:
                        endpoints = list(self.patrol_endpoints)
                        endpoints[self.patrol_goal] = gx+dx*(advance-2),gz+dz*(advance-2)
                        self.patrol_endpoints = tuple(endpoints)
                        self.patrol_progress = float("inf"), ticks
                        return self.food_patrol(state,priv)
                self.patrol_goal = 1-self.patrol_goal
                gx, gz = self.patrol_endpoints[self.patrol_goal]
                self.patrol_progress = math.hypot(gx-x, gz-z), ticks
            elif ticks-last > 120:
                self.patrol_endpoints = None
            if self.patrol_endpoints:
                yaw = math.degrees(math.atan2(x-gx, gz-z))
                return self._turn_towards(state, yaw) or "sprint_jump"
        # Find the longest continuous level strip, including both directions.
        floor_y = next((y for y in (2,1,0) if grid[y,10,10] not in (1,7,8)), None)
        if floor_y is None:
            return None
        support = grid[floor_y]
        clear = ~np.isin(support, (1,7,8)) & (grid[floor_y+1:floor_y+4] == 1).all(axis=0)
        if not clear[10,10]:
            return None
        best_span = 0
        for dx, dz in ((1,0),(0,1)):
            lo, hi = 0, 0
            while lo > -9 and clear[10+dz*(lo-1),10+dx*(lo-1)]:
                lo -= 1
            while hi < 9 and clear[10+dz*(hi+1),10+dx*(hi+1)]:
                hi += 1
            if hi-lo >= 9 and hi-lo > best_span:
                best_span = hi-lo
                self.patrol_endpoints = tuple((math.floor(x)+0.5+dx*a, math.floor(z)+0.5+dz*a)
                                              for a in (lo,hi))
                self.patrol_goal = int(hi > -lo)
        if self.patrol_endpoints:
            self.patrol_progress = float("inf"), ticks
            return self.food_patrol(state, priv)
        return None

    def land_route(self, state, priv, target=None, sprint=False):
        """Choose a reachable local waypoint using the teacher's terrain grid."""
        from mc_rl.privileged import GRID_CELLS

        raw = (priv or {}).get("grid")
        if raw is None or len(raw) != GRID_CELLS:
            return None
        grid = np.asarray(raw).reshape(9, 21, 21)
        solid = (grid != 1) & (grid != 7) & (grid != 8)
        stand = np.zeros_like(solid)
        stand[1:-1] = solid[:-2] & (grid[1:-1] == 1) & (grid[2:] == 1)
        x, z = state["x"], state["z"]
        ox, oz = math.floor(x), math.floor(z)
        if self.route_waypoint:
            wx, wz, until, action = self.route_waypoint
            if until > state["ticks"] and math.hypot(wx-x, wz-z) > 1.25:
                yaw = math.degrees(math.atan2(x-wx, wz-z))
                return self._turn_towards(state, yaw) or action
            self.route_waypoint = None
        cell = (ox // 3, oz // 3)
        if cell != self.previous_cell:
            self.trail[cell] += 1
            self.previous_cell = cell
        if self.travel_heading is None:
            self.travel_heading = math.radians(state["yaw"])
        # While airborne, the supporting block may be one or two cells lower.
        start_y = next((y for y in (3, 2, 1, 4) if stand[y, 10, 10]), 3)
        start = (10, start_y, 10)
        queue = deque([start])
        parents = {start: None}
        best, best_score = start, -float("inf")
        while queue:
            node = queue.popleft()
            i, y, k = node
            wx, wz = ox+i-10+0.5, oz+k-10+0.5
            if target:
                score = -math.hypot(wx-target[0], wz-target[2]) - 0.35*abs(math.floor(state["y"])+y-3-target[1])
            else:
                along = -(wx-x)*math.sin(self.travel_heading)+(wz-z)*math.cos(self.travel_heading)
                score = math.hypot(wx-x, wz-z) + 0.5*along - 4*self.trail.get((math.floor(wx/3),math.floor(wz/3)),0)
            if score > best_score:
                best, best_score = node, score
            for di, dk in ((1,0),(-1,0),(0,1),(0,-1)):
                a, c = i+di, k+dk
                if not (0 <= a < 21 and 0 <= c < 21):
                    continue
                for h in (y, y+1, y-1, y-2):
                    if 1 <= h <= 7 and stand[h,c,a]:
                        nxt = (a,h,c)
                        if nxt not in parents and (h <= y or grid[y+2,k,i] == 1):
                            parents[nxt] = node
                            queue.append(nxt)
                        break
        if best == start:
            return None
        path = []
        while best != start:
            path.append(best)
            best = parents[best]
        path.reverse()
        # Skip intermediate corners only if the diagonal has ground and headroom.
        first = path[0]
        ahead = first
        for nxt in path[1:8]:
            di, dk = nxt[0]-10, nxt[2]-10
            samples = max(abs(di),abs(dk)) * 2
            if not samples or nxt[1] != start_y or any(
                not stand[start_y, 10+round(dk*t/samples), 10+round(di*t/samples)]
                for t in range(1,samples+1)
            ):
                break
            ahead = nxt
        dx, dz = ox+ahead[0]-9.5-x, oz+ahead[2]-9.5-z
        yaw = math.degrees(math.atan2(-dx, dz))
        turn = self._turn_towards(state, yaw)
        action = "forward_jump" if first[1] > start_y or state["stuck"] >= 2 else "forward"
        if sprint and math.hypot(dx,dz) >= 4:
            action = "sprint_jump"
        if math.hypot(dx,dz) > 2:
            self.route_waypoint = x+dx, z+dz, state["ticks"]+72, action
        return turn or action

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

    def sprint_jump(self, state, priv):
        if self.in_danger(state) or self._hazard_ahead(state, priv):
            return self.go_home(state, self.mem) if self.in_danger(state) else "turn_right_big"
        if abs(state["pitch"]) > 20:
            return "look_level"
        return "sprint_jump"

    def in_danger(self, state):
        return state["air"] < 290 or state["dy"] < -8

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
        return (round(state["x"] + point[0]), round(state["y"] + point[1]), round(state["z"] + point[2]))

    def chop_toward(self, state, priv, kinds=("log",)):
        """走到最近的可达目标方块前，对准并砍。没有进展的目标拉黑，被挡住就砍掉挡路的方块。"""
        ray = (priv or {}).get("ray")
        foraging = self.task.name in ("wood","tools","hunt","eat") and (priv or {}).get("grid") is not None and kinds == ("log",)
        if foraging:
            logs = priv.get("logs") or []
            visible = {tuple(math.floor(state[k]+v)+0.5 for k,v in zip(("x","y","z"),p)) for p in logs}
            self.known_trees.update((point,state["ticks"]) for point in visible)
            if self.cut_block:
                point,before,tick = self.cut_block
                dx,dz = point[0]-state["x"],point[2]-state["z"]
                if (point not in visible and state["log"] <= before and state["ticks"]-tick <= 112
                    and 1.15 < math.hypot(dx,dz) < 5 and not self._hazard_ahead(state,priv)):
                    turn = self._turn_towards(state,math.degrees(math.atan2(-dx,dz)))
                    return turn or ("forward_jump" if state["stuck"] >= 3 else "forward")
                self.cut_block = None
            if ray and ray["type"]=="log" and ray["distance"]<=REACH and visible:
                yaw,pitch = math.radians(state["yaw"]),math.radians(state["pitch"])
                reach = ray["distance"]+0.25
                hit = (state["x"]-reach*math.sin(yaw)*math.cos(pitch),state["y"]+EYE-reach*math.sin(pitch),
                       state["z"]+reach*math.cos(yaw)*math.cos(pitch))
                point = min(visible,key=lambda p: math.dist(p,hit))
                if math.dist(point,hit)<1.2:
                    self.cut_block = point,state["log"],state["ticks"]
        gained = state["log"] + state["cobblestone"] + state["coal"]
        if gained > self.last_gain:
            self.attempts.clear()
            self.chops = 0
            self.no_progress = 0
        self.last_gain = gained
        if ray and ray["hit"] == "block" and ray["type"] in kinds and ray["distance"] <= REACH:
            self.chops += 1
            if self.chops % 5 == 0 and ray["distance"] > 2:
                return "forward"  # 接近掉落物，下一步按库存变化确认是否捡起
            if self.chops > 10 and self.target is not None:
                self.blacklist.add(self.target)
                self.target = None
                self.chops = 0
                return "turn_right_big"
            return "chop"
        points = (priv or {}).get("logs") if kinds == ("log",) else self._blocks(priv, kinds)
        reachable = [p for p in (points or []) if -0.5 <= p[1] <= 3.6 and self._key(state, p) not in self.blacklist]
        if not reachable:
            if foraging:
                # A trunk above or below the current felling range still pinpoints
                # a tree on a slope. Walk to its elevation before resuming the scan.
                slopes = [p for p in points or [] if self._key(state,p) not in self.blacklist]
                if slopes:
                    point = min(slopes,key=lambda p:math.hypot(p[0],p[2])+abs(p[1]))
                    goal = tuple(state[k]+v for k,v in zip(("x","y","z"),point))
                    key = self._key(state,point)
                    if self.wood_approach is None or self.wood_approach[0] != key:
                        self.wood_approach = key,state["ticks"]
                    if state["ticks"]-self.wood_approach[1] < 176:
                        move = self.travel_to(state,priv,goal,"sloping tree")
                        if move:
                            return move
                    self.blacklist.add(key)
                remembered = [point for point,seen in self.known_trees.items()
                              if 7<math.hypot(point[0]-state["x"],point[2]-state["z"])<50
                              and 0<state["ticks"]-seen<700]
                if remembered:
                    point = min(remembered,key=lambda p:math.hypot(p[0]-state["x"],p[2]-state["z"]))
                    move = self.travel_to(state,priv,point,"known tree")
                    if move:
                        return move
                return self.terrain_search(state,priv,timber=True)
            return self.wander(state, priv)
        best = min(reachable, key=lambda p: math.hypot(p[0], p[2]) + 0.6 * abs(p[1] - 1.0))
        key = self._key(state, best)
        if foraging and math.hypot(best[0],best[2]) > 3.5:
            if self.wood_approach is None or self.wood_approach[0] != key:
                self.wood_approach = key,state["ticks"]
            if state["ticks"] - self.wood_approach[1] > 264:
                self.blacklist.add(key)
                self.wood_approach = None
            else:
                goal = state["x"]+best[0],state["y"]+best[1],state["z"]+best[2]
                move = self.travel_to(state,priv,goal,"wood")
                if move:
                    return move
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
        if math.hypot(horiz, best[1] - EYE) > REACH - 0.5:
            if abs(state["pitch"]) > 25:
                return "look_level"
            if state["stuck"] >= 2:
                if ray and ray["hit"] == "block" and ray["type"] == "leaves" and ray["distance"] <= 2.0:
                    return "chop"  # 树叶、泥土挡路：砍开
                return "forward_jump"
            if self._hazard_ahead(state, priv):
                self.blacklist.add(key)
                self.target = None
                return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
            return "forward"
        look = self._pitch_towards(state, pitch)
        if look:
            return look
        self.chops += 1
        if ray and ray["hit"] == "block" and ray["type"] == "leaves":
            return "chop"
        if priv and priv.get("grid") is not None:
            # 方块在网格中但准星没有命中；调整位置再瞄准，避免反复空砍。
            return "forward_jump" if state["stuck"] >= 2 else "forward"
        return "forward" if self.chops % 5 == 4 else "chop"

    def _blocks(self, priv, kinds):
        from mc_rl.privileged import CODE_NAMES, GRID_MIN, GRID_SHAPE

        grid = (priv or {}).get("grid")
        if grid is None:
            return []
        codes = [code for code, name in CODE_NAMES.items() if name in kinds]
        out = []
        for flat in np.nonzero(np.isin(grid, codes))[0]:
            flat = int(flat)
            x = flat % GRID_SHAPE[0]
            z = (flat // GRID_SHAPE[0]) % GRID_SHAPE[2]
            y = flat // (GRID_SHAPE[0] * GRID_SHAPE[2])
            off = (priv or {}).get("grid_offset", (0.0, 0.0, 0.0))
            out.append((x + GRID_MIN[0] + 0.5 + off[0], y + GRID_MIN[1] + 0.5 + off[1], z + GRID_MIN[2] + 0.5 + off[2]))
        return out

    def get_sword(self, state, priv, tracker):
        """打猎前先做木剑：徒手一下只掉 1 点血，被打的动物还会被击退、逃跑；木剑约 4 点，3 下就够。"""
        if state["wooden_sword"] >= 1:
            return None
        logs_needed = 2 if self.task.name in ("hunt", "eat") else 3
        if tracker.collected["log"] < logs_needed and state["planks"] < 6:
            return self.chop_toward(state, priv)
        return self.craft_chain(state, want_tools=True, tracker=tracker) or self.chop_toward(state, priv)

    def hunt(self, state, priv):
        if state["wooden_sword"] >= 1 and state["hand"] != "wooden_sword":
            return "equip_sword"
        entities = (priv or {}).get("entities") or []
        drops = [e for e in entities if e["name"] in ("beef", "porkchop")]
        animals = [e for e in entities if e["name"] in ("Cow", "Pig")]
        ray = (priv or {}).get("ray")
        if not drops and ray and ray["hit"] == "entity" and ray["type"] in ("Cow", "Pig") and ray["distance"] <= 3.2:
            self.hunt_detour = 0
            return "attack"
        if self.task.name in ("hunt", "eat") and (priv or {}).get("grid") is not None:
            visible = drops or animals
            if visible:
                def pursuit_cost(e):
                    distance = math.hypot(e["dx"],e["dz"]) + abs(e["dy"])
                    if self.prey_lock and not drops:
                        px,pz = self.prey_lock
                        distance += min(6,math.hypot(state["x"]+e["dx"]-px,state["z"]+e["dz"]-pz))
                    return distance
                entity = min(visible, key=pursuit_cost)
                self.prey_lock = state["x"]+entity["dx"],state["z"]+entity["dz"]
                if not drops:
                    animals = [entity]
                if math.hypot(entity["dx"], entity["dz"]) > 3 or drops:
                    goal = (state["x"]+entity["dx"], state["y"]+entity["dy"], state["z"]+entity["dz"])
                    move = self.travel_to(state, priv, goal, "drop" if drops else "prey")
                    if move:
                        return move
            else:
                # Animals seen while gathering wood can be well outside the sensor
                # window by the time the sword is equipped. Return to that sighting.
                for point, seen in sorted(self.herd.items(), key=lambda entry: (
                        math.hypot(entry[0][0]-state["x"],entry[0][2]-state["z"]) +
                        (state["ticks"]-entry[1])*0.008)):
                    if state["ticks"]-seen > 4800 or math.hypot(point[0]-state["x"],point[2]-state["z"]) < 7:
                        del self.herd[point]
                        continue
                    move = self.travel_to(state,priv,point,"sighting")
                    if move:
                        return move
                    break
                return self.terrain_search(state,priv,timber=False)
        if self.hunt_detour:
            self.hunt_detour -= 1
            if self._hazard_ahead(state, priv):
                return "turn_right_big"
            return "forward_jump"
        targets = drops or animals
        if not targets:
            if self.last_animal is not None:
                x, z, tick = self.last_animal
                dx, dz = x - state["x"], z - state["z"]
                if state["ticks"] - tick < 1600 and math.hypot(dx, dz) > 3 and not self._hazard_ahead(state, priv):
                    turn = self._turn_towards(state, math.degrees(math.atan2(-dx, dz)))
                    return turn or self._go(state, priv)
                self.last_animal = None
            return self.wander(state, priv)
        target = min(targets, key=lambda e: math.hypot(e["dx"], e["dz"]))
        yaw, pitch, horiz = target_angles(target["dx"], target["dy"] + 0.6, target["dz"])
        turn = self._turn_towards(state, yaw)
        if turn:
            return turn
        if target in drops or horiz > 2.2:
            if abs(state["pitch"]) > 30:
                return "look_level"
            if self._hazard_ahead(state, priv) and horiz > 3:
                self.hunt_detour = 3
                return "turn_right_big" if self.turn_dir > 0 else "turn_left_big"
            if state["stuck"] >= 4 and self.mem.last_macro == "forward_jump":
                self.hunt_detour = 3
                return "turn_right_big"
            if horiz > 4 and self.task.name == "eat" and state["stuck"] < 2:
                return "sprint_jump"
            return self._go(state, priv)
        look = self._pitch_towards(state, pitch, tolerance=15)
        return look or "attack"

    def eat(self, state):
        if state["hand"] not in MEAT_ITEMS or state.get(state["hand"], 0) < 1:
            return "equip_meat"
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
        if want_tools and placed and not state["table_near"] and state.get("table_offset"):
            need = 2 if state["wooden_sword"] < 1 else 3
            if state["planks"] >= need and state["stick"] >= need - 1:
                yaw, _, _ = target_angles(*state["table_offset"])
                return self._turn_towards(state, yaw) or self._go(state)
        if want_tools and state["table_near"] > 0.5:
            if state["wooden_sword"] < 1 and state["planks"] >= 2 and state["stick"] >= 1:
                return "craft_sword"
            if state["wooden_pickaxe"] < 1 and state["planks"] >= 3 and state["stick"] >= 2:
                return "craft_pickaxe"
        return None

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

    def shelter(self, state, tracker, priv=None):
        """原地挖 3 格竖井并封顶。脚下是沙子、石头、水时先走到泥土地上（徒手挖不出能封顶的方块）。"""
        depth = self.shaft_depth(state)
        seal_blocks = state["dirt"] + state["cobblestone"]
        if depth is None:
            ground = self._ground(priv)
            if ground is not None and ground != 4 and seal_blocks < 2 and self.ground_search < 40:
                self.ground_search += 1
                return self.wander(state, priv)
            self.shaft_anchor = (state["x"], state["y"], state["z"])
            self.seal_tries = 0
            return "dig_down"
        if depth >= 2:
            self.committed = True
        if state["sky"] < 0.5 and depth >= 2 and state["sealed"] >= 1:
            if state["food"] < self.eat_below and state["meat"] >= 1:
                return self.eat(state)
            return "sneak"
        if depth < 3 or seal_blocks < 1:
            return "dig_down"
        self.seal_tries += 1
        if self.seal_tries > 8:
            self.seal_tries = 0
            return "dig_down"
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
                reachable = [p for p in self._blocks(priv, ("stone",))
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

    # ------------------------------------------------------------ 任务入口
    def act(self, state, priv, mem, tracker):
        name = self.task.name
        if name in ("eat", "hunt", "nightfall", "survive_day"):
            animals = [e for e in (priv or {}).get("entities", []) if e["name"] in ("Cow", "Pig")]
            if animals:
                animal = min(animals, key=lambda e: math.hypot(e["dx"], e["dz"]))
                self.last_animal = state["x"] + animal["dx"], state["z"] + animal["dz"], state["ticks"]
                for entry in animals:
                    point = tuple(4*round((state[k]+entry["d"+k])/4) for k in ("x","y","z"))
                    self.herd[point] = state["ticks"]
        self.mem = mem
        if state["air"] < 290 and name != "shelter":
            if name in ("wood","tools","hunt","eat"):
                return self.swim_ashore(state,priv)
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
            if tracker.collected["log"] < 3 and state["wooden_pickaxe"] < 1:
                return self.chop_toward(state, priv)
            step = self.craft_chain(state, want_tools=True, tracker=tracker)
            if step:
                return step
            if state["wooden_sword"] >= 1 and state["wooden_pickaxe"] >= 1:
                return "equip_sword" if state["hand"] != "wooden_sword" else "noop"
            return self.chop_toward(state, priv)
        if name == "hunt":
            return self.get_sword(state, priv, tracker) or self.hunt(state, priv)
        if name == "eat":
            if state["meat"] >= 1:
                if state["hand"] not in MEAT_ITEMS or state["food"] < 20:
                    return self.eat(state)
                route = self.food_patrol(state, priv) or self.land_route(state, priv, sprint=True)
                if route:
                    return route
                if state["stuck"] >= 2:
                    return self.wander(state, priv)
                return self.sprint_jump(state, priv)  # 满饥饿值吃不下：疾跑跳跃消耗饥饿值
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
            if tracker.collected["log"] < 3 and state["wooden_pickaxe"] < 1:
                return self.chop_toward(state, priv)
            step = self.craft_chain(state, want_tools=True, tracker=tracker)
            if state["wooden_pickaxe"] < 1:
                return step or self.chop_toward(state, priv)
            if state["coal"] >= 1 and state["stick"] >= 1 and state["torch"] < 1:
                return "craft_torch"
            if state["torch"] >= 1:
                return "place_torch"
            if state["hand"] != "wooden_pickaxe":
                return "equip_pickaxe"
            if self._blocks(priv, ("coal_ore",)):
                return self.chop_toward(state, priv, kinds=("coal_ore",))
            return "dig_down"
        # nightfall / survive_day
        return self.survival_strategy(state, priv, mem, tracker, hungry)

    def survival_strategy(self, state, priv, mem, tracker, hungry):
        """nightfall / survive_day 两个任务里老师怎么安排这一天，返回宏动作名。

        可用的技能：chop_toward / craft_chain / hunt / eat / shelter / wander / go_home。
        有用的量：mem.ticks（当前刻）、state["dist"]（离出生点）、priv["nearest_log"/"nearest_animal"]、
        tracker.collected / tracker.events、self.committed（已经挖下去了）。
        """
        if self.committed or self.shaft_anchor is not None:
            return self.shelter(state, tracker, priv)
        if self.in_danger(state):
            return self.go_home(state, mem)
        if hungry:
            return self.eat(state)

        # 返程窗口有硬截止；离出生点太远时直接选附近的地面。
        if mem.ticks >= self.shelter_tick or (
            mem.ticks >= self.safe_shelter_tick and state["life"] <= 8
        ):
            return self.shelter(state, tracker, priv)
        if mem.ticks >= self.hunt_until:
            if 4 < state["dist"] <= 24:
                return self.go_home(state, mem)
            return self.shelter(state, tracker, priv)

        # 用累计原木数判断第一阶段，避免合成消耗原木后又从头开始。
        if tracker.collected["log"] < 3:
            return self.chop_toward(state, priv)
        if state["wooden_sword"] < 1 or state["wooden_pickaxe"] < 1:
            step = self.craft_chain(state, want_tools=True, tracker=tracker)
            if step:
                return step
            return self.chop_toward(state, priv)
        if state["meat"] < 4:
            return self.hunt(state, priv)
        if mem.ticks >= self.safe_shelter_tick:
            return self.shelter(state, tracker, priv)
        return self.wander(state, priv)
