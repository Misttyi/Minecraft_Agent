"""评测接口 agent(observation, env) -> action 的几种实现。

- PolicyAgent：学到的网络（只用标准观测），内部自己维护 EpisodeMemory 和宏动作展开。
- DaytimeScript：作业要求的白天脚本基线（太阳亮时转向挥击到有原木，合成到工作台后蹲下）。
- RandomMacroAgent：在合法宏动作里均匀随机，作为“去掉学习模块”的消融对照。
宏动作会展开成多个底层动作；评测接口每次只要一个，所以这里排队逐个发出。
"""

import math

import numpy as np

from mc_rl.features import EpisodeMemory, MEAT_ITEMS, pov_array, snapshot, vectorize
from mc_rl.macros import MACROS, MACRO_INDEX, action_mask, expand
from mc_rl.task_env import merge_action
from mc_rl.tasks import SUNSET_TICK, TASK_INDEX, TASKS


TRAIN_REPEAT = 8  # 训练时的动作重复；评测环境的 action_repeat 不同时在这里补齐
HIGH_LEVEL = ("craft", "equip", "place", "nearbyCraft", "nearbySmelt")


class MacroAgent:
    """把“选宏动作”的策略包装成评测接口 agent(observation, env) -> action。

    - 每个新环境（survive_day.evaluate 每个种子新建一个环境）自动重置记忆，避免上一局的时钟、出生点、工作台位置串进来。
    - 宏动作按训练时的 8 刻/拍展开；评测环境 action_repeat=1 时把每拍拆成 8 个底层动作发出
      （合成/装备/放置只在第一刻发），所以 action_repeat=1 和 8 下行为一致。
    """

    def __init__(self, task="survive_day", action_repeat=TRAIN_REPEAT):
        self.task_index = TASK_INDEX[task]
        self.action_repeat = action_repeat
        self._env = None
        self.reset()

    def reset(self):
        self.mem = EpisodeMemory()
        self.queue = []
        self.prev_state = None
        self.pending = None
        self.macros = []

    def choose(self, observation, state):
        raise NotImplementedError

    def _emit(self, steps, repeat):
        factor = max(1, TRAIN_REPEAT // max(1, int(repeat)))
        out = []
        for override in steps:
            for copy in range(factor):
                if copy == 0:
                    out.append(override)
                else:
                    out.append({k: v for k, v in override.items() if k not in HIGH_LEVEL})
        return out

    def __call__(self, observation, env):
        if env is not self._env:
            self.reset()
            self._env = env
        repeat = getattr(env, "action_repeat", 1)
        if self.mem.spawn is None:
            self.mem.observe(snapshot(observation))
        if self.queue:
            return merge_action(env.action_space.no_op(), self.queue.pop(0))
        state = snapshot(observation, self.mem)
        if self.pending is not None and self.prev_state is not None:
            macro = self.pending
            if macro == "place_table" and state["crafting_table"] < self.prev_state["crafting_table"]:
                self.mem.place_table(self.prev_state)
            if macro == "place_furnace" and state["furnace"] < self.prev_state["furnace"]:
                self.mem.place_furnace(self.prev_state)
            if macro == "seal_above" and (state["dirt"] < self.prev_state["dirt"]
                                          or state["cobblestone"] < self.prev_state["cobblestone"]):
                self.mem.sealed += 1
            self.mem.observe(state)
            state = snapshot(observation, self.mem)
        name = self.choose(observation, state)
        self.macros.append(name)
        self.pending = name
        self.prev_state = state
        steps = expand(name, state, TRAIN_REPEAT)
        self.mem.ticks += TRAIN_REPEAT * len(steps)
        self.mem.decisions += 1
        actions = self._emit(steps, repeat)
        self.queue = actions[1:]
        return merge_action(env.action_space.no_op(), actions[0])


class PolicyAgent(MacroAgent):
    def __init__(self, model, task="survive_day", device="cpu", deterministic=False, seed=0):
        self.model = model.to(device).eval()
        self.device = device
        self.deterministic = deterministic
        self.rng = np.random.default_rng(seed)
        import torch

        torch.manual_seed(seed)  # 采样可复现
        super().__init__(task)

    def choose(self, observation, state):
        return self._choose_masked(pov_array(observation), state, action_mask(state))

    def _choose_masked(self, frame, state, mask):
        import torch

        from mc_rl.models import to_tensors

        batch = {
            "vec": vectorize(state, self.task_index, len(TASKS))[None],
            "pov": frame[None],
            "mask": mask[None],
        }
        with torch.no_grad():
            action, _, _ = self.model.act(to_tensors(batch, self.device), deterministic=self.deterministic)
        return MACROS[int(action[0])]


class SurvivalPolicyAgent(PolicyAgent):
    """带标准观测约束的全天生存候选，复用冻结的策略网络。"""

    SHELTER_START = SUNSET_TICK - 1200
    SHAFT_DEPTH = 3
    EXPLORE_DISTANCE = 32
    LOG_RESERVE = 3
    MEAT_RESERVE = 1
    NIGHT_STOCK = 5
    EAT_AT_FOOD = 17
    FORWARD = ("forward", "forward_jump", "sprint_jump")
    GATHER_ACTIONS = (
        *FORWARD, "back", "turn_left", "turn_right", "turn_left_big",
        "turn_right_big", "look_up", "look_down", "look_level", "chop",
    )

    def reset(self):
        super().reset()
        self.furthest = 0.0
        self.shaft_origin = None
        self.last_dry = None
        self.table_tries = 0
        self.wood_attempts = 0
        self.last_log_count = 0
        self.work_area = None
        self.returning_to_work_area = False
        self.hunt_turns = 0
        self.hunt_moves = 0
        self.hunt_swings = 0
        self.loot_moves = 0

    def __call__(self, observation, env):
        if env is self._env and self.queue and self.pending in ("eat", "dig_down"):
            state = snapshot(observation)
            if self.pending == "eat":
                finished = state["meat"] < self.prev_state["meat"]
            else:
                finished = self.shaft_origin is not None and self.shaft_origin[1] - state["y"] >= self.SHAFT_DEPTH
            if finished:
                repeat = max(1, int(getattr(env, "action_repeat", 1)))
                factor = max(1, TRAIN_REPEAT // repeat)
                skipped = len(self.queue) - 1
                self.mem.ticks -= skipped * TRAIN_REPEAT // factor
                self.queue.clear()
                # 观测达成后提前松键，避免多吃一份或继续挖深。
                return env.action_space.no_op()
        return super().__call__(observation, env)

    @staticmethod
    def _water_ahead(frame, pitch):
        # 仅把画面下部的连片偏蓝像素当作候选水面，抬头时忽略蓝天。
        if pitch < -12:
            return None
        red, green, blue = frame[46:].astype(np.float32).transpose(2, 0, 1)
        wet = (blue > 60) & (blue > 1.4 * red) & (blue > 1.22 * green)
        if wet[:, 22:42].mean() < 0.28:
            return None
        return "turn_left_big" if wet[:, :22].mean() <= wet[:, 42:].mean() else "turn_right_big"

    @staticmethod
    def _turn_towards(state, dx, dz):
        target = math.degrees(math.atan2(-dx, dz))
        delta = (target - state["yaw"] + 180) % 360 - 180
        if abs(delta) > 34:
            return "turn_left_big" if delta < 0 else "turn_right_big"
        return None

    def _swim_towards_dry_ground(self, state):
        if self.last_dry is not None and state["air"] >= 80:
            dx = self.last_dry[0] - state["x"]
            dz = self.last_dry[1] - state["z"]
            if math.hypot(dx, dz) > 0.5:
                return self._turn_towards(state, dx, dz) or "forward_jump"
        return "forward_jump"

    def _return_to_work_area(self, state):
        if self.work_area is None:
            self.work_area = (state["x"], state["z"])
        dx = self.work_area[0] - state["x"]
        dz = self.work_area[1] - state["z"]
        distance = math.hypot(dx, dz)
        if distance >= 24:
            self.returning_to_work_area = True
        elif distance <= 8:
            self.returning_to_work_area = False
        if self.returning_to_work_area:
            return self._turn_towards(state, dx, dz) or "forward"
        return None

    def _gather_action(self, frame, state, need_wood):
        if not need_wood:
            if state["stuck"] >= 4 and self.pending in self.FORWARD:
                return "turn_right_big"
            return "forward"
        if abs(state["pitch"]) > 20:
            return "look_level"

        if state["log"] != self.last_log_count:
            self.wood_attempts = 0
            self.last_log_count = state["log"]
        # 条件只用于寻找可能的树干，不能从颜色确认方块种类。
        red, green, blue = frame[15:38].astype(np.float32).transpose(2, 0, 1)
        bark = (red > 40) & (red < 185) & (red > 1.1 * green) & (green > 1.16 * blue)
        columns = np.flatnonzero(bark.mean(axis=0) >= 0.6)
        if 0 < len(columns) <= 32:
            target = columns[np.abs(columns - 32).argmin()]
            if target < 25:
                return "turn_left"
            if target > 39:
                return "turn_right"
            if self.wood_attempts < 2:
                self.wood_attempts += 1
                return "chop"
            self.wood_attempts = 0
            if state["stuck"] >= 8 and self.pending in self.FORWARD:
                return "turn_right_big"
            return "forward"

        if state["stuck"] >= 4 and self.pending not in self.FORWARD:
            return "forward"
        return None

    @staticmethod
    def _prey_column(frame):
        # 用地平线附近的小片颜色提示转向，实际得分仍需观测到肉入库。
        red, green, blue = frame[23:49].astype(np.float32).transpose(2, 0, 1)
        pink = (red > 135) & (red > 1.26 * green) & (blue > 0.69 * green) & (blue > 0.55 * red)
        dark_brown = (red > 35) & (red < 92) & (red > 1.27 * green) & (green > 1.17 * blue)
        columns = np.flatnonzero((pink | dark_brown).sum(axis=0) >= 3)
        if 0 < len(columns) <= 28:
            return int(columns[np.abs(columns - 32).argmin()])
        return None

    def _hunt_action(self, frame, state, mask):
        if mask[MACRO_INDEX["equip_sword"]]:
            return "equip_sword"
        if abs(state["pitch"]) > 12:
            return "look_level"

        target = self._prey_column(frame)
        if target is not None:
            self.hunt_turns = self.loot_moves = 0
            if target < 24:
                return "turn_left"
            if target > 40:
                return "turn_right"
            if self.hunt_swings < 3:
                self.hunt_swings += 1
                return "attack"
            self.hunt_swings = 0
            return "forward"

        if self.hunt_swings and self.pending == "attack":
            self.loot_moves = 2
        self.hunt_swings = 0
        if self.loot_moves:
            self.loot_moves -= 1
            return "forward"
        if self.hunt_turns < 6:
            self.hunt_turns += 1
            return "turn_right_big"
        search_radius = 12 + min(20, max(0, (state["ticks"] - 8000) // 160))
        if self.mem.spawn is not None and state["dist"] > search_radius:
            dx = self.mem.spawn[0] - state["x"]
            dz = self.mem.spawn[2] - state["z"]
            return self._turn_towards(state, dx, dz) or "forward"
        self.hunt_moves += 1
        if self.hunt_moves >= 4:
            self.hunt_turns = self.hunt_moves = 0
        return "forward"

    def _shelter_action(self, state, mask, avoid_water):
        dusk = self.SHELTER_START <= state["ticks"] < SUNSET_TICK
        if self.shaft_origin is not None:
            x, y, z, started = self.shaft_origin
            depth = y - state["y"]
            if math.hypot(state["x"] - x, state["z"] - z) > 1.5:
                self.shaft_origin = None
            elif depth >= self.SHAFT_DEPTH:
                if state["sealed"] > 0 and state["sky"] < 0.5:
                    return self._meal_action(state, mask) or "sneak"
                return "seal_above" if mask[MACRO_INDEX["seal_above"]] else "sneak"
            elif state["ticks"] - started < 360:
                if state["ticks"] - started >= 96 and mask[MACRO_INDEX["equip_pickaxe"]]:
                    return "equip_pickaxe"
                return "dig_down"
            else:
                self.shaft_origin = None
                return avoid_water or "back"
        if dusk:
            if avoid_water:
                return avoid_water
            self.shaft_origin = (state["x"], state["y"], state["z"], state["ticks"])
            return "dig_down"
        return None

    def _build_wooden_kit(self, state, mask, need_table, need_sticks, need_planks):
        if state["planks"] < need_planks and mask[MACRO_INDEX["craft_planks"]]:
            return "craft_planks"
        if need_table:
            return "craft_table"
        if self.mem.table_pos is None and mask[MACRO_INDEX["place_table"]]:
            self.table_tries += 1
            return "back" if self.table_tries % 3 == 0 else "place_table"
        if state["stick"] < need_sticks and mask[MACRO_INDEX["craft_stick"]]:
            return "craft_stick"
        if state["wooden_sword"] < 1 and mask[MACRO_INDEX["craft_sword"]]:
            return "craft_sword"
        if state["wooden_pickaxe"] < 1 and mask[MACRO_INDEX["craft_pickaxe"]]:
            return "craft_pickaxe"
        return None

    def _meal_action(self, state, mask):
        if self.pending == "eat":
            return "equip_meat" if mask[MACRO_INDEX["equip_meat"]] else "noop"
        if state["meat"] > self.MEAT_RESERVE and state["food"] <= self.EAT_AT_FOOD:
            return "eat" if mask[MACRO_INDEX["eat"]] else "equip_meat"
        return None

    def choose(self, observation, state):
        frame = pov_array(observation)
        avoid_water = self._water_ahead(frame, state["pitch"])
        if state["air"] < 290:
            return self._swim_towards_dry_ground(state)
        if state["air"] >= 299 and avoid_water is None:
            self.last_dry = (state["x"], state["z"])

        self.furthest = max(self.furthest, state["dist"])
        mask = action_mask(state)
        shelter = self._shelter_action(state, mask, avoid_water)
        if shelter:
            return shelter
        meal = self._meal_action(state, mask)
        if meal:
            return meal

        need_table = self.mem.table_pos is None and state["crafting_table"] < 1
        need_sword = state["wooden_sword"] < 1
        need_pickaxe = state["wooden_pickaxe"] < 1
        need_sticks = int(need_sword) + 2 * int(need_pickaxe)
        need_planks = 4 * need_table + 2 * need_sword + 3 * need_pickaxe
        if state["stick"] < need_sticks:
            need_planks += 2
        logs_for_kit = math.ceil(max(0, need_planks - state["planks"]) / 4)
        if state["log"] <= self.LOG_RESERVE:
            mask[[MACRO_INDEX["craft_planks"], MACRO_INDEX["smelt_meat"]]] = False
        need_wood = state["log"] < self.LOG_RESERVE + logs_for_kit
        if self.furthest < self.EXPLORE_DISTANCE or need_wood:
            gather = self._gather_action(frame, state, need_wood)
            if gather:
                return avoid_water if gather in self.FORWARD and avoid_water else gather
            allowed = np.zeros_like(mask)
            allowed[[MACRO_INDEX[name] for name in self.GATHER_ACTIONS]] = True
            mask &= allowed
        else:
            build = self._build_wooden_kit(state, mask, need_table, need_sticks, need_planks)
            if build:
                return build
            meat_target = self.NIGHT_STOCK if state["ticks"] >= SUNSET_TICK // 2 else self.MEAT_RESERVE + 1
            if state["ticks"] < self.SHELTER_START and not need_sword and state["meat"] < meat_target:
                hunt = self._hunt_action(frame, state, mask)
                return avoid_water if hunt in self.FORWARD and avoid_water else hunt
            if not need_sword and not need_pickaxe:
                homeward = self._return_to_work_area(state)
                if homeward:
                    return avoid_water if homeward in self.FORWARD and avoid_water else homeward
            for name in ("craft_planks", "craft_table", "place_table"):
                mask[MACRO_INDEX[name]] = False
            mask[MACRO_INDEX["craft_stick"]] &= state["stick"] < 1
        mask[[MACRO_INDEX["dig_down"], MACRO_INDEX["seal_above"]]] = False
        mask[MACRO_INDEX["eat"]] = False
        if state["hand"] in MEAT_ITEMS:
            mask[MACRO_INDEX["use"]] = False
        if state["pitch"] >= 60:
            mask[[MACRO_INDEX["chop"], MACRO_INDEX["attack"]]] = False
        action = self._choose_masked(frame, state, mask)
        if action in ("look_level", "noop", "sneak") and state["stuck"] >= 4 and abs(state["pitch"]) < 4:
            action = "turn_right_big" if self.pending in self.FORWARD else "forward"
        if action in self.FORWARD and avoid_water:
            return avoid_water
        return action


class RandomMacroAgent(MacroAgent):
    def __init__(self, task="survive_day", seed=0):
        self.rng = np.random.default_rng(seed)
        super().__init__(task)

    def choose(self, observation, state):
        valid = np.nonzero(action_mask(state))[0]
        return MACROS[int(self.rng.choice(valid))]


class DaytimeScript(MacroAgent):
    """作业基线 2：sun > 0.5 时转向并挥击直到有原木；合成木板、木棍、工作台；然后蹲下。"""

    # 每个方向连续挥击两拍宏动作，转满一圈后挪一步再搜索。
    _SEARCH = ("chop", "chop", "turn_right") * 24 + ("forward",)

    def reset(self):
        super().reset()
        self.search_step = 0

    def choose(self, observation, state):
        mask = action_mask(state)
        idle = "sneak" if mask[MACRO_INDEX["sneak"]] else "noop"
        if state["crafting_table"] >= 1:
            return idle

        needs_sticks = state["stick"] < 1
        planks_needed = 6 if needs_sticks else 4  # 木棍用 2 块，工作台用 4 块。
        if state["planks"] < planks_needed and mask[MACRO_INDEX["craft_planks"]]:
            self.search_step = 0  # 木材不足时，优先从刚砍到原木的方向继续。
            return "craft_planks"
        if needs_sticks and mask[MACRO_INDEX["craft_stick"]]:
            return "craft_stick"
        if not needs_sticks and mask[MACRO_INDEX["craft_table"]]:
            return "craft_table"

        if state["sun"] > 0.5:
            macro = self._SEARCH[self.search_step]
            self.search_step = (self.search_step + 1) % len(self._SEARCH)
            if mask[MACRO_INDEX[macro]]:
                return macro
        return idle
