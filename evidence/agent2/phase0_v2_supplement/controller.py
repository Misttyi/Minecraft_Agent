"""Recording-only teacher; privileged decisions never become student labels automatically."""
import math
from mc_rl.expert import Expert
from mc_rl.features import MEAT_ITEMS
from mc_rl.privileged import ANIMALS, MEAT_DROPS, HOSTILES

class SupplementTeacher(Expert):
    def __init__(self, seed=0):
        super().__init__(seed)
        self.try_cooked = bool(seed % 2)

    def reset(self, task):
        super().reset(task)
        self.intent = None
        self.hunt_started = None
        self.search_steps = 0
        self.cool_until = 0
        self.outcomes = []
        self.cook_started = None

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
        action = super().hunt(state, priv)
        entities = (priv or {}).get('entities', [])
        drops = [e for e in entities if e['name'] in MEAT_DROPS]
        animals = [e for e in entities if e['name'] in ANIMALS]
        if action == 'attack': phase = 'strike'
        elif drops: phase = 'pickup'
        elif animals: phase = 'track' if action.startswith(('turn_', 'look_')) else 'approach'
        else: phase = 'find'
        # This is teacher intent, NOT proof that prey is visible in the POV.
        return self.label(action, 'hunting', phase, 'teacher_entities_ray_or_grid')

    def act(self, state, priv, mem, tracker):
        self.mem = mem
        self.intent = None
        self.outcomes = []
        if self.hunt_started is not None and state['meat'] > 0:
            self.outcomes.append(dict(event='hunt_has_meat', tick=mem.ticks))
            self.hunt_started = None
        if state['air'] < 290:
            if self.hunt_started is not None:
                self.outcomes.append(dict(event='hunt_preempted_air_or_depth', tick=mem.ticks))
                self.hunt_started = None
            return self.label(self.go_home(state, mem), 'recovery',
                              'restore_air',
                              'standard_air_position_public_spawn', 'candidate')
        if state['dy'] < -8:
            # Legal obstacle clearing may escape a dry depression; endlessly walking home did not.
            action = self._go(state, priv)
            return self.label(action, 'recovery', 'unstick', 'teacher_obstacle_grid_standard_depth')
        enemies = [e for e in (priv or {}).get('entities', [])
                   if e['name'] in HOSTILES and math.hypot(e['dx'], e['dz']) < 6]
        if enemies:
            target = min(enemies, key=lambda e: math.hypot(e['dx'], e['dz']))
            yaw = math.degrees(math.atan2(target['dx'], -target['dz']))
            if self.hunt_started is not None:
                self.outcomes.append(dict(event='hunt_preempted_threat', tick=mem.ticks))
                self.hunt_started = None
            return self.label(self._turn_towards(state, yaw) or self.sprint_jump(state, priv),
                              'combat', 'retreat', 'teacher_hostile_position')
        if (self.try_cooked and state['raw_meat'] > 0 and state['cooked'] == 0
                and state['food'] > 5 and not self.committed):
            if self.cook_started is None:self.cook_started = mem.ticks
            if mem.ticks-self.cook_started < 1200:
                action = self.cook(state, priv, tracker)
                return self.label(action, 'crafting', 'make_supplies', 'teacher_cooking_resources')
        if state['meat'] > 0 and state['food'] < 20:
            action = self.eat(state)
            return self.label(action, 'food', 'equip' if action == 'equip_meat' else 'consume',
                              'standard_hand_species_inventory_food', 'candidate')
        if self.committed or (mem.ticks >= 13000 and not (state['food'] <= 15 and state['meat'] == 0)):
            action = self.shelter(state, tracker, priv)
            phase = 'dig' if action == 'dig_down' else 'seal' if action == 'seal_above' else 'site'
            return self.label(action, 'shelter', phase, 'teacher_ground_public_shaft_history')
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
        return self.label(self.sprint_jump(state, priv), 'navigation', 'search',
                          'teacher_hazard_grid_standard_food')
