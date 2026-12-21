"""P0 changes only, on top of V5. No world IDs or privileged observations."""
import math
from mc_rl.agent4_v5 import select as select_v5, Specialist, SIZE
from mc_rl.agent4_shelter_v2 import water_view
from mc_rl.macros import MACRO_INDEX

PICK = 'wooden_pickaxe'
NAV = 'goal:navigation'
TURNS = ('turn_right','turn_left','turn_right_big','turn_left_big')
MOVES = ('forward','forward_jump','sprint_jump','back')


def select(agent):
    agent = select_v5(agent)
    if type(agent) is Specialist:
        agent.__class__ = P0
        agent.reset()
    return agent


class P0(Specialist):
    def reset(self):
        super().reset()
        self.turn_anchor = None
        self.turn_run = self.stuck_moves = self.detours = 0
        self.prev_walk = None
        self.stock_deadline = self.extra_deadline = None
        self.started_workshop = False
        self.pick_seen = self.mine_started = False
        self.last_tools = None
        self.need_replacement = False
        self.backup_tries = self.replace_tries = self.place_tries = 0
        self.repair_cooldown = 0

    def walk_check(self,s,obs,log,result):
        """Only redirect unproductive navigation, never a tracked approach or mining."""
        action,route=result
        if route!=NAV or action not in TURNS+MOVES or s.get('pos') is None:
            self.turn_anchor=self.prev_walk=None
            self.turn_run=self.stuck_moves=0
            return result
        here=(s['x'],s['z'])
        if self.turn_anchor is None or math.dist(here,self.turn_anchor)>.75:
            self.turn_anchor=here
            self.turn_run=self.stuck_moves=self.detours=0
        if self.prev_walk is not None and self.pending in MOVES:
            delta=math.dist(here,self.prev_walk)
            log['walk_delta']=round(delta,3)
            self.stuck_moves=self.stuck_moves+1 if delta<.25 else 0
        is_turn=action in TURNS
        self.turn_run=self.turn_run+1 if is_turn else 0
        self.prev_walk=here
        if self.turn_run<3 and self.stuck_moves<2:
            return result
        # Re-evaluate after a short translation. Repeated blocked moves change heading.
        wet=water_view(obs['pov'])
        self.fine=None
        self.turn_run=self.blocked=0
        self.detours+=1
        self.trail.clear()
        if wet or self.stuck_moves>=2:
            action='back' if self.detours%2 else 'turn_right_big'
            self.stuck_moves=0
        else:
            action='forward_jump' if self.detours%3 else 'back'
        log['p0']=log['veto']='walk_recovery'
        return action,NAV

    def _receive_tick(self,raw,tick):
        super()._receive_tick(raw,tick)
        if self.task!='torch' or not self.queue or self.pending not in ('dig_down','chop'):
            return
        hand=(raw.get('equipped_items') or {}).get('mainhand') or {}
        if (self.mine_started and self.boundaries[-1]['state'].get('hand')==PICK and
                hand.get('type') is not None and str(hand['type']) in ('air','other')):
            self.boundaries[-1]['interrupted']='lost_pick'
            self.queue.clear()

    def _stock(self,s,obs,log):
        # 4 logs = 16 planks. Table 4, two stick batches 4, two tools 6, spare 2.
        # With 6 logs we can also rebuild a table and a third tool underground.
        t=self.mem.ticks
        if self.started_workshop or s['table_near'] or s['crafting_table'] or s[PICK]:
            self.started_workshop=True
            return None
        if s['log']<3:
            return None
        if self.stock_deadline is None:
            self.stock_deadline=min(t+720,8400)
        if s['log']>=4 and self.extra_deadline is None:
            self.extra_deadline=min(t+160,self.stock_deadline)
        if (s['log']<4 and t<self.stock_deadline) or (
                4<=s['log']<6 and t<self.extra_deadline and t-self.last_gain<=120):
            log['p0']='collect_spare_material'
            return self.wood(s,obs,log)
        self.started_workshop=True
        return None

    def _tools(self,s,obs,log):
        t=self.mem.ticks
        tools=int(s[PICK])
        can=lambda name: bool(obs['mask'][MACRO_INDEX[name]])
        def issue(name,reason,route='crafting/make_tools'):
            log['p0']=reason
            return name,route
        if self.last_tools is not None and tools<self.last_tools and s['hand']!=PICK:
            self.need_replacement=True
            self.mine_plan.clear()
            self.aim_ore=self.dig_y=None
            self.guard.recovery.clear()
            self.replace_tries=self.place_tries=0
        self.last_tools=tools
        self.pick_seen |= bool(tools)
        if self._torch_placed or can('craft_torch') or can('place_torch'):
            return None
        if tools:
            if self.need_replacement:
                if can('equip_pickaxe'):
                    return issue('equip_pickaxe','equip_replacement')
                if s['hand']==PICK:
                    self.need_replacement=False
                    log['p0']='replacement_ready'
            if not self.mine_started and tools==1 and s['table_near'] and self.backup_tries<2:
                if s['stick']<3 and s['planks']>=5 and can('craft_stick'):
                    return issue('craft_stick','reserve_sticks','crafting/process_materials')
                if s['stick']>=3 and can('craft_pickaxe'):
                    self.backup_tries+=1
                    return issue('craft_pickaxe','make_backup')
            return None
        if not self.pick_seen:
            return self._stock(s,obs,log)
        # Lost the last pick. Stock is checked again for every individual macro.
        self.need_replacement=True
        if t<self.repair_cooldown:
            return self.wood(s,obs,log)
        near=s['table_near']
        cost=3+(0 if near or s['crafting_table'] else 4)+(2 if s['stick']<3 else 0)
        if s['planks']<cost:
            if can('craft_planks'):
                return issue('craft_planks','repair_planks','crafting/process_materials')
            log['p0']='restock_wood'
            return self.wood(s,obs,log)
        if s['stick']<3 and can('craft_stick'):
            return issue('craft_stick','repair_sticks','crafting/process_materials')
        if near and can('craft_pickaxe'):
            if self.replace_tries<3:
                self.replace_tries+=1
                return issue('craft_pickaxe','rebuild_pick')
            # An estimated table position can be stale.
            self.mem.table_pos=None
            self.replace_tries=0
            self.repair_cooldown=t+24
            return issue('back','table_recheck','crafting/return_table')
        if can('place_table'):
            if self.pending=='place_table':
                self.place_tries+=1
                if self.place_tries>=5:
                    self.repair_cooldown=t+96
                    self.place_tries=0
                return issue('back' if self.place_tries%2 else 'turn_right_big','table_reposition','crafting/place_table')
            return issue('place_table','place_repair_table','crafting/place_table')
        if can('craft_table') and s['planks']>=7:
            return issue('craft_table','make_repair_table','crafting/make_table')
        return self.wood(s,obs,log)

    def quarry(self,s,obs,log):
        if s['hand']==PICK:
            self.mine_started=True
        return super().quarry(s,obs,log)

    def schedule(self,s,obs,log):
        choice=self._tools(s,obs,log) if self.task=='torch' else None
        if choice is None:
            choice=super().schedule(s,obs,log)
        return self.walk_check(s,obs,log,choice)
