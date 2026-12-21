"""Task-isolated V5 controller. The seven reference tasks never use this subclass."""
from collections import deque
import math
import numpy as np

from mc_rl.agent3_final import Final, Target
from mc_rl.agent3_actions import resolve
from mc_rl.agent4_shelter_v2 import optimized, water_view
from mc_rl.agent4_shelter_v3 import AdaptiveFinal
from mc_rl.agent4_hunt_v4 import birch_band
from mc_rl.agent4_v5_vision import blocks, proposals, dropped, coal_face
from mc_rl.features import _scalar, MEAT_ITEMS
from mc_rl.macros import MACRO_INDEX
from mc_rl.skill_bc import route_mask
from mc_rl.survival_manager import distance

SPECIAL=('hunt','eat','torch')
DAY=('shelter','nightfall','survive_day')
SIZE=192


def select(agent):
    if not isinstance(agent,Final):raise TypeError('Expected a frozen Final policy')
    if agent.task in DAY:return optimized(agent)
    if agent.task not in SPECIAL:return agent
    agent.__class__=Specialist
    agent.pov_size=SIZE
    agent.reset()
    return agent


def angle(delta):
    return (delta+180)%360-180


def bearing(s,x,y):
    return (s['yaw']+math.degrees(math.atan(x/14.92)),
            s['pitch']+math.degrees(math.atan(y/14.92)))


class Specialist(AdaptiveFinal):
    def reset(self):
        super().reset()
        self.native=None
        self.fine=None
        self.sight=None
        self.focus_run=0
        self.last_contact_rgb=None
        self.flash=False
        self.pick_steps=0
        self.strike_tick=-1000
        self.ignored=deque(maxlen=8)
        self.trail=deque(maxlen=96)
        self.dry_point=None
        self.wet_steps=0
        self.scan=0
        self.loot_until=-1
        self.loot_pause=-1
        self.meals=0
        self.meal_pause=-1
        self.fed_check=None
        self.supply_fail=0
        self.lamp_attempts=0
        self.mine_plan=deque()
        self.dig_y=None
        self.mine_y=None
        self.dry_digs=0
        self.shifts=0
        self.layers=0
        self.surveys=0
        self.aim_ore=None
        self.ore_pause=-1

    def _receive_tick(self,raw,tick):
        super()._receive_tick(raw,tick)
        self.native=raw['pov']
        if (self.pending=='dig_down' and self.dig_y is not None and self.queue
                and self.dig_y-_scalar((raw.get('location_stats') or {}).get('ypos'),self.dig_y)>=2.35):
            self.boundaries[-1]['interrupted']='mining_layer'
            self.queue.clear()
        if 1<=self.mem.ticks-self.strike_tick<=15 and self.last_contact_rgb is not None:
            h=len(self.native)
            crop=self.native[h*3//8:h*5//8,h*3//8:h*5//8].astype(np.int16)
            r,g,b=crop.transpose(2,0,1)
            red=(r>95)&(r>1.5*g)&(r>1.45*b)
            self.flash |= bool((red & ((r-self.last_contact_rgb)>42)).sum()>=max(3,h*h//1200))

    def _emit_next(self,raw,env):
        if self.fine is not None and self.boundaries[-1]['emitted_steps']==0:
            steps=len(self.queue)
            move=np.asarray(self.fine,dtype=np.float32)/(steps*env.action_repeat)
            for i,m in enumerate(self.queue):
                self.queue[i]=dict(m,camera=move.copy())
            self.boundaries[-1]['fine']=list(self.fine)
            self.fine=None
        return super()._emit_next(raw,env)

    def aim_delta(self,s,dx,dy,route,limit=35):
        yaw=float(np.clip(dx,-limit,limit))
        pitch=float(np.clip(dy,max(-limit,-78-s['pitch']),min(limit,78-s['pitch'])))
        self.fine=(pitch,yaw)
        if abs(yaw)>=abs(pitch):
            return ('turn_right' if yaw>=0 else 'turn_left'),route
        return ('look_down' if pitch>=0 else 'look_up'),route

    def direct(self,obs,log,action,route,tag):
        self.frames.clear()
        self.lock=None
        self.target=Target()
        self.guard.recovery.clear()
        self.sight=None
        self.finish=False
        self.mine_plan.clear()
        self.aim_ore=None
        mask=route_mask(route,obs['mask'],self.routes)
        log.update(course_mask=obs['mask'].tolist(),effective_mask=mask.tolist(),
                   actual_condition=route,candidate_condition=route,bc_called=False,
                   bc_selected=None,veto=tag,v5=tag,stage='safety')
        return resolve(self,obs,log,action),'controller'

    def _choose_phase1(self,d,obs,s,log):
        self.fine=None
        t=self.mem.ticks
        if self.fed_check is not None:
            meat,food=self.fed_check
            self.fed_check=None
            ok=s['meat']<meat or s['food']>food
            self.meals=0 if ok else self.meals+1
            log['ate_verified']=ok
            if self.meals>=2:
                self.meal_pause=t+40
                self.meals=0
        if s.get('pos') is not None:
            wet=(s['air']<300 or d.phase_id in ('restore_air','leave_water'))
            if not wet and s['sky'] and abs(s['y']-round(s['y']))<.02 and not water_view(obs['pov']):
                self.dry_point=tuple(s['pos'])
            if wet:
                self.wet_steps+=1
                self.brake=False
                self.dry=t+24
                action='forward_jump'
                # Jump even while correcting horizontal bearing when submerged.
                if self.dry_point and self.wet_steps<=24 and distance(self.dry_point,s['pos'])>1.5:
                    x=self.dry_point[0]-s['x'];z=self.dry_point[2]-s['z']
                    turn=angle(math.degrees(math.atan2(-x,z))-s['yaw'])
                else:
                    turn=60 if self.wet_steps%9==0 else 0
                self.fine=(float(np.clip(-s['pitch']-12,-35,35)),float(np.clip(turn,-65,65)))
                return self.direct(obs,log,action,'recovery/restore_air','swim_out')
            self.wet_steps=0
            if d.skill_id=='combat':
                # No synthesis, equipment swaps or inventory consumption during recovery.
                action='forward_jump'
                if self.pending in ('forward_jump','sprint_jump') and self.last_pos and distance(self.last_pos,s['pos'])<.35:
                    self.fine=(0.,65.)
                self.last_pos=s['pos']
                return self.direct(obs,log,action,'combat/retreat','retreat')
        result=super()._choose_phase1(d,obs,s,log)
        log.setdefault('v5',self.note)
        return result

    def roam(self,s,obs,log):
        self.scan+=1
        t=self.mem.ticks
        if abs(s['pitch'])>24:
            return 'look_level','goal:navigation'
        if self.blocked>=2 or water_view(obs['pov']):
            self.blocked=0
            return 'turn_right_big','goal:navigation'
        if self.scan%6==1:
            self.trail.append(tuple(s['pos']))
        if self.scan%9==0 or sum(distance(q,s['pos'])<4 for q in self.trail)>=3:
            # Favor open ground and avoid revisiting recently searched patches.
            a=blocks(self.native)
            scores=[]
            for start,offset in [(5,-43),(25,0),(45,43)]:
                patch=a[28:46,start:start+14]
                r,g,b=patch.transpose(2,0,1)
                front=((g>r*1.12)&(g>b*1.25)&(g>58)).mean()
                blue=((b>g*1.3)&(b>65)).mean()
                theta=math.radians(s['yaw']+offset)
                ahead=(s['x']-8*math.sin(theta),s['y'],s['z']+8*math.cos(theta))
                old=sum(distance(q,ahead)<5 for q in self.trail)
                scores.append((float(front-1.6*blue-.45*old),offset))
            best=max(scores,key=lambda z:z[0])[1]
            if best:
                return self.aim_delta(s,best,0,'goal:navigation',48)
            if self.scan%18==0:return 'turn_left_big','goal:navigation'
        return 'sprint_jump','goal:navigation'

    def schedule(self,s,obs,log):
        t=self.mem.ticks
        can=lambda name: bool(obs['mask'][MACRO_INDEX[name]])
        if self.task=='torch':
            if self._torch_placed:
                if not s['cobblestone'] and s['wooden_pickaxe']:
                    if can('equip_pickaxe'):return 'equip_pickaxe','crafting/make_tools'
                    return self.quarry(s,obs,log)
                return 'sneak','gathering/pickup'
            if can('place_torch') and not self._torch_placed:
                self.lamp_attempts+=1
                if self.pending=='place_torch':
                    return ('back' if self.lamp_attempts%4==2 else 'turn_right_big'),'crafting/make_supplies'
                return 'place_torch','crafting/make_supplies'
            if can('craft_torch'):
                if self.pending=='craft_torch' and self._same_macro>=2:
                    return 'back','crafting/make_supplies'
                return 'craft_torch','crafting/make_supplies'
            if s['wooden_pickaxe'] and not s['stick']:
                if can('craft_stick'):return 'craft_stick','crafting/process_materials'
                if can('craft_planks'):return 'craft_planks','crafting/process_materials'
                return self.wood(s,obs,log)
            if s['wooden_pickaxe']:
                if can('equip_pickaxe'):return 'equip_pickaxe','crafting/make_tools'
                return self.quarry(s,obs,log)
        if self.task=='eat' and s['meat']:
            if self.pending=='equip_meat' and can('equip_meat'):
                self.supply_fail+=1
                if self.supply_fail>=2:
                    self.meal_pause=t+32
                    self.supply_fail=0
            else:self.supply_fail=0
            if t<self.meal_pause:
                return 'look_level','food/prepare'
            if can('equip_meat'):
                log['v5']='equip_food'
                return 'equip_meat','food/equip'
            if can('eat') and s['hand'] in MEAT_ITEMS:
                self.fed_check=(s['meat'],s['food'])
                log['v5']='consume'
                return 'eat','food/consume'
            log['v5']='full_explore'
            return self.roam(s,obs,log)
        if self.task in ('hunt','eat') and s['wooden_sword']:
            if can('equip_sword'):return 'equip_sword','crafting/make_tools'
            return self.hunt(s,obs,log)
        if self.task in ('hunt','eat') and self.wood_count<2:
            return self.wood(s,obs,log)
        return super().schedule(s,obs,log)

    def craft(self,s,obs,log):
        if self.task=='torch' and not s['wooden_pickaxe'] and s['stick']==2:
            # Keep a torch stick before spending the final two on a tool.
            if s['planks']>=5:return 'craft_stick','crafting/process_materials'
            if s['log']:return 'craft_planks','crafting/process_materials'
            return self.wood(s,obs,log)
        return super().craft(s,obs,log)

    def hunt(self,s,obs,log):
        # Maintain the original temporal features, legal masks and escape guard.
        forced=self.enter(s,obs,log,1)
        if forced:
            self.sight=None
            return forced
        val,x,y,advice,mid=self.infer(obs,log,1)
        g=log['grid']
        t=self.mem.ticks
        recent=t-self.strike_tick<=55
        if self.pending=='attack':
            log['red_feedback']=self.flash
            if self.flash:
                self.loot_until=t+40
                self.pick_steps=3
            else:
                self.pick_steps=1
        if t<=self.loot_until and t>=self.loot_pause:
            drop=dropped(self.native)
            if drop:
                self.loot_pause=t+20
                log['v5']=log['veto']='follow_drop'
                self.pick_steps=2
                if abs(drop[0])>2:
                    return self.aim_delta(s,math.degrees(math.atan(drop[0]/14.92)),0,'hunting/track')
                return 'forward','hunting/pickup'
        previous=self.sight
        choices=[]
        for c in proposals(self.native,g):
            u,v=c['x'],c['y']
            az,el=bearing(s,u,v)
            if abs(u)<4 and abs(v)<5 and birch_band(obs['pov'],u/2,v/2):
                log['gate']='birch'
                continue
            if any(t-when<128 and distance(pos,s['pos'])<4 and abs(angle(az-a))<22
                   for when,pos,a in self.ignored):
                continue
            paired=bool(previous and t-previous[0]<=36 and abs(angle(az-previous[1]))<19
                        and abs(el-previous[2])<21 and distance(previous[3],s['pos'])<4.5)
            choices.append((c['score']+1.35*paired,c,az,el,paired))
        if choices:
            _,c,az,el,paired=max(choices,key=lambda row:row[0])
            self.focus_run=self.focus_run+1 if paired else 1
            self.sight=(t,az,el,tuple(s['pos']))
            log.update(proposal=c,tracked=paired)
            u,v=c['x'],c['y']
            close=(c['w']>=4 and c['h']>=3 and c['n']>=10) or (
                c['kind'] in ('small','chicken') and c['n']>=6 and c['near'] and mid>1.65)
            centered=abs(u)<=max(1.15,c['w']*.28) and abs(v)<=max(1.2,c['h']*.28)
            evidence=paired or (c['near'] and mid>=1.65 and (self.target.confirmed or advice=='attack'))
            failed=sum(t-when<=110 and distance(pos,s['pos'])<1.8 for when,pos in self.strike_positions)
            if (failed>=2 and not self.flash) or (self.focus_run>=9 and not recent):
                self.ignored.append((t,tuple(s['pos']),az))
                self.sight=None
                self.lock=None
                log['gate']='abandon'
                return 'turn_right_big','goal:navigation'
            if (close and centered and evidence and s['hand']=='wooden_sword' and
                    obs['mask'][MACRO_INDEX['attack']] and t>=self.dry and s['air']>=300):
                h=len(self.native)
                self.last_contact_rgb=self.native[h*3//8:h*5//8,h*3//8:h*5//8,0].astype(np.int16)
                self.flash=False
                self.pick_steps=0
                self.strike_tick=self.last_attack=t
                self.strike_positions.append((t,tuple(s['pos'])))
                log.update(gate='allow',v5='confirmed_strike')
                return 'attack','hunting/strike'
            if not centered and (close or abs(u)>2.3 or abs(v)>3.5):
                log['v5']='align'
                return self.aim_delta(s,.87*angle(az-s['yaw']),.87*(el-s['pitch']),'hunting/track',52)
            if close or c['w']>=3:
                log['veto']=log['v5']='short_approach'
                return ('forward_jump' if self.blocked else 'forward'),'hunting/approach'
            log['v5']='chase'
            return 'sprint_jump','hunting/approach'
        if recent and self.pick_steps:
            self.pick_steps-=1
            log['v5']='pickup'
            return 'forward','hunting/pickup'
        if previous and t-previous[0]<=24:
            self.sight=None
            dx=angle(previous[1]-s['yaw'])
            dy=previous[2]-s['pitch']
            log['v5']='reacquire'
            if abs(dx)>6 or abs(dy)>7:
                return self.aim_delta(s,dx,dy,'hunting/track')
            return 'forward','hunting/pickup'
        if val>2.8 and max(abs(x),abs(y))<2.5:
            log['gate']='birch' if birch_band(obs['pov'],x,y) else 'no_shape'
        if val>3 and max(abs(x),abs(y))>=2.5 and self.turn_count<1 and not self.blocked:
            self.turn_count+=1
            a,b=bearing(s,2*x,2*y)
            log['v5']='inspect_peak'
            return self.aim_delta(s,angle(a-s['yaw']),b-s['pitch'],'hunting/track')
        self.turn_count=0
        log['v5']='search'
        return self.roam(s,obs,log)

    def quarry(self,s,obs,log):
        if s['hand']!='wooden_pickaxe' or s['air']<300 or self.mem.ticks<self.dry:
            return self.roam(s,obs,log)
        forced=self.enter(s,obs,log,2)
        if forced:
            self.mine_plan.clear()
            self.aim_ore=None
            return forced
        self.infer(obs,log,2)
        t=self.mem.ticks
        if self.mine_y is None:self.mine_y=s['y']
        if self.pending=='dig_down' and self.dig_y is not None:
            self.dry_digs=self.dry_digs+1 if self.dig_y-s['y']<.6 else 0
        if self.pending=='chop' and self.aim_ore is not None:
            self.aim_ore=None
            self.ore_pause=t+72
            self.mine_plan.clear()
            log['v5']='collect_ore'
            return 'forward','gathering/pickup'
        if self.aim_ore is not None:
            log['v5']='mine_face'
            return 'chop','gathering/harvest'
        if t>=self.ore_pause and abs(s['pitch'])<65:
            face=coal_face(self.native,log['grid'])
            if face and face[0]>1.65:
                _,u,v=face
                self.aim_ore=face
                log.update(ore=face,v5='inspect_ore')
                if max(abs(u),abs(v))>2:
                    a,b=bearing(s,u,v)
                    return self.aim_delta(s,angle(a-s['yaw']),b-s['pitch'],'gathering/locate',50)
                return 'chop','gathering/harvest'
        if self.surveys<5:
            self.surveys+=1
            log['v5']='surface_survey'
            return ('look_level' if self.surveys==1 else 'turn_right_big'),'gathering/locate'
        if not self.mine_plan:
            depth=self.mine_y-s['y']
            # Limit downward probes. Search at head and foot heights between layers.
            if depth>=18 or s['y']<=32 or self.dry_digs>=2 or self.layers>=9:
                self.shifts+=1
                self.mine_plan.append('look_level')
                if self.shifts%4==1:self.mine_plan.append('turn_right_big')
                self.mine_plan.extend(['chop','look_down','look_down','chop','forward','forward'])
            else:
                self.layers+=1
                self.mine_plan.extend(['dig_down','look_level'])
                if self.layers%2:self.mine_plan.append('turn_right_big')
                self.mine_plan.extend(['chop','look_down','look_down','chop','look_level',
                                       'turn_right_big','turn_right_big','chop'])
        action=self.mine_plan.popleft()
        if action=='dig_down':
            self.dig_y=s['y']
        log['v5']='tunnel' if self.shifts else 'layer_probe'
        log['layer']=self.layers
        return action,('gathering/harvest' if action in ('chop','dig_down') else 'gathering/locate')
