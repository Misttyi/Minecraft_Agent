"""Teacher-side visibility checks. Only human-confirmed preframes become labels."""
import math
import numpy as np
from evidence.agent2.phase0_v2_supplement.controller import (
    SupplementTeacher, Expert, target_angles, aimed_block, block_at, sight_cells, wrap)
from mc_rl.privileged import ANIMALS, MEAT_DROPS, observed_entity_name

MEAT=dict(zip(ANIMALS,MEAT_DROPS))
HEIGHT=dict(Cow=.75,Sheep=.65,Pig=.5,Chicken=.35,Rabbit=.24)

def project(s,p,xyz,cell=None):
    dx,dy,dz=(v-s[k] for v,k in zip(xyz,'xyz'))
    yaw,pitch,d=target_angles(dx,dy,dz)
    a=math.radians(wrap(yaw-s['yaw']))
    b=math.radians(s['pitch'])
    z=d*math.cos(a)*math.cos(b)+(1.62-dy)*math.sin(b)
    if z<=0: return None
    u=32+45.7*d*math.sin(a)/z
    v=32+45.7*((1.62-dy)*math.cos(b)-d*math.cos(a)*math.sin(b))/z
    if not (0<=u<64 and 0<=v<64): return None
    grid=np.asarray(p['grid']).reshape(9,21,21)
    for c,_ in sight_cells(s,yaw,pitch,math.hypot(d,1.62-dy)-.03):
        if c==cell: break
        if block_at(grid,s,c) not in (1,7): return None
    return dict(u=round(u,2),v=round(v,2),yaw=yaw,pitch=pitch,d=d)

def targets(s,p,packet,kinds):
    for e in packet['entities']:
        k=observed_entity_name(e)
        if k not in kinds or e.get('life',1)<=0: continue
        xyz=[e[t] for t in 'xyz']
        xyz[1]+=HEIGHT.get(k,.12)
        view=project(s,p,xyz)
        if not view and k in ANIMALS:
            raised=xyz.copy()
            raised[1]+=HEIGHT[k]*.62
            view=project(s,p,raised)
        if view:
            yield dict(view,name=k,id=e.get('id'),life=e.get('life'),xyz=xyz)

def emit(a,intent,target=None,**kw):
    return a,dict(intent=intent,target=target,**kw)

class Teacher(SupplementTeacher):
    def reset(self,task):
        super().reset(task)
        self.focus=self.last_seen=self.expected=None
        self.scan=0
        self.next_scan=0
        self.missed=0
        self.trace_origin=None
        self.home=None
        self.steps=0
        self.mine_steps=0
        self.drop_site=None
        self.sweeps=0
        self.branch=0
        self.exit_steps=0
        self.iron_hits=0
        self.tunnel_steps=0
        self.spare_attempted=False
        self.chase_anchor=None
        self.no_tree=False

    def decide(self,env,packet):
        s,p=env.state,env.priv
        self.mem=env.mem
        self.packet=packet
        self.steps+=1
        if self.home is None:
            self.home=(s['x'],s['z'])
        if self.task.name not in ('hunt','eat','torch'):
            # Preserve the course expert's seven basic routes. Only projected
            # animals can affect its optional daytime herd check.
            visible=list(targets(s,p,packet,ANIMALS))
            other=[e for e in p.get('entities',[]) if e['name'] not in ANIMALS]
            herd=[dict(name=t['name'],dx=t['xyz'][0]-s['x'],dy=t['xyz'][1]-s['y']-HEIGHT[t['name']],
                       dz=t['xyz'][2]-s['z']) for t in visible]
            bounded=dict(p,entities=other+herd)
            return emit(Expert.act(self,s,bounded,env.mem,env.tracker),'base_'+self.task.name)
        if s['air']<290:
            return emit(self.swim_to_shore(s,np.asarray(p['grid']).reshape(9,21,21)),'air')
        if self.task.name=='torch':
            return self.light(s,p,env.tracker)
        if s['meat']:
            if s['food']<20:
                return emit(self.eat(s),'meal')
            a=self.run_with_meat(s,p)
            if a in ('forward','forward_jump') and not self._hazard_ahead(s,p):
                a='sprint_jump'
            return emit(a,'retain_full')
        named=[e for e in targets(s,p,packet,['Creeper','Zombie','Skeleton','Spider']) if e['d']<6]
        if named and (s['damage_recent']>.1 or min(t['d'] for t in named)<4):
            t=min(named,key=lambda v:v['d'])
            return emit('back','retreat',t)
        # Do not leave an open pasture indefinitely to prepare tools. Sufficient
        # wood or a tree in reach still gets the normal crafting sequence.
        if not s['wooden_sword'] and s['ticks']<1420 and not self.no_tree:
            if not env.tracker.collected['log'] and not p.get('logs') and s['ticks']>=96:
                self.no_tree=True
            else:
                return emit(self.get_sword(s,p,env.tracker),'wood_chain')
        if s['wooden_sword'] and s['hand']!='wooden_sword':
            return emit('equip_sword','equip')
        return self.pursue(s,p)

    def hunt(self,s,p):
        # The inherited daylight route may request hunting once tools are ready.
        return self.pursue(s,p)[0]

    def pursue(self,s,p):
        ray=p.get('ray') or {}
        visible=list(targets(s,p,self.packet,ANIMALS+MEAT_DROPS))
        drops=[t for t in visible if t['name']==self.expected]
        prey=[t for t in visible if t['name'] in ANIMALS]
        on_ray=[t for t in prey if ray.get('hit')=='entity' and ray['type']==t['name']
                and ray['distance']<=3.0 and abs(t['u']-32)<16 and abs(t['v']-32)<19]
        locked=[t for t in prey if t['id']==self.focus]
        if drops:
            t=min(drops,key=lambda t:t['d'])
            turn=self._turn_towards(s,t['yaw'])
            return emit(turn if turn and t['d']>1 else 'forward_jump' if t['xyz'][1]>s['y']+.7 else 'forward','pickup',t)
        if self.last_seen and not locked and self.expected and s['ticks']-self.last_seen['tick']<=24:
            prev=self.last_seen
            if not on_ray:
                # No unseen bearing: check the ground at the last visible contact.
                return emit('look_down' if s['pitch']<28 else 'forward','inspect_ground',history=prev)
        if prey:
            t=min(locked or on_ray or prey,key=lambda t:t['d']+abs(t['u']-32)/18)
            recovered=bool(self.missed and self.focus==t['id'])
            self.missed=0
            self.focus=t['id']
            self.last_seen=dict(t,tick=s['ticks'])
            self.scan=0
            if t in on_ray and t['d']<3.45:
                self.expected=MEAT[t['name']]
                return emit('attack','strike',t,recovered=recovered)
            turn=self._turn_towards(s,t['yaw'])
            aim=self._pitch_towards(s,t['pitch'],8)
            anchor=self.chase_anchor
            if not anchor or anchor[0]!=t['id'] or t['d']<anchor[1]-1:
                self.chase_anchor=(t['id'],t['d'],s['ticks'])
            elif t['d']>3 and s['ticks']-anchor[2]>=64:
                # A repeated fine turn into the same tree is not progress.
                self.chase_anchor=None
                self.search_path.clear()
                return emit(self.explore_land(s,p,(t['xyz'][0],t['xyz'][2])),'detour',t)
            if t['d']<.85:
                a='back'
            elif turn:
                a=turn
            elif aim and (t['d']<3.4 or abs(s['pitch']-t['pitch'])>16):
                a=aim
            elif t['d']<2.2:
                a='back' if s['stuck']<3 else 'forward_jump'
            elif s['stuck']>=2 and self.mem.last_macro in ('forward','forward_jump','sprint_jump'):
                a=self.approach_on_land(s,p,*[v-s[k] for v,k in zip(t['xyz'],'xyz')]) or 'forward_jump'
            elif t['d']>5 and not self._hazard_ahead(s,p):
                a='sprint_jump'
            else:
                a='forward_jump' if t['xyz'][1]-s['y']>1.25 else 'forward'
            return emit(a,'track' if a.startswith(('turn','look')) else 'approach',t,recovered=recovered)
        self.missed+=1
        if self.last_seen and self.missed<=5:
            t=self.last_seen
            dx,dy,dz=[v-s[k] for v,k in zip(t['xyz'],'xyz')]
            yaw,pitch,dist=target_angles(dx,dy,dz)
            a=self._turn_towards(s,yaw) or ('forward_jump' if dist>2.6 else 'back')
            return emit(a,'lost',history=t)
        if abs(s['pitch'])>15:
            return emit('look_level','scan')
        self.scan+=1
        # Scan once per new patch, not on a timer while boxed in at the same tree.
        if self.trace_origin is None or math.dist(self.trace_origin,(s['x'],s['z']))>=10:
            self.trace_origin=s['x'],s['z']
            self.next_scan=6
        if self.next_scan:
            self.next_scan-=1
            return emit('turn_right_big','scan')
        # Traverse connected land. Long clear stretches are useful for natural appetite.
        # Search around spawn even if the first tree drew us far from initial habitat.
        phase=(self.scan-1)//42
        angle=math.radians((phase*90)%360)
        radius=14+9*(phase//4)
        goal=(self.home[0]-radius*math.sin(angle),self.home[1]+radius*math.cos(angle))
        if math.hypot(s['x']-goal[0],s['z']-goal[1])<3:
            self.scan=(phase+1)*42
        a=self.explore_land(s,p,goal)
        if self.task.name=='eat' and a in ('forward','forward_jump') and not self._hazard_ahead(s,p):
            a='sprint_jump'
        return emit(a,'relocate')

    def light(self,s,p,tracker):
        # Long shafts can exhaust a wooden pick. Spend the initial four sticks on
        # two picks at the table, retaining planks to replenish sticks upon pickup.
        if not s['wooden_pickaxe'] and not tracker.collected['wooden_pickaxe']:
            if tracker.collected['log']<4 and s['ticks']<2000:
                return emit(self.chop_toward(s,p),'wood_chain')
            if s['log'] and s['planks']<16:
                return emit('craft_planks','wood_chain')
            if s['table_near'] and s['planks']>=3 and s['stick']>=2:
                return emit('craft_pickaxe','wood_chain')
        if (s['wooden_pickaxe']==1 and s['table_near'] and s['stick']==2
                and s['planks']>=5 and not self.spare_attempted):
            self.spare_attempted=True
            return emit('craft_pickaxe','reserve_pick')
        if not s['wooden_pickaxe'] or s['torch'] or s['coal']:
            a=self.mine_for_light(s,p,tracker)
            return emit(a,'finish' if s['coal'] or s['torch'] else 'wood_chain')
        if s['hand']!='wooden_pickaxe':
            return emit('equip_pickaxe','equip')
        # Prefer an uncovered shaft so that faces retain sunlight.
        wet=np.asarray(p['grid']).reshape(9,21,21)[:5,9:12,9:12]
        submerged=s['air']<300 or np.any(wet[3:,1,1]==7)
        if submerged:
            self.mine_steps=0
            self.exit_steps=0
            if s['pitch']>25:
                return emit('look_level','leave_water')
            return emit('forward_jump','leave_water')
        if not self.mine_steps and self.exit_steps<140:
            # Stop on an open patch before the first dig. Drifting under an adjacent
            # canopy mid-macro removes skylight from every deeper observation.
            self.exit_steps+=1
            if s['sky'] and self.mem.last_macro in ('forward','forward_jump','sprint_jump'):
                return emit('look_level','settle')
            if (not s['sky'] or s['light']<14 or np.isin(wet,(7,8)).any()
                    or abs(s['y']-round(s['y']))>.05 or np.any(wet[:3,1,1]==1)):
                return emit(self.explore_land(s,p),'seek_daylight')
        self.mine_steps+=1
        result=self.coal_observation(s,p,self.mem.last_macro)
        if result.get('ore_removed'):
            self.drop_site=result['cell'],s['ticks']
        self.ore_target=None
        grid=np.asarray(p['grid']).reshape(9,21,21)
        ray=p.get('ray') or {}
        cell=aimed_block(s,p)
        if cell and ray['type']=='coal_ore':
            self.ore_target=cell,s['ticks'],s['coal']
            return emit('chop','mine_coal',cell=cell,observed=result)
        drops=list(targets(s,p,self.packet,['coal']))
        if drops:
            t=min(drops,key=lambda t:t['d'])
            return emit(self._turn_towards(s,t['yaw']) or 'forward','coal_drop',t,observed=result)
        if self.drop_site and s['ticks']-self.drop_site[1]<112:
            site=self.drop_site[0]
            yaw,angle,dist=target_angles(*(v+.5-s[k] for v,k in zip(site,'xyz')))
            a=self._turn_towards(s,yaw) or ('look_down' if s['pitch']<30 else 'forward')
            if s['stuck']>3 and ray.get('type') in ('stone','dirt'):
                a='chop'
            return emit(a,'check_drop',history=site,observed=result)
        # Do not let buried veins choose a heading. Only an exposed current face may interrupt
        # the fixed clockwise shaft scan. Ray must independently confirm before tagging ore.
        seen=[]
        for pt in self._blocks(p,('coal_ore',),s):
            c=self._key(s,pt)
            xyz=[v+.5 for v in c]
            v=project(s,p,xyz,c)
            if v: seen.append(dict(v,name='coal_ore',xyz=xyz))
        if seen:
            t=min(seen,key=lambda x:x['d'])
            a=self._turn_towards(s,t['yaw']) if t['d']>.45 else None
            a=a or self._pitch_towards(s,t['pitch'],8)
            if not a:
                a='forward' if t['d']>3.2 else 'chop' if ray.get('type') in ('dirt','stone') else 'back'
            return emit(a,'align_ore',t)
        # Starting a fresh swing after every camera sweep resets breaking progress on hard blocks.
        raw=(self.packet.get('los') or {}).get('type')
        if raw in ('iron_ore','gold_ore','redstone_ore','lapis_ore') and s['pitch']>70 and self.iron_hits<5:
            self.iron_hits+=1
            return emit('chop','hard_block',cell=cell,raw=raw)
        if raw not in ('iron_ore','gold_ore','redstone_ore','lapis_ore'):
            self.iron_hits=0
        if self.mem.last_macro=='dig_down':
            self.sweeps=6 if s['light']>=8 else 3
        if self.sweeps:
            if s['pitch']>10:
                return emit('look_level','survey')
            self.sweeps-=1
            return emit('turn_right_big','survey')
        # Open a shallow second face after cobble, before moving deeper.
        if s['cobblestone'] and self.branch<2 and s['y']>50:
            self.branch+=1
            if ray.get('type') in ('dirt','stone'):
                return emit('chop','tunnel',cell=cell)
        if (s['y']>18 and not np.isin(wet[:3],(7,8)).any()
                and all(v not in (1,7,8) for v in grid[:3,10,10])):
            return emit('dig_down','sample_layer')
        # Cavity or low altitude. Excavate only the currently observed tunnel face.
        self.mine_heading=round(s['yaw']/90)*90 if self.mine_heading is None else self.mine_heading
        if self.mine_steps%36==0:
            self.mine_heading=wrap(self.mine_heading+90)
        turn=self._turn_towards(s,self.mine_heading)
        if turn: return emit(turn,'tunnel')
        # Check both head and foot cells and a solid landing *before* taking a step.
        # A center ray looking over a pit does not certify the floor.
        dx=-round(math.sin(math.radians(self.mine_heading)))
        dz=round(math.cos(math.radians(self.mine_heading)))
        self.tunnel_steps+=1
        col=grid[:,10+dz,10+dx]
        if any(grid[2,10+dz*k,10+dx*k] in (1,7,8) for k in (1,2)) or any(col[h] in (7,8) for h in (3,4)):
            self.mine_heading=wrap(self.mine_heading+90)
            return emit('turn_right_big','avoid_edge')
        if col[4]!=1:
            if abs(s['pitch'])>10: return emit('look_level','tunnel')
            return emit('chop','tunnel',cell=cell)
        if col[3]!=1:
            if s['pitch']<40: return emit('look_down','check_floor')
            return emit('chop','tunnel',cell=cell)
        if abs(s['pitch'])>12: return emit('look_level','tunnel')
        return emit('forward','tunnel')
