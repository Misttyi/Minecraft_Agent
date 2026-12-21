"""V12. V11 dusk and V8 remaining routes, with two isolated food tasks."""
from types import MappingProxyType
import math
import numpy as np

from mc_rl import agent4_v8 as v8, agent4_v11 as v11
from mc_rl.agent4_v5 import Specialist, angle
from mc_rl.agent4_v5_vision import blocks, components
from mc_rl.agent4_shelter_v2 import water_view

CHANGED = ('hunt', 'eat')
WEIGHT, SHA256, resolution = v8.WEIGHT, v8.SHA256, v8.resolution
BASE = MappingProxyType({**v8.ROUTES, 'nightfall': v11.ROUTES['nightfall']})
ROUTES = MappingProxyType({k: 'v12' if k in CHANGED else r for k,r in BASE.items()})


def load_agent(task='survive_day'):
    if task == 'nightfall':
        return v11.load_agent(task)
    agent = v8.load_agent(task)
    if task in CHANGED:
        if type(agent) is not Specialist:
            raise TypeError('Expected V8 food specialist')
        agent.__class__ = Food
        agent.reset()
    return agent


def white_count(rgb):
    h = len(rgb)
    a = rgb[h*9//32:h*23//32,h*15//64:h*49//64]
    return int(((np.ptp(a,axis=2)<30) & (a.min(2)>185)).sum())


def evidence(rgb, confirmed=False):
    """A live pink silhouette, or a small item supported by a separate cue.
    Drop coordinates are image offsets in the 64x64 projection.
    """
    a = blocks(rgb)
    r,g,b = a.transpose(2,0,1)
    pink = (r>73)&(r>1.14*g)&(b>=.80*g)&(r>1.07*b)&(b>28)
    red = (r>70)&(r>1.52*g)&(r>1.3*b)&(b>15)
    white = (np.ptp(a,axis=2)<31)&(a.mean(2)>111)
    live,items = [],[]
    for x,y,u,v,n in components(pink | red):
        w,h = u-x,v-y
        dx,dy = (x+u)/2-32,(y+v)/2-32
        cut = np.s_[y:v,x:u]
        color = a[cut][(pink|red)[cut]].mean(0)
        R,G,B = map(float,color)
        if (n>=7 and h>=3 and w>=3 and B>=.85*G and R>=1.34*G
                and abs(dx)<17 and -15<dy<11 and R>99 and B>55):
            live.append((abs(dx)+abs(dy),dx,dy,w,h))
        if y<29 or v>56 or w<2 or h<2 or w>12 or h>9 or n>65 or n<.32*w*h:
            continue
        # Reject flower reds, vertical lava and the orange spill at its base.
        patch = np.s_[max(0,y-6):v+6,max(0,x-7):u+7]
        rr,gg,bb = a[patch].transpose(2,0,1)
        if G<28 or B<.68*G or (R>170 and G<55) or ((rr>115)&(gg>40)&(bb<.53*gg)&(rr>1.5*gg)).sum()>=6:
            continue
        pale = R>=100 and 1.13*G<R<1.34*G and B>=.83*G and n>=6
        dark = R>=78 and R>=1.36*G and B>=.72*G and n<=29
        if not (pale or dark) or (dark and y<31):
            continue
        if h>=3 and w>=3 and B>=.85*G and R>=1.34*G and R>99 and B>55 and dy<11 and n>=7:
            continue
        # A separate neutral component on the ground can accompany mutton.
        wool = False
        if not confirmed and dark and 36<=y<=49 and n<=12 and R>1.85*G:
            # Keep the edge of the frame when the wool is partly off screen.
            for l,t,right,bottom,count in components(np.pad(white,((0,0),(3,3)))):
                l,right=l-3,right-3
                gap = max(l-u,x-right)
                if 0<=gap<=6 and abs((bottom+t-y-v)/2)<4 and 3<=count<=20 and bottom-t<=5:
                    wool=True
                    break
        if not confirmed and not wool:
            continue
        # An isolated, red, compact patch cannot by itself prove a kill.
        if not pale and B>.85*G and R>135 and n>=9 and dy<3:
            continue
        items.append((abs(dx)*.18+abs(dy-5)*.1-min(20,n)*.20,
                      dx,dy,'poultry' if pale else 'wool_pair' if wool else 'meat'))
    return min(live,default=None), min(items,default=None)


class Food(Specialist):
    def reset(self):
        super().reset()
        self.drop_until = self.drop_cooldown = self.confirm_until = -1
        self.drop_az = None
        self.blind_steps = 0
        self.prev_stock = self.prev_xp = None
        self.contact_white = 0
        self.contact_pig = False
        self.pig_until = -1
        self.pending_pair = None
        self.cue = None

    def disarm(self,t):
        self.drop_until = self.loot_until = self.confirm_until = self.pig_until = -1
        self.drop_az = self.pending_pair = None
        self.blind_steps = self.pick_steps = 0
        self.drop_cooldown = t+24
        self.cue = None

    def _choose_phase1(self,d,obs,s,log):
        t = self.mem.ticks
        xp = s.get('xp')
        if self.prev_stock is not None and s['meat']>self.prev_stock:
            log['loot_gain'] = s['meat']-self.prev_stock
            self.disarm(t)
        elif (xp is not None and self.prev_xp is not None and xp>self.prev_xp
              and 0<t-self.strike_tick<=96 and t>=self.drop_cooldown):
            self.confirm_until,self.cue = t+72,'xp'
        self.prev_stock,self.prev_xp = s['meat'],xp
        if d.skill_id=='combat' or d.phase_id in ('leave_water','restore_air') or s['air']<300:
            self.disarm(t)
        return super()._choose_phase1(d,obs,s,log)

    def pursue_item(self,s,obs,log):
        t = self.mem.ticks
        dt = t-self.strike_tick
        if t<max(self.drop_cooldown,self.dry) or s['air']<300 or s['life']<7:
            return None
        if self.drop_az is not None and t>=self.drop_until:
            self.disarm(t)
            return None
        if water_view(obs['pov']):
            return None
        live,item = evidence(self.native,t<self.confirm_until)
        # A hurt flash alone means contact. Allow normal reacquisition and
        # consecutive strikes while the animal is moving or still in view.
        if (self.flash and 16<=dt<=36 and self.contact_pig and live
                and t>=self.confirm_until):
            self.pig_until = t+24
        if t<self.pig_until and live and t>=self.confirm_until:
            log['v12']='live_target'
            log['live_xy']=list(live[1:3])
            return None
        if (self.flash and 18<=dt<=40 and not live and
                white_count(self.native)>self.contact_white+85 and t>=self.confirm_until):
            self.confirm_until,self.cue = t+40,'particles'
            live,item = evidence(self.native,True)
        if t<self.confirm_until:
            log['kill_cue'] = self.cue
        if item:
            _,x,y,kind = item
            heading = s['yaw']+math.degrees(math.atan(x/14.92))
            log.update(drop_xy=[x,y],drop_kind=kind)
            if self.drop_az is not None and abs(angle(heading-self.drop_az))>32:
                item=None
            elif kind=='wool_pair' and self.drop_az is None:
                p=self.pending_pair
                self.pending_pair=(t,heading)
                if not p or t-p[0]>24 or abs(angle(heading-p[1]))>17:
                    if abs(x)>7:
                        log['v12']='inspect_pair'
                        return self.aim_delta(s,angle(heading-s['yaw']),0,'hunting/track',54)
                    return None
        if item:
            if self.drop_az is None:
                self.drop_until=t+48
                self.sight=self.lock=None
            self.drop_az=heading
            self.blind_steps=0
        elif self.drop_az is None:
            return None
        else:
            self.blind_steps+=1
            if self.blind_steps>1 or (live and t>=self.confirm_until):
                self.disarm(t)
                return None
        turn=angle(self.drop_az-s['yaw'])
        log['veto']='verified_pickup'
        if abs(turn)>13:
            log['v12']='face_drop'
            return self.aim_delta(s,turn,0,'hunting/track',58)
        log['v12']='collect'
        self.fine=(float(np.clip(15-s['pitch'],-10,10)),turn)
        return ('forward_jump' if self.blocked else 'forward'),'hunting/pickup'

    def hunt(self,s,obs,log):
        t=self.mem.ticks
        cmd=self.pursue_item(s,obs,log)
        if cmd is not None:
            return cmd
        # Prevent the old red-only pickup interrupt, preserving the V8
        # attack gate, approach, camera control, and sampled movement.
        self.loot_pause=t+1
        result=super().hunt(s,obs,log)
        if result[0]=='attack':
            self.contact_white=white_count(self.native)
            self.contact_pig=evidence(self.native)[0] is not None
            log['v12']='strike'
        elif log.get('v12')=='live_target' and log.get('v5') in ('pickup','reacquire','search'):
            dx,dy=log['live_xy']
            self.fine=None
            if max(abs(dx),abs(dy))>1.8:
                return self.aim_delta(s,math.degrees(math.atan(dx/14.92)),
                                      math.degrees(math.atan(dy/14.92)),'hunting/track')
            return 'forward','hunting/approach'
        return result
