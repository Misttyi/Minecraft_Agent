"""V14: task-local visual correction of V13. The frozen actor is unchanged."""
import math
from types import MappingProxyType

from mc_rl import agent4_v13 as old
from mc_rl.agent4_v14_vision import fleece, surface

WEIGHT,SHA256,resolution=old.WEIGHT,old.SHA256,old.resolution
CHANGED=('hunt','eat')
BASE=old.ROUTES
ROUTES=MappingProxyType({k:'v14' if k in CHANGED else v for k,v in BASE.items()})


def load_agent(task='survive_day'):
    agent=old.load_agent(task)
    if task in CHANGED:
        if type(agent) is not old.Food:
            raise TypeError('Expected V13 food controller')
        agent.__class__=Food
        agent.reset()
    return agent


class Food(old.Food):
    _contact=('last_contact_rgb','contact_white','contact_pig','flash',
              'pick_steps','strike_tick','last_attack')

    def protected(self,log):
        t=self.mem.ticks
        return (t<self.chase_end or t-self.impact_at<=72 or
                log.get('hit_age') is not None or log.get('red_feedback') or
                (self.pending=='attack' and self.flash and t-self.strike_tick<=24))

    def observe_prey(self,s,log):
        prev=self.prey
        q=super().observe_prey(s,log)
        t=self.mem.ticks
        if self.protected(log) or t<self.confirm_until or t<self.drop_until:
            return q
        if q:
            obstacle=surface(self.native,s,q['x'],q['y'])
            if not obstacle:
                return q
            log['decoy']=obstacle
            self.prey=None
            log.pop('visual_target',None)
        if t-self.strike_tick<=48 or s['hand']!='wooden_sword':
            return None
        hints=fleece(self.native,s)
        if not hints:return None
        c=hints[0]
        az,el=old.bearing(s,c['x'],c['y'])
        paired=bool(prev and prev['kind']=='sheep' and t-prev['time']<=40 and
                    math.dist(prev['pos'],s['pos'])<=8 and
                    abs(old.angle(az-prev['az']))<33 and abs(el-prev['el'])<28)
        q=dict(c,az=az,el=el,time=t,pos=tuple(s['pos']),paired=paired,
               lead=0.,seen=prev['seen']+1 if paired else 1)
        self.prey=q
        self.prey_misses=0
        log['wool_hint']=True
        log['visual_target']={k:q[k] for k in ('kind','x','y','w','h','seen','paired')}
        return q

    def obstruction(self,s,log):
        if self.protected(log):return None
        return surface(self.native,s)

    def hunt(self,s,obs,log):
        contact=tuple(getattr(self,k) for k in self._contact)
        positions=self.strike_positions.copy()
        result=super().hunt(s,obs,log)
        if result[0]!='attack' or s['hand']!='wooden_sword':return result
        block=self.obstruction(s,log)
        if not block:return result
        # A rejected proposal was never sent. Don't invent impact or cooldown.
        for k,v in zip(self._contact,contact):setattr(self,k,v)
        self.strike_positions=positions
        self.sight=self.lock=None
        self.focus_run=0
        log.update(proposed_v13=result[0],obstruction=block,gate='redirect',veto=block)
        q=self.prey
        if (q and q['time']==self.mem.ticks and math.hypot(q['x'],q['y'])>1.25
                and not surface(self.native,s,q['x'],q['y'])):
            log['v14']='aim_beside_block'
            return self.aim_delta(s,old.angle(q['az']-s['yaw']),q['el']-s['pitch'],
                                  'hunting/track',55)
        self.prey=None
        log['v14']='leave_'+block
        # No blacklisting or attack delay, reconsider on the next view.
        self.fine=(float(max(-30,min(30,-s['pitch']))),55.)
        return 'turn_right_big','goal:navigation'
