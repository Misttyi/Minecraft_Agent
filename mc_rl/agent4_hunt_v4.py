"""V4: veto dubious hunting strikes before the action distribution is resolved."""
import numpy as np

from mc_rl.agent3_final import Final, Target
from mc_rl.agent4_shelter_v3 import AdaptiveFinal
from mc_rl.macros import MACRO_INDEX


def birch_band(pov, dx, dy):
    """Near-neutral tall strip crossing the reticle/peak. No global white-pixel veto."""
    rgb = np.asarray(pov, dtype=np.int16)
    x = int(round(31.5 + 2 * np.clip(dx, -1.5, 1.5)))
    y = int(round(31.5 + 2 * np.clip(dy, -1.5, 1.5)))
    tile = rgb[y-16:y+9, x-7:x+8]
    gray = tile.mean(2)
    neutral = (np.ptp(tile, axis=2) <= 19) & (gray >= 62) & (gray < 213)
    # Two adjacent light columns, with short gaps permitted for bark marks.
    pairs = neutral[:, :-1] & neutral[:, 1:]
    for col in range(4, 10):
        mask = pairs[:,col]
        if not mask[13:19].any():
            continue
        # A small distant trunk can be just a few pixels across.
        line=neutral[:,col:col+2].any(1)
        for start in range(7,16):
            if (line[start:start+9].all() and mask[start:start+9].sum()>=6
                    and np.median(neutral[start:start+9].sum(1))<=5):
                return True
        for start in range(5,16):
            window = mask[start:start+10]
            if window.sum()<8 or not window[:2].any() or not window[-2:].any():
                continue
            # Thin column or a large face continuing far above the center.
            width = neutral[start:start+10].sum(1)
            if np.median(width)<=7 or mask[:14].sum()>=10 or mask.sum()>=12:
                return True
    return False


def check_strike(pov, grid, confirmed, repeat=False):
    if grid is None or grid[5]!=1:
        return 'missing_target'
    peak,x,y,advice,mid=grid[:5]
    if birch_band(pov,x,y):
        return 'birch'
    if advice!='attack':
        return 'respect_advice'
    if max(abs(x),abs(y))>1 or mid<=1.45 or peak<=2.85:
        return 'realign'
    if not confirmed:
        return 'verify_view'
    if repeat:
        return 'repeat_check'
    return 'allow'


class ConfirmedHunt(AdaptiveFinal):
    def reset(self):
        super().reset()
        self.hunt_frame=None
        self.hunt_time=-1000
        self.hunt_turns=0
        self.hunt_detour=-1
        self.hunt_direction=1

    def hunt(self,s,obs,log):
        t=self.mem.ticks
        # V3 books a strike while proposing it. Keep only accepted attempts.
        last=self.last_attack
        positions=self.strike_positions.copy()
        self.hit_time=-1000
        action,route=super().hunt(s,obs,log)
        self.hit_time=-1000
        grid=log.get('grid')
        if action!='attack':
            if (t==self.hunt_detour and self.pending in ('turn_left_big','turn_right_big')
                    and route in ('hunting/track','goal:hunting') and not self.blocked
                    and s['air']>=300 and t>=self.dry and not self.target.confirmed
                    and (not grid or grid[0]<2.85)):
                log['veto']=self.note='pass_trunk'
                return 'forward','hunting/approach'
            return action,route

        patch=obs['pov'][26:38,26:38].astype(np.int16)
        repeat=(self.hunt_frame is not None and t-self.hunt_time<=40
                and np.abs(patch-self.hunt_frame).mean()<8)
        reason=check_strike(obs['pov'],grid,self.target.confirmed,repeat)
        if s['air']<300 or t<self.dry:
            reason='water'
        if not obs['mask'][MACRO_INDEX['attack']]:
            reason='masked'
        log['gate']=reason
        if reason=='allow':
            self.hunt_frame=patch
            self.hunt_time=t
            self.hunt_turns=0
            self.note='verified_attempt'
            return action,route

        self.last_attack=last
        self.strike_positions=positions
        self.extra_pickup=False
        log['veto']=self.note='v4_'+reason
        if reason=='water':
            return 'forward_jump','recovery/leave_water'
        self.hunt_turns=self.hunt_turns+1 if self.pending in (
            'turn_left','turn_right','look_down','look_up','sneak') else 0
        if reason in ('birch','missing_target','masked') or self.hunt_turns>=4:
            self.lock=None
            self.target=Target()
            self.reorient.clear()
            self.focus=0
            self.hunt_turns=0
            # Continue turning in one direction on repeated rejects at a trunk.
            if t-self.hunt_detour>64:
                self.hunt_direction=-1 if grid and grid[1]>0 else 1
            self.hunt_detour=t+8
            return ('turn_right_big' if self.hunt_direction>0 else 'turn_left_big'),'goal:hunting'
        _,x,y,advice,_=grid[:5]
        pitch=s.get('pitch') or 0
        if reason=='respect_advice':
            if advice in ('turn_right','turn_left','look_up','look_down'):
                if (advice=='look_up' and pitch<=-45) or (advice=='look_down' and pitch>=60):
                    advice='look_level'
                return advice,'hunting/track'
        if reason=='realign':
            if abs(x)>1 and abs(x)>=abs(y):
                return ('turn_right' if x>0 else 'turn_left'),'hunting/track'
            if abs(y)>1 and -45<pitch<60:
                return ('look_down' if y>0 else 'look_up'),'hunting/track'
        if reason=='verify_view' and self.pending!='sneak':
            return 'sneak','hunting/track'
        # Short step to change range before trying again. Normal pursuit is unchanged.
        return ('forward_jump' if self.blocked else 'forward'),'hunting/approach'


def guarded(agent):
    if not isinstance(agent,Final):
        raise TypeError('Expected Agent 3 Final')
    agent.__class__=ConfirmedHunt
    agent.reset()
    return agent
