"""Bounded expert correction primitives, separate from the frozen rollout teacher.

Existing geometry provides candidates and occlusion checks, NOT a claim of pixel
recognition. Every executed candidate still needs original-POV human review and
observed progress before use as a training label. No autonomous search labels,
hidden target history or changes to Agent3 collector/Manager are introduced.
"""
import math
import numpy as np
from evidence.agent2.phase0_v2_supplement.controller import (
    target_angles,wrap,sight_cells,block_at,REACH,Expert)
from mc_rl.macros import MACRO_INDEX

def visible_candidate(state,priv,point,block=False):
    yaw,pitch,dist=target_angles(*point)
    # A narrow central cone is deliberately conservative; actual POV verification
    # remains mandatory, especially for small item sprites and dark scenes.
    if abs(wrap(yaw-state['yaw']))>25 or abs(pitch-state['pitch'])>25:return False
    raw=(priv or {}).get('grid')
    if raw is None or np.asarray(raw).size!=3969:return False
    grid=np.asarray(raw).reshape(9,21,21)
    target=tuple(math.floor(state[k]+v) for k,v in zip(('x','y','z'),point))
    reach=math.sqrt(dist*dist+(1.62-point[1])**2)
    for cell,d in sight_cells(state,yaw,pitch,reach):
        code=block_at(grid,state,cell)
        if cell==target:return bool(code==2) if block else code==1
        if code!=1:return False  # includes leaves and unknown/out-of-grid
    return False

def clear_forward(state,priv):
    raw=(priv or {}).get('grid')
    # EpisodeMemory counts ALL stationary boundaries, including successful turns
    # and chops. Actual recorded states 01/7..9 have high stuck but a clear path.
    # The bounded validation window handles repeated failure; do not treat this
    # counter alone as evidence that walking is blocked.
    if raw is None:return False
    if abs(state['y']-round(state['y']))>.05:return False
    grid=np.asarray(raw).reshape(9,21,21);angle=math.radians(state['yaw'])
    for distance in (.4,.8,1.2):
        x=state['x']-math.sin(angle)*distance;z=state['z']+math.cos(angle)*distance
        for side in (-.3,0,.3):
            cell=(math.floor(x+math.cos(angle)*side),math.floor(state['y']),math.floor(z+math.sin(angle)*side))
            if block_at(grid,state,cell)!=1 or block_at(grid,state,(cell[0],cell[1]+1,cell[2]))!=1:return False
            if block_at(grid,state,(cell[0],cell[1]-1,cell[2])) not in (2,4,5,6,9):return False
    return True

class CorrectionExpert:
    """Stateless proposal: no attempts/blacklist/chops/wander RNG across queries."""
    def query(self,state,priv,pov,mask,condition):
        result=dict(action=None,condition=condition,eligibility='diagnostic',
            reason=None,target=None,requires_pov_review=True,kind=None)
        if np.asarray(pov).shape!=(64,64,3):result['reason']='invalid_public_pov';return result
        if condition not in ('goal:gathering','gathering/locate','gathering/harvest','gathering/pickup'):
            result['reason']='capability_not_validated';return result
        if state['air']<290 or state['life']<8:
            result['reason']='unsafe_to_intervene';return result
        # Visible typed log drops first. Meat semantics and the frozen teacher
        # remain untouched. This never invents a log identity for generic item.
        drops=[(e['dx'],e['dy']+.15,e['dz']) for e in (priv or {}).get('entities',[]) if e['name'] in ('log','log2')]
        candidates=[p for p in drops if visible_candidate(state,priv,p)]
        kind='log_drop'
        if not candidates:
            kind='log_block'
            candidates=[p for p in (priv or {}).get('logs',[]) if -.5<=p[1]<=3.6 and visible_candidate(state,priv,p,True)]
        if not candidates:result['reason']='no_current_view_unoccluded_target';return result
        point=min(candidates,key=lambda p:math.hypot(p[0],p[2])+.6*abs(p[1]-1))
        yaw,pitch,dist=target_angles(*point)
        action=Expert._turn_towards(None,state,yaw)
        ray=(priv or {}).get('ray') or {}
        if action is None:
            if kind=='log_block' and ray.get('hit')=='block' and ray.get('type')=='log' and ray.get('distance',99)<=REACH:
                action='chop'
            elif kind=='log_block' and dist<=2.4:
                action=Expert._pitch_towards(None,state,pitch)
                if action is None:result['reason']='near_target_without_confirmed_ray';return result
            elif clear_forward(state,priv):action='forward'
            else:result['reason']='forward_path_or_progress_unverified';return result
        if not bool(mask[MACRO_INDEX[action]]):result['reason']='masked_action';return result
        result.update(action=action,reason='current_view_geometry_candidate_not_pixel_certification',target=list(point),kind=kind)
        return result
