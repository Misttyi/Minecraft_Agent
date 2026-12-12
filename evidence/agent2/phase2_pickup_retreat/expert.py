"""Remaining capabilities only; never generates ordinary tree-harvest labels."""
import math
import numpy as np
from evidence.agent2.phase2_expert_followup.corrections import project,forward_path
from evidence.agent2.phase0_v2_supplement.controller import target_angles,wrap,sight_cells,block_at,Expert
from mc_rl.macros import MACRO_INDEX
HOSTILES=('Skeleton','Zombie','Creeper','Spider')

def pickup_path(s,priv):
    action=forward_path(s,priv)
    if action:return action
    # One-block step requires the two cells above its top to be air. A solid
    # ceiling in the THIRD cell limits jump apex but still leaves 2m standing
    # headroom for the 1.8m player. Real02 terminal was rejected only here.
    grid=np.asarray(priv['grid']).reshape(9,21,21);yaw=math.radians(s['yaw']);feet=math.floor(s['y']+.01)
    solid=(2,4,5,6,9);jump=False
    for distance in (.3,.6,.9,1.2,1.5):
        for side in (-.28,0,.28):
            x=math.floor(s['x']-math.sin(yaw)*distance+math.cos(yaw)*side);z=math.floor(s['z']+math.cos(yaw)*distance+math.sin(yaw)*side)
            c={y:block_at(grid,s,(x,y,z)) for y in range(feet-2,feet+4)}
            if c[feet] in solid:
                if c[feet+1]!=1 or c[feet+2]!=1 or c[feet+3] not in (1,)+solid:return None
                jump=True
            elif c[feet]==1 and c[feet+1]==1:
                if c[feet-1] not in solid and not(c[feet-1]==1 and c[feet-2] in solid):return None
            else:return None
    return 'forward_jump' if jump else 'forward'

def entity_roi(s,priv,pov,e,item=False):
    point=[e['dx'],e['dy']+(.2 if item else .9),e['dz']]
    p=project(s,point)
    if p is None or not(1<=p[0]<=62 and 1<=p[1]<=62):return None
    half=.35 if item else .4;height=.35 if item else .85
    corners=[project(s,[point[0]+x,point[1]+y,point[2]+z]) for x in (-half,half) for y in (-height,height) for z in (-half,half)]
    if any(c is None for c in corners):return None
    x0=max(0,int(math.floor(min(c[0] for c in corners))));x1=min(63,int(math.ceil(max(c[0] for c in corners))))
    y0=max(0,int(math.floor(min(c[1] for c in corners))));y1=min(63,int(math.ceil(max(c[1] for c in corners))))
    if x1-x0<2 or y1-y0<(2 if item else 3):return None
    yaw,pitch,dist=target_angles(*point);grid=np.asarray(priv['grid']).reshape(9,21,21)
    ray_length=math.sqrt(dist*dist+(1.62-point[1])**2)
    for cell,d in sight_cells(s,yaw,pitch,max(0,ray_length-.35)):
        if block_at(grid,s,cell)!=1:return None
    crop=np.asarray(pov[y0:y1+1,x0:x1+1],float)
    if crop.max()<35 or np.percentile(crop,90)-np.percentile(crop,10)<18:return None
    if item:
        r,g,b=crop.reshape(-1,3).T
        evidence=((r>g*1.08)&(g>b*1.05)&(r>40))|((np.maximum.reduce([r,g,b])-np.minimum.reduce([r,g,b])<20)&(r>65))
        if evidence.sum()<3:return None
    return dict(box=[x0,y0,x1,y1],centre=p,point=point,kind='item_search_roi' if item else 'hostile_search_roi',
        manual_review_required=True,semantics_not_certified_by_geometry=True)

def pickup(s,priv,pov,mask,condition,continuation=False):
    out=dict(action=None,reason=None,target=None,kind='pickup',roi=None)
    entities=[e for e in priv.get('entities',[]) if e['name'] in ('log','log2') and math.hypot(e['dx'],e['dz'])<=5]
    out['typed_drops']=len(entities)
    if not entities:out['reason']='no_typed_log_drop';return out
    if not continuation and condition not in ('goal:gathering','gathering/pickup'):
        out['reason']='condition_not_pickup_compatible';return out
    candidates=[]
    for e in entities:
        roi=entity_roi(s,priv,pov,e,True)
        if roi or continuation:candidates.append((math.hypot(e['dx'],e['dz']),e,roi))
    if not candidates:out['reason']='drop_not_pixel_reviewable';return out
    _,e,roi=min(candidates,key=lambda x:x[0]);point=[e['dx'],e['dy']+.2,e['dz']]
    out.update(target=point,roi=roi,entity=e)
    yaw,pitch,dist=target_angles(*point);action=Expert._turn_towards(None,s,yaw)
    if action is None:action=pickup_path(s,priv)
    if action is None:out['reason']='no_safe_pickup_corridor';return out
    if not mask[MACRO_INDEX[action]]:out['reason']='masked_pickup_action';return out
    out.update(action=action,reason='current_drop_candidate' if roi else 'continuation_hidden_item_diagnostic_only')
    return out

def retreat(s,priv,pov,mask,continuation=False):
    out=dict(action=None,reason=None,target=None,kind='retreat',roi=None,routes=[])
    hostiles=[e for e in priv.get('entities',[]) if e['name'] in HOSTILES]
    out['hostiles']=len(hostiles)
    near=[e for e in hostiles if math.hypot(e['dx'],e['dz'])<=8]
    visible=[(e,entity_roi(s,priv,pov,e)) for e in near]
    visible=[x for x in visible if x[1]]
    out['visible_hostiles']=len(visible)
    if not continuation and not visible:out['reason']='no_reviewable_visible_threat';return out
    if not near:
        out.update(action='noop' if mask[MACRO_INDEX['noop']] else None,reason='separation_wait');return out
    e,roi=min(visible,key=lambda p:math.hypot(p[0]['dx'],p[0]['dz'])) if visible else (min(near,key=lambda e:math.hypot(e['dx'],e['dz'])),None)
    point=[e['dx'],e['dy']+.9,e['dz']];out.update(target=point,roi=roi,entity=e)
    # First proposal uses only routes within the CURRENT 130-degree view.
    # After takeover, hidden positions remain diagnostics, never new labels.
    for delta in (0,-60,60):
        heading=wrap(s['yaw']+delta);probe=dict(s,yaw=heading);action=forward_path(probe,priv)
        yaw=math.radians(heading);dx=-math.sin(yaw);dz=math.cos(yaw)
        away=min(-(dx*h['dx']+dz*h['dz'])/max(.01,math.hypot(h['dx'],h['dz'])) for h in near)
        out['routes'].append(dict(delta=delta,heading=heading,path_action=action,separation_dot=away))
    safe=[r for r in out['routes'] if r['path_action'] and r['separation_dot']>=0]
    if not safe:
        # A visible threat may be directly ahead. Inspect the escape side by
        # turning in place; do NOT walk into an unverified route. Runtime stops
        # after four such stationary inspections. This is validation-only until
        # the entire escape is observed, not a certified route-selection label.
        turns=[r for r in out['routes'] if r['delta'] and r['path_action']]
        if turns:
            best=max(turns,key=lambda r:r['separation_dot'])
            action='turn_left_big' if best['delta']<0 else 'turn_right_big'
        else:
            away=wrap(target_angles(*point)[0]+180)
            action=Expert._turn_towards(None,s,away) or 'turn_right_big'
        out.update(action=action if mask[MACRO_INDEX[action]] else None,
            reason='inspect_escape_direction_without_walking',route_label_eligible=False)
        return out
    best=max(safe,key=lambda r:(r['separation_dot'],-abs(r['delta'])))
    action=best['path_action'] if best['delta']==0 else ('turn_left_big' if best['delta']<0 else 'turn_right_big')
    if not mask[MACRO_INDEX[action]]:out['reason']='masked_escape_action';return out
    out.update(action=action,reason='visible_threat_known_route' if roi else 'continuation_hidden_threat_diagnostic_only',escape_route=best)
    return out

def pickup_failure(student,q,s,priv,history):
    if not q['action'] or q['action']==student:return None
    if student=='chop' and not priv.get('ray'):return 'student_air_chop_with_current_log_drop'
    turns={'turn_left':-15,'turn_right':15,'turn_left_big':-60,'turn_right_big':60}
    if student in turns:
        err=wrap(target_angles(*q['target'])[0]-s['yaw'])
        if abs(wrap(err-turns[student]))>abs(err)+5:return 'student_turn_away_from_current_log_drop'
    if len(history)>=2 and all(h.get('drop_visible') and h.get('unproductive_action') and h['log_delta']==0 and h['displacement']<.15 for h in history[-2:]):
        return 'two_executed_no_progress_macros_with_drop_now_visible'
    return None

def retreat_failure(student,q,s,history):
    if not q['action'] or q['action']==student or not q.get('roi'):return None
    moves=('forward','forward_jump','back','sprint_jump')
    stalled=len(history)>=2 and all(h['action'] in moves and h['displacement']<.15 for h in history[-2:])
    damaged=len(history)>=1 and history[-1]['life_delta']<0
    return 'visible_threat_after_blocked_moves' if stalled else 'visible_threat_after_actual_damage' if damaged else None
