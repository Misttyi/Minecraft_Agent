"""Training-only reward and weak teacher targets. No privileged inputs to the policy."""
from mc_rl.macros import MACRO_INDEX
from mc_rl.phase2_dagger.conditions import validate_current_proposal
from mc_rl.privileged import extract
from evidence.agent2.phase2_expert_followup.corrections import project, forward_path
from evidence.agent2.phase0_v2_supplement.controller import target_angles, wrap

def score_transition(tracker,state,action,dt,raw,terminal):
    priv=extract(raw)
    before=tracker.reward_parts.get('approach',0.)
    reward,new=tracker.update(state,action,dt,priv,final=terminal)
    delta=tracker.reward_parts.get('approach',0.)-before
    return reward,new,delta

def verified(name,q,priv,row,pov,seen,tick):
    # Preserve upstream filters. Only the first action on the student's current frame is eligible.
    ok,why=validate_current_proposal(name,q,priv,row)
    if not ok:return -1,why
    action=q['action']
    if q.get('kind')=='restore_air':return MACRO_INDEX[action],'restore_air'
    if q.get('kind')!='log_block' or q.get('reason')!='calibrated_pixel_supported_candidate':
        return -1,'unverified_target'
    evidence=q.get('pixel_evidence') or {}
    visible=evidence.get('visible_pixels',0)
    if visible<20 or evidence.get('bark_pixels',0)<max(12,.45*visible):return -1,'weak_pixels'
    s=row['state_before']
    if s['life']<8 or s['air']<290 or (s['wooden_pickaxe'] and s['wooden_sword']):
        return -1,'unsafe_or_equipped'
    target=q['target']
    pos=project(s,target)
    if pos is None:return -1,'behind'
    u,v,_=pos
    if not (2<=u<=61 and 2<=v<=61):return -1,'edge'
    # Recheck central target texture using only the pre-action observation.
    x,y=round(u),round(v)
    patch=pov[y-2:y+3,x-2:x+3].astype(float)
    r,g,b=patch.transpose(2,0,1)
    if ((r>1.12*g)&(g>1.1*b)&(r>45)).sum()<8:return -1,'no_bark_center'
    yaw,pitch,dist=target_angles(*target)
    dy,dp=wrap(yaw-s['yaw']),pitch-s['pitch']
    turns={'turn_right':15,'turn_left':-15,'turn_right_big':60,'turn_left_big':-60}
    if action in turns:
        turn=turns[action]
        if (u-31.5)*turn<=0 or abs(dy-turn)>abs(dy)-5:return -1,'turn_mismatch'
    elif action in ('forward','forward_jump'):
        if abs(dy)>9 or dist<=2.4 or forward_path(s,priv)!=action:return -1,'path_mismatch'
    elif action in ('look_up','look_down'):
        delta=15 if action=='look_down' else -15
        if (v-31.5)*delta<=0 or abs(dp-delta)>abs(dp)-5:return -1,'pitch_mismatch'
    elif action!='chop':return -1,'unsupported'
    # For chop, validate_current_proposal already matches crosshair, range and cell.
    key=(tuple(evidence['cell']),action)
    if tick-seen.get(key,-10000)<160:return -1,'repeat'
    seen[key]=tick
    return MACRO_INDEX[action],'wood_auto_checked'
