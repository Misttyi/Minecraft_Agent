"""Calibrated current-frame candidates and bounded pickup primitives.

Geometry proposes ROIs; pixels must support bark and a reviewer must still check
every training candidate. Offscreen item control is allowed ONLY after takeover
for physical capability diagnostics, never as a student correction label.
"""
import math
import numpy as np
from evidence.agent2.phase0_v2_supplement.controller import target_angles,wrap,sight_cells,block_at,Expert
from mc_rl.macros import MACRO_INDEX
FOV=130.0  # local 1.11.2 GameSettings bytecode: 70 + 40 * options.fov (1.5)
FOCAL=32/math.tan(math.radians(FOV/2))

def axes(s):
    y,p=map(math.radians,(s['yaw'],s['pitch']))
    return (np.array([-math.cos(y),0,-math.sin(y)]),
            np.array([-math.sin(y)*math.sin(p),math.cos(p),math.cos(y)*math.sin(p)]),
            np.array([-math.sin(y)*math.cos(p),-math.sin(p),math.cos(y)*math.cos(p)]))

def project(s,point):
    right,up,forward=axes(s);v=np.asarray(point,float)-[0,1.62,0];depth=float(v@forward)
    if depth<=.05:return None
    return (31.5+FOCAL*float(v@right)/depth,31.5-FOCAL*float(v@up)/depth,depth)

def block_roi(s,priv,pov,point):
    grid=np.asarray(priv['grid']).reshape(9,21,21)
    cell=tuple(math.floor(s[k]+v) for k,v in zip(('x','y','z'),point))
    corners=[project(s,np.asarray(point)+[x,y,z]) for x in (-.5,.5) for y in (-.5,.5) for z in (-.5,.5)]
    corners=[p for p in corners if p is not None]
    if not corners:return None
    x0=max(0,int(math.floor(min(p[0] for p in corners))));x1=min(63,int(math.ceil(max(p[0] for p in corners))))
    y0=max(0,int(math.floor(min(p[1] for p in corners))));y1=min(63,int(math.ceil(max(p[1] for p in corners))))
    if x1<x0 or y1<y0:return None
    right,up,forward=axes(s);pixels=[]
    for y in range(y0,y1+1):
        for x in range(x0,x1+1):
            d=forward+(x-31.5)/FOCAL*right-(y-31.5)/FOCAL*up
            yaw=math.degrees(math.atan2(-d[0],d[2]));pitch=math.degrees(math.atan2(-d[1],math.hypot(d[0],d[2])))
            for hit,dist in sight_cells(s,yaw,pitch,12):
                code=block_at(grid,s,hit)
                if code!=1:
                    if hit==cell and code==2:pixels.append((x,y))
                    break
    if len(pixels)<12:return None
    colors=np.array([pov[y,x] for x,y in pixels],float);r,g,b=colors.T
    # A conservative texture-support check, not semantic tree recognition.
    bark=((colors.max(1)-colors.min(1)<22)&(colors.max(1)>60))|((r>1.12*g)&(g>1.10*b)&(r>45))
    if bark.sum()<8 or bark.mean()<.25:return None
    return dict(cell=list(cell),box=[x0,y0,x1,y1],visible_pixels=len(pixels),bark_pixels=int(bark.sum()),
                projection=project(s,point),fov=FOV,manual_review_required=True)

def forward_path(s,priv):
    """Known short corridor, <= one solid step and <= one block drop.

    Inspect intermediate cells and headroom; unknown, water and lava reject.
    Fractional height during a jump is not by itself an obstacle.
    """
    grid=np.asarray(priv['grid']).reshape(9,21,21);yaw=math.radians(s['yaw']);feet=math.floor(s['y']+.01)
    jump=False
    for distance in (.3,.6,.9,1.2,1.5):
        for side in (-.28,0,.28):
            x=math.floor(s['x']-math.sin(yaw)*distance+math.cos(yaw)*side)
            z=math.floor(s['z']+math.cos(yaw)*distance+math.sin(yaw)*side)
            codes={y:block_at(grid,s,(x,y,z)) for y in range(feet-2,feet+4)}
            solid=(2,4,5,6,9)
            if codes[feet] in solid:
                if codes[feet+1]!=1 or codes[feet+2]!=1 or codes[feet+3]!=1:return None
                jump=True
            elif codes[feet]==1 and codes[feet+1]==1:
                if codes[feet-1] not in solid:
                    if codes[feet-1]!=1 or codes[feet-2] not in solid:return None
            else:return None
    return 'forward_jump' if jump else 'forward'

class CorrectionExpert:
    def query(self,s,priv,pov,mask,condition,diagnostic_continuation=False):
        out=dict(action=None,condition=condition,eligibility='diagnostic',reason=None,target=None,
            kind=None,requires_pov_review=True,pixel_evidence=None)
        if condition not in ('goal:gathering','gathering/locate','gathering/harvest','gathering/pickup'):
            out['reason']='capability_not_validated';return out
        if np.asarray(pov).shape!=(64,64,3) or priv is None or priv.get('grid') is None:
            out['reason']='missing_public_or_geometry_input';return out
        if s['life']<8 or s['air']<290:out['reason']='unsafe_to_intervene';return out
        drops=[e for e in priv.get('entities',[]) if e['name'] in ('log','log2') and math.hypot(e['dx'],e['dz'])<5]
        # Physical pickup verification after a valid takeover. These rows are
        # explicitly teacher continuation, NEVER accepted as current-view labels.
        if diagnostic_continuation and drops:
            e=min(drops,key=lambda e:math.hypot(e['dx'],e['dz'])+.5*abs(e['dy']))
            point=[e['dx'],e['dy']+.15,e['dz']];kind='log_drop';roi=None
        else:
            choices=[]
            for p in priv.get('logs',[]):
                if -.5<=p[1]<=3.6 and math.hypot(p[0],p[2])<=5:
                    roi=block_roi(s,priv,pov,p)
                    if roi:choices.append((roi['visible_pixels'],p,roi))
            if not choices:out['reason']='no_pixel_supported_visible_log';return out
            _,point,roi=max(choices,key=lambda c:c[0]);kind='log_block'
        out.update(target=list(point),kind=kind,pixel_evidence=roi)
        yaw,pitch,dist=target_angles(*point);ray=priv.get('ray') or {}
        action=Expert._turn_towards(None,s,yaw)
        if action is None:
            if kind=='log_block' and ray.get('type')=='log' and ray.get('distance',99)<=4:
                action='chop'
            elif kind=='log_block' and dist<=2.4:
                action=Expert._pitch_towards(None,s,pitch)
                if action is None:out['reason']='near_log_no_ray_hit';return out
            else:
                action=forward_path(s,priv)
                if action is None and diagnostic_continuation and ray.get('type')=='log' and ray.get('distance',99)<=4:
                    action='chop'  # reachable supporting/blocking wood; never dig unknown terrain
                if action is None:
                    # An elevated item can rest on wood directly beneath it.
                    if kind=='log_drop' and point[1]>1.3:
                        support_pitch=target_angles(point[0],point[1]-.6,point[2])[1]
                        action=Expert._pitch_towards(None,s,support_pitch)
                    if action is None:out['reason']='no_safe_short_path';return out
        if not mask[MACRO_INDEX[action]]:out['reason']='masked_action';return out
        out.update(action=action,reason='typed_item_diagnostic_only' if kind=='log_drop' else 'calibrated_pixel_supported_candidate')
        return out
