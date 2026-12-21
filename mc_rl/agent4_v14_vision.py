"""Local block evidence and additional wool cues from native public POV."""
import math
import numpy as np
from mc_rl.agent4_v5_vision import components


def table_in_view(s,x=0.,y=0.):
    offset=s.get('table_offset')
    if offset is None:return False
    dx,dy,dz=offset
    reach=math.hypot(dx,dz)
    if math.hypot(reach,dy-1.62)>4.5:return False
    yaw=math.degrees(math.atan2(-dx,dz))
    pitch=math.degrees(math.atan2(1.62-dy,reach))
    # Placement location is an estimate; never suppress by distance alone.
    error=(yaw-s['yaw']-math.degrees(math.atan(x/14.92))+180)%360-180
    return abs(error)<max(31,83-reach*14) and abs(pitch-s['pitch']-math.degrees(math.atan(y/14.92)))<54


def surface(rgb,s,x=0.,y=0.):
    """Return a specific obstruction only when the reticle patch supports it."""
    if rgb.shape[:2]!=(192,192):return None
    cx,cy=round(96+3*x),round(96+3*y)
    if not (18<=cx<=174 and 21<=cy<=171):return None
    crop=rgb[cy-21:cy+21,cx-18:cx+18].astype(np.int16)
    r,g,b=crop.transpose(2,0,1)
    sat=np.ptp(crop,axis=2)
    grey=(sat<=16)&(g>71)
    wool=(sat<=1)&(g>71)
    bark=grey & ~wool
    dark=(sat<15)&(g<54)
    wood=(r>g*1.12)&(r<1.8*g)&(g>b*1.29)&(r>38)
    center=np.s_[12:30,9:27]
    # Preserve bright fleece, dark sheep, pink skin and targets in front of trees.
    pure=wool[center]
    if ((sat[center]==0)&(g[center]<58)).sum()>105:return None
    if ((r[center]>110)&(r[center]>1.33*g[center])&(b[center]>.87*g[center])&(b[center]>50)).sum()>=14:
        return None
    if pure.sum()>=55 and wool.sum()>250:return None
    if table_in_view(s,x,y) and wood.sum()>220 and (wood[center].sum()>34 or bark[center].sum()>37):
        # Two independent visual signatures: dark grid borders and contrasting
        # wooden panels, or a tool stripe inside the panels.
        lines=(r<46)&(r>g*1.08)&(g>b*1.16)
        if (lines.sum()>=42 or wood.sum()>620 or (wood.sum()>245 and bark.sum()>230)) and (
                wool.sum()<200 or wood.sum()>700):
            return 'table'
    if pure.sum()>=46 and wool.sum()>.28*grey.sum():return None
    vertical=(grey.sum(1)>=5).sum()
    band=grey.sum(0).max()
    edges=int((grey[:,1:]&dark[:,:-1]).sum()+(grey[1:]&dark[:-1]).sum())
    trunk=vertical>=15 and band>=15 and bark.sum()>150
    marks=(edges>=5 and dark.sum()>=12) or (vertical>=16 and dark.sum()>=32 and band>=16)
    if (trunk and marks and bark.sum()>.66*grey.sum()
            and bark[center].sum()>=35 and wool[center].sum()<100):
        return 'birch'
    return None


def fleece(rgb,s):
    """Look for detached wool in a second pass, including grey flanks in shade.
    Exact RGB balance is an optional positive cue for this renderer only.
    """
    if rgb.shape[:2]!=(192,192):return []
    a=rgb.astype(np.int16)
    r,g,b=a.transpose(2,0,1)
    neutral=(r==g)&(g==b)&(g>=76)
    small=neutral.reshape(64,3,64,3).sum((1,3))>=5
    out=[]
    for l,u,h,v,n in components(small):
        w,d=h-l,v-u
        if min(w,d)<3 or max(w,d)>25 or not .6<=w/d<=2.7 or n<max(12,.34*w*d):continue
        x,y=(l+h)/2-32,(u+v)/2-32
        if abs(y)>16 or abs(x)>22:continue
        region=np.s_[u*3:v*3,l*3:h*3]
        tones=g[region][neutral[region]]
        if len(tones)<90 or len(np.unique(tones))<7:continue
        # A visibly bounded, textured body rather than a strip of bark, stone
        # or a tool handle. No negative decision is made when this test fails.
        if surface(rgb,s,x,y):continue
        rim=np.s_[max(0,u*3-8):v*3+8,max(0,l*3-8):h*3+8]
        grass=(g[rim]>1.18*r[rim])&(g[rim]>1.26*b[rim])
        if grass.mean()<.09 or tones.mean()<107 or np.percentile(tones,90)<136:continue
        if table_in_view(s,x,y):
            rr,gg,bb=a[rim].transpose(2,0,1)
            if ((rr>1.12*gg)&(gg>1.32*bb)).mean()>.24:continue
        out.append(dict(kind='sheep',x=x,y=y,w=w,h=d,n=n,
                   strength=round(4.15+min(n/40,1.25)-.064*math.hypot(x,y),3)))
    return sorted(out,key=lambda q:-q['strength'])
