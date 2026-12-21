"""Extra RGB cues for tracking. A missing cue never vetoes an existing attack."""
import math
import numpy as np
from mc_rl.agent4_v5_vision import blocks, components


def bodies(rgb):
    a=blocks(rgb)
    r,g,b=a.transpose(2,0,1)
    masks={
        'pig': (r>100)&(r>g*1.32)&(b>g*.89)&(r>b*1.16)&(b>48),
        'wool': (np.ptp(a,axis=2)<25)&(g>122),
        'cow': (r>g*.95)&(r<112)&(g>17)&(r>b*.99)&(b>g*.64)
    }
    out=[]
    k=len(rgb)//64
    for kind,mask in masks.items():
        for l,u,h,v,n in components(mask):
            w,d=h-l,v-u
            x=(l+h)/2-32
            y=(u+v)/2-32
            if n<5 or min(w,d)<2 or max(w,d)>27 or n<.21*w*d or abs(y)>17:
                continue
            tile=rgb[(u-1)*k:(v+1)*k,(l-1)*k:(h+1)*k].astype(np.float32)
            rr,gg,bb=tile.transpose(2,0,1)
            neutral=np.ptp(tile,axis=2)<28
            light=int((neutral&(gg>85)).sum())
            dark=int(((rr>gg*.98)&(rr<67)&(bb>gg*.70)&(gg<56)).sum())
            rim=np.s_[max(0,u-4):v+4,max(0,l-4):h+4]
            outside=float(((g[rim]>r[rim]*1.15)&(g[rim]>b[rim]*1.25)).mean())
            if kind=='pig':
                # A detached pink silhouette, not a broad mottled rock face.
                if n<6 or min(w,d)<3 or d>1.95*w or w>3*d or outside<.10:
                    continue
                if (rr>gg*1.32)[bb>gg*.9].sum()<15:continue
                score=4.4
            elif kind=='wool':
                if d>1.55*w or d<3 or w<3 or n<8 or outside<.14:continue
                # Tall light columns receive no tracking bonus.
                if mask[max(u-5,0):u,l:h].mean()>.30 or mask[v:v+4,l:h].mean()>.30:continue
                comb=(rr>112)&(rr>gg*1.75)&(rr>bb*1.65)
                beak=(rr>108)&(gg>70)&(rr>gg*1.10)&(gg>bb*1.6)
                if comb.sum()>=3 and beak.sum()>=2 and w<=9:
                    kind_label='chicken'
                    score=4.3
                else:
                    if n<13 or w<4:continue
                    kind_label='sheep'
                    score=3.35
            else:
                # Dark body with vein-like bright hide markings against vegetation.
                if (d>1.95*w or w>2.25*d or outside<.25 or
                    dark<max(27,n*2) or light<max(5,n*.13) or
                    dark<light*.85 or dark<.14*gg.size):
                    continue
                score=3.9
            out.append(dict(kind=kind_label if kind=='wool' else kind,x=x,y=y,w=w,h=d,n=n,
                            strength=round(score+min(1.5,n/35)-.064*math.hypot(x,y),3)))
    return sorted(out,key=lambda c:-c['strength'])


def solid(rgb):
    """Evidence for relocation only after repeated misses in an enclosed area."""
    a=blocks(rgb)[18:49,17:47]
    r,g,b=a.transpose(2,0,1)
    rock=(np.ptp(a,axis=2)<23)&(g<148)
    granite=(r>g*1.12)&(r<183)&(b>g*.67)&(b<g*1.04)
    return bool((rock|granite).mean()>.73 and (g>r*1.15).mean()<.06)


def ground_score(pov):
    r,g,b=pov[35:55,14:50].astype(np.float32).transpose(2,0,1)
    water=(b>65)&(b>g*1.38)&(b>r*1.65)
    hazard=(r>165)&(r>g*1.5)&(b<45)
    land=(g>b*1.3)&(g>45)
    return float(land.mean()-water.mean()-3*hazard.mean()),float(hazard.mean())
