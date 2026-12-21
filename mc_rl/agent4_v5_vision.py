"""Lightweight public RGB proposals in 64-pixel coordinates. No entity metadata."""
import math
import numpy as np


def blocks(pov):
    rgb=np.asarray(pov,dtype=np.float32)
    n=rgb.shape[0]//64
    if n>1 and rgb.shape[:2]==(64*n,64*n):
        return rgb.reshape(64,n,64,n,3).mean((1,3))
    return rgb[np.linspace(0,rgb.shape[0]-1,64).astype(int)][:,np.linspace(0,rgb.shape[1]-1,64).astype(int)]


def components(mask):
    # Eight-connected regions on a small occupancy map.
    mask=mask.copy()
    mask[:10]=mask[58:]=False
    mask[:,:3]=mask[:,61:]=False
    for y,x in zip(*np.nonzero(mask)):
        if not mask[y,x]:continue
        todo=[(int(y),int(x))]
        mask[y,x]=False
        x0=x1=int(x)
        y0=y1=int(y)
        count=0
        while todo:
            i,j=todo.pop()
            count+=1
            x0=min(x0,j); x1=max(x1,j)
            y0=min(y0,i); y1=max(y1,i)
            for a in range(i-1,i+2):
                for b in range(j-1,j+2):
                    if mask[a,b]:
                        mask[a,b]=False
                        todo.append((a,b))
        if count>=3:
            yield x0,y0,x1+1,y1+1,count


def proposals(pov,grid):
    # A high-res patch may contain a small beak / red comb lost by resizing.
    a=blocks(pov)
    r,g,b=a.transpose(2,0,1)
    gray=a.mean(2)
    pale=(np.ptp(a,axis=2)<28)&(gray>88)
    pink=(r>90)&(r>g*1.23)&(b>g*.86)&(r>b*1.09)&(b>46)
    red=(r>90)&(r>1.6*g)&(r>1.5*b)
    dark=(r>g*1.04)&(r<118)&(g>23)&(r>b*1.08)&(b>g*.60)
    masks=[('pig',pink),('pale',pale),('dark',dark)]
    scale=pov.shape[0]/64
    out=[]
    for typ,mask in masks:
        for x0,y0,x1,y1,n in components(mask):
            w,h=x1-x0,y1-y0
            if w<2 or h<2 or w>29 or h>24 or n<.25*w*h or w>3.6*h:continue
            cx=(x0+x1)/2-32
            cy=(y0+y1)/2-32
            l=max(0,x0-2); u=max(0,y0-2)
            roi=np.s_[u:y1+2,l:x1+2]
            # Avoid elongated trunks and wood/soil with no internal contrast.
            if h>1.65*w or (typ=='pale' and h>=8 and h>1.18*w):continue
            above=mask[max(0,y0-6):y0,x0:x1]
            below=mask[y1:y1+5,x0:x1]
            if above.mean()>.38 or below.mean()>.45:continue
            near=bool(grid and grid[0]>1.55 and math.hypot(cx-2*grid[1],cy-2*grid[2])<=max(4,w*.7))
            high=pov[int(u*scale):int((y1+2)*scale),int(l*scale):int((x1+2)*scale)].astype(np.float32)
            rr,gg,bb=high.transpose(2,0,1)
            comb=((rr>100)&(rr>gg*1.65)&(rr>bb*1.6)).sum()>=max(1,scale*scale*.38)
            beak=((rr>105)&(gg>70)&(rr>gg*1.06)&(gg>bb*1.35)).sum()>=max(1,scale*scale*.45)
            kind=typ
            if typ=='pale':
                if comb or beak and w<=7:
                    kind='chicken'
                    strength=4.7 if comb else 3.4
                elif w>=h and n>=6 and (near or dark[roi].sum()>=3):
                    kind='sheep'
                    strength=2.7
                elif near and h<=6:
                    kind='small'
                    strength=1.9
                else:continue
            elif typ=='pig':
                if n<5 or (w<h and not near):continue
                strength=4.2
            else:
                if not near or n<5:continue
                if pale[roi].sum()>=3 and h*.8<=w<=h*1.95:
                    kind='cow'
                    strength=3.3
                elif w<=6 and h<=6 and n>=4 and not red[roi].any():
                    kind='small'
                    strength=1.65
                else:continue
            score=strength+int(near)*1.2+min(n,32)/24-.055*math.hypot(cx,cy)
            out.append(dict(kind=kind,x=cx,y=cy,w=w,h=h,n=n,score=round(score,3),near=near))
    return sorted(out,key=lambda c:-c['score'])


def dropped(pov):
    a=blocks(pov)
    r,g,b=a.transpose(2,0,1)
    m=(r>85)&(r>1.48*g)&(r>1.32*b)&(b>20)
    hits=[]
    for x,y,X,Y,n in components(m):
        if 31<=y<=52 and n<=28 and 2<=X-x<=8 and Y-y<=6 and abs(x-32)<16:
            hits.append(((x+X)/2-32,(y+Y)/2-32))
    return min(hits,key=lambda c:math.hypot(*c),default=None)


def coal_face(pov,grid):
    """Prefer clusters of dark flecks embedded in contiguous gray rock."""
    a=np.asarray(pov,dtype=np.float32)
    g=a.mean(2)
    neutral=np.ptp(a,axis=2)<24
    n=a.shape[0]/64
    best=None
    points=[(i,j) for i in range(-16,17,4) for j in range(-12,17,4)]
    if grid:points.append((2*grid[1],2*grid[2]))
    for x,y in points:
        if abs(x)>22 or abs(y)>19:continue
        i,j=int((32+y)*n),int((32+x)*n)
        d=max(4,int(4*n))
        sl=np.s_[i-d:i+d,j-d:j+d]
        if neutral[sl].mean()<.79:continue
        patch=g[sl]
        base=np.median(patch)
        if not 29<base<185:continue
        spots=patch<base*.68
        frac=spots.mean()
        if not .065<frac<.42:continue
        # Rock/shadow boundaries usually have one edge, ore has multiple islands.
        edges=(np.count_nonzero(np.diff(spots,axis=0))+np.count_nonzero(np.diff(spots,axis=1)))/(4*d)
        supported=bool(grid and grid[0]>.55 and math.hypot(x-2*grid[1],y-2*grid[2])<5)
        if edges<1.3 and not supported:continue
        score=edges+int(supported)*1.3-.04*math.hypot(x,y)
        if best is None or score>best[0]:
            best=(round(float(score),3),float(x),float(y))
    return best
