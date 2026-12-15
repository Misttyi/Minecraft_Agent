"""Load only new, whitelisted teacher trajectories. Map-level split."""
from common import *
import numpy as np
from math import sin,cos,radians
SETS=("food","wood","mine")
def groups():
    for k in SETS:
        for i,s in enumerate(SPLITS[k]):
            guard(s,k)
            yield k,s,i%5==4 or i==len(SPLITS[k])-1
def stream():
    open_training()
    for k,s,test in groups():
        rows=read(f"demo/{s}.json")
        assert rows["seed"]==s
        x=np.load(D/f"demo/{s}.npz")["images"]
        assert x.shape==(len(rows["rows"]),64,64,3)
        yield k,s,test,x,rows["rows"]
yy,xx=np.mgrid[0:16,0:16]*4
f=32/.7002
def targets(r):
    out=np.zeros((4,16,16),np.float32)
    state=r["state"]
    a,b=radians(state["yaw"]),radians(state["pitch"])
    sa,ca,sb,cb=sin(a),cos(a),sin(b),cos(b)
    for x,y,z in r["logs"]:
        y-=1.62
        front=z*ca-x*sa
        d=front*cb-y*sb
        if d<.32 or d>13:continue
        u,v=32-f*(x*ca+z*sa)/d,32-f*(front*sb+y*cb)/d
        if u< -25 or u>89 or v< -25 or v>89:continue
        hit=(np.abs(xx-u)<max(1.9,f*.435/d))&(np.abs(yy-v)<max(1.9,f*.47/d))
        out[0,hit]=1
        if d<2.35:out[2,hit]=1
    for x,y,h,d,drop in r["labels"]:
        if not drop and d<20:
            hit=((xx-x)**2+1.3*(yy-y)**2)<max(3.2,h*.49)**2
            out[1,hit]=1
            if d<3.1:out[3,hit]=1
    ray=r["ray"]
    for j,pos in enumerate((ray.get("type")=="log",ray.get("type") in ("Pig","Chicken","Cow","Rabbit","Sheep"))):
        if pos or ray or out[j,8,8] and out[j+2,8,8]:
            out[j,8,8]=pos
            out[j+2,8,8]=pos and ray["distance"]<(1.85 if not j else 2.6)
    return out
def dataset():
    images=[];labels=[];val=[];records=[]
    for k,s,test,x,rows in stream():
        images.append(x)
        val.extend([test]*len(x))
        labels.extend([targets(r) for r in rows])
        records.extend([(s,r) for r in rows])
    return np.concatenate(images),np.stack(labels),np.array(val),records
