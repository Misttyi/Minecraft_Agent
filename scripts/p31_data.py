"""Training side only. Project exposed surfaces, keeping unknown cells opaque."""
from pathlib import Path
from collections import Counter
import hashlib
import gzip
import json
import numpy as np
from evidence.agent2.phase2_expert_followup.corrections import axes
from evidence.agent2.phase3_skill_demos.expert import targets, ANIMALS, MEAT_DROPS
from mc_rl.macros import MACRO_INDEX
from mc_rl.phase2_dagger.evaluate import write_json,file_sha

OUT=Path("runs/bc/phase3_1")
A2=Path("evidence/agent2/phase3_skill_demos")
EXPERT=[96241701,96241704,96241706,96241707,96241709,96241713,96241716,96241719]
Y,X=np.mgrid[0:32,0:32]*2+0.5


def project(s,grid,f=14.92):
    right,up,forward=axes(s)
    d=forward+(X.reshape(-1,1)-31.5)/f*right-(Y.reshape(-1,1)-31.5)/f*up
    origin=np.array([s[k]%1 for k in "xyz"])+[10,4.62,10]
    # DDA across the same local terrain lattice as the training expert.
    v=np.broadcast_to(np.floor(origin).astype(int),d.shape).copy()
    sign=np.where(d>0,1,-1)
    stride=1/np.maximum(np.abs(d),1e-8)
    edge=np.abs((v+(d>0))-origin)*stride
    ans=np.zeros(len(d))
    g=grid.reshape(9,21,21)
    idx=np.arange(len(d))
    for _ in range(23):
        if not len(idx):break
        a,b,c=v[idx].T
        hit=g[b,c,a]
        ans[idx]=hit
        idx=idx[hit==1]
        if not len(idx):break
        axis=edge[idx].argmin(1)
        v[idx,axis]+=sign[idx,axis]
        edge[idx,axis]+=stride[idx,axis]
        idx=idx[((v[idx]>=0)&(v[idx]<[21,9,21])).all(1)]
    return ans.reshape(32,32)


def archive(seed):
    folder=A2/"raw"/str(seed)
    sums=(A2/"SHA256SUMS").read_text()
    for name in ("frames.npz","trace.jsonl.gz","spawn.json"):
        f=folder/name
        assert file_sha(f)+"  "+f.relative_to(A2).as_posix() in sums
    frames=dict(np.load(folder/"frames.npz"))
    before=json.loads((folder/"spawn.json").read_text())
    for i,line in enumerate(gzip.open(folder/"trace.jsonl.gz")):
        tr=json.loads(line)
        s=before["state"]
        p=frames["pov"][i]
        assert hashlib.sha256(p.tobytes()).hexdigest()==before["pov_sha256"]
        yield p,frames["grid"][i],dict(s=s,ray=before["ray"],expert=tr["action"],
              evidence=tr["meta"],entities=before["packet"]["entities"],
              action=tr["action"],legal=True)
        before=tr["after"]


def student(folder):
    frames=dict(np.load(folder/"frames.npz"))
    for i,line in enumerate(gzip.open(folder/"steps.jsonl.gz")):
        r=json.loads(line)
        yield frames["pov"][i],frames["terrain"][i],r


def sample(p,terrain,r):
    grid=project(r["s"],terrain)
    wood=grid==2
    ore=grid==6
    # Approximate color support only inside the projected face. Tall grass
    # counts as air in the observation handler and can obscure the surface.
    rgb=p.astype(float).reshape(32,2,32,2,3).mean((1,3))
    red,green,blue=rgb.transpose(2,0,1)
    bark=((red>green*1.045)&(green>blue*1.055)&(red>16))|((np.ptp(rgb,2)<24)&(red>85))
    if (wood&bark).sum()<max(5,wood.sum()*.38):
        wood[:]=False
    if ore.sum()<5 or np.ptp(rgb[ore])<12:
        ore[:]=False
    return wood,ore


def audit():
    for seed in EXPERT:
        n=w=o=0
        support=[]
        rays=Counter()
        for p,g,r in archive(seed):
            if not np.any((g==2)|(g==6)):
                continue
            a,b=sample(p,g,r)
            w+=a.any()
            o+=b.any()
            n+=1
            if (r["ray"] or {}).get("type") in ("log","coal_ore"):
                rays[(r["ray"]["type"],bool((a|b)[15:17,15:17].any()))]+=1
        print(seed,n,w,o,rays,flush=True)



from evidence.agent2.phase3_skill_demos.expert import (
    HEIGHT,block_at,sight_cells,target_angles,observed_entity_name)
from evidence.agent2.phase2_expert_followup.corrections import project as uv


def prey(r,terrain):
    s=r["s"]
    g=terrain.reshape(9,21,21)
    for e in r["entities"]:
        kind=observed_entity_name(e)
        if kind not in ANIMALS+MEAT_DROPS or e.get("life",1)<=0:
            continue
        delta=np.array([e[k]-s[k] for k in "xyz"])
        delta[1]+=HEIGHT.get(kind,.12)
        view=uv(s,delta)
        if not view:continue
        u,v,z=view
        if not (1<=u<=62 and 2<=v<=61 and .55<z<10): continue
        yaw,pitch,d=target_angles(*delta)
        if any(block_at(g,s,c) not in (1,7) for c,_ in sight_cells(s,yaw,pitch,np.hypot(d,1.62-delta[1])-.05)):
            continue
        yield (float(u),float(v),float(z),kind,e.get("id"))


def generate():
    sums=(A2/"SHA256SUMS").read_text()
    assert file_sha(A2/"SHA256SUMS")=="bf26dc3854822f2e7969bb88ccd7d5d712bae6bd30a68ca995e356e0230e429e"
    labels={}
    for line in (A2/"annotations.jsonl").read_text().splitlines():
        r=json.loads(line)
        if r["skill_id"]=="hunting" and not r["frozen_ref"]:
            labels[r["pov_sha256"]]=r
    samples=[]
    metadata=[]
    seen=set()

    def add(p, maps, a, route, origin, seed, step, part):
        key=hashlib.sha256(p.tobytes()).hexdigest()
        if key in seen:return
        seen.add(key)
        metadata.append(dict(seed=seed,step=step,pov=key,source=origin,
                        action=a,route=route,split=part))
        samples.append((p,maps,route,MACRO_INDEX.get(a,-1)))

    for seed in EXPERT+[int(d.name) for d in sorted((OUT/"collection").iterdir())
                        if (d/"frames.npz").exists()]:
        expert=seed in EXPERT
        part="validation" if seed==96241709 else "train"
        source=archive(seed) if expert else student(OUT/"collection"/str(seed))
        for i,(p,g,r) in enumerate(source):
            if p.mean()<3 or p.std()<2:continue
            wood,ore=sample(p,g,r) if np.any((g==2)|(g==6)) else (np.zeros((32,32),bool),)*2
            maps=np.zeros((3,32,32),np.float32)
            maps[0]=wood
            maps[2]=ore
            visible=list(prey(r,g))
            e=r["evidence"]
            key=hashlib.sha256(p.tobytes()).hexdigest()
            aux="archive" if expert else "rollin"
            a=None
            route=-1
            for x,y,z,kind,ident in visible:
                if z>8 or (x>42 and y>43):continue
                area=p[max(0,int(y)-3):int(y)+4,max(0,int(x)-3):int(x)+4]
                if np.ptp(area)<26:continue
                maps[1]=np.maximum(maps[1],np.exp(-((X-x)**2+(Y-y)**2)/12))
            if maps[1].max()>.7:
                route=1
                if key in labels:
                    a=labels[key]["executed_action"]
                elif not expert and r["legal"] and e["intent"] in ("track","approach","pickup","strike"):
                    # Require identity, a resolvable footprint and independent pixel review.
                    target=e.get("target") or {}
                    if any(t[4]==target.get("id") and t[2]<7 for t in visible):
                        if (seed,i) in REVIEW:
                            a=r["expert"]
            if route<0 and ore.any():
                route=2
            if route<0 and wood.any():
                route=0
            if route<0 and (i%10 or visible):continue
            ray=r.get("ray") or {}
            if (route in (0,2) and ray.get("type")==("log" if route==0 else "coal_ore")
                    and ray.get("distance",99)<=4 and r["expert"]=="chop"
                    and maps[route,14:18,14:18].any()):
                a="chop"
            if not expert and route==0 and r["legal"] and r["expert"] in ("turn_left","turn_right","look_up","look_down","forward","forward_jump"):
                if r["evidence"]["intent"]=="wood_chain":
                    yy,xx=np.where(wood)
                    offset=dict(turn_left=15.5-xx.mean(),turn_right=xx.mean()-15.5,
                             look_up=15.5-yy.mean(),look_down=yy.mean()-15.5)
                    good=(offset.get(r["expert"],0)>1.4 or
                          (r["expert"].startswith("forward") and abs(xx.mean()-15.5)<2.2))
                    if good and wood.sum()>=12:a=r["expert"]
            add(p,maps,a,route,aux,seed,i,part)
    for key,r in labels.items():
        if key in seen:continue
        t=r["evidence"]["typed_target"]
        x,y=[31.5+(t[k]-32)*14.92/45.7 for k in ("u","v")]
        maps=np.zeros((3,32,32),np.float32)
        maps[1]=np.exp(-((X-x)**2+(Y-y)**2)/12)
        p=np.load(r["path"])["pov"][r["row"]]
        assert hashlib.sha256(p.tobytes()).hexdigest()==key
        add(p,maps,r["executed_action"],1,"approved",r["seed"],r["step"],r["split"])
    assert not ({r["seed"] for r in metadata if r["split"]=="train"}&
                {r["seed"] for r in metadata if r["split"]=="validation"})
    np.savez_compressed(OUT/"samples.npz",**dict(zip(("pov","maps","route","label"),
                         [np.stack(a) for a in zip(*samples)])))
    write_json(OUT/"samples.json",metadata)
    print(Counter((a["source"],a["split"],a["route"],bool(a["action"])) for a in metadata))


REVIEW={(97461103,59),(97461103,60)} | {(97461104,i) for i in (251,252,275,276,277,278,279,280,281,306,307)}

if __name__=="__main__":
    generate()
