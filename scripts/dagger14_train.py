"""Causal offline BC using contiguous pre-action observations only."""
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from mc_rl.dagger14_memory import encoder,pack,pose,describe,Temporal,WINDOW
from mc_rl.macros import MACRO_INDEX
from mc_rl.phase2_dagger.evaluate import write_json,file_sha,read_json
from scripts.p31_data import EXPERT, OUT as OLD, A2, student,archive

BASE=OLD.parent/"phase3_2"
OUT=OLD.parent/"dagger14"
CFG=dict(seed=14972,updates=360,every=60,lr=.002,history=WINDOW,groups=[10,8,5,6,7,8,8],
         selection="prey action accuracy + contact F1 + wood IoU + prey near",
         costs=[1.,.35,.25],new_interactions=0)


def build():
    rows=read_json(BASE/"manifest.json")
    files=[BASE/"manifest.json",BASE/"config.json",BASE/"bc.pt",OLD/"samples.npz",
           A2/"annotations.jsonl",A2/"SHA256SUMS",Path("mc_rl/dagger14_memory.py"),Path("scripts/dagger14_train.py")]
    for p,h in read_json(BASE/"config.json")["sha256"].items():
        assert file_sha(p)==h,p
    frames={}
    def add(seed,step,p,s,act):
        frames[seed,step]=(p,pose(s),MACRO_INDEX[act],hashlib.sha256(p.tobytes()).hexdigest())
    for seed in sorted({r["seed"] for r in rows if r["source"]!="approved"}):
        it=archive(seed) if seed in EXPERT else student(OLD/"collection"/str(seed))
        for step,(p,g,r) in enumerate(it):
            add(seed,step,p,r["s"],r["action"])
    for line in (A2/"annotations.jsonl").read_text().splitlines():
        r=json.loads(line)
        if r["skill_id"]!="hunting" or r["frozen_ref"] or r["seed"] in EXPERT:continue
        file=Path(r["path"])
        files.append(file)
        p=np.load(file)["pov"][r["row"]]
        add(r["seed"],r["step"],p,r["before"],r["executed_action"])
        assert frames[r["seed"],r["step"]][-1]==r["pov_sha256"]
    ordered=sorted(frames)
    lookup={k:i for i,k in enumerate(ordered)}
    windows=[]
    for r in rows:
        key=r["seed"],r["step"]
        assert frames[key][-1]==r["pov"],key
        ids=[]
        for j in range(WINDOW):
            k=key[0],key[1]-j
            if k not in lookup:break
            ids.append(lookup[k])
        windows.append([-1]*(WINDOW-len(ids))+ids[::-1])
    assert not {r["seed"] for r in rows if r["split"]=="train"}&{
        r["seed"] for r in rows if r["split"]!="train"}
    index=torch.tensor(windows)
    images=torch.from_numpy(np.stack([frames[k][0] for k in ordered]))
    poses=torch.tensor([frames[k][1] for k in ordered],dtype=torch.float32)
    actions=torch.tensor([frames[k][2] for k in ordered])
    prev=torch.tensor([frames[s,i-1][2] if (s,i-1) in frames else 0 for s,i in ordered])
    manifest=dict(original=str(BASE/"manifest.json"),frames=[[s,i,frames[s,i][-1]] for s,i in ordered],
        # Endpoints in the exact original manifest order.
        history=windows,missing=-1)
    write_json(OUT/"sequences.json",manifest)
    files.append(OUT/"sequences.json")
    write_json(OUT/"config.json",dict(**CFG,sha256={str(p):file_sha(p) for p in files}))
    print(len(images),"frames",Counter((i>=0).sum().item() for i in index),flush=True)
    with torch.no_grad():
        net=encoder()
        maps,acts,hits=[torch.cat(x) for x in zip(*(describe(net,p) for p in images.split(48)))]
    cache=maps,acts,hits,poses,prev
    n=len(rows)
    z=torch.tensor([r["contact"] for r in rows])
    route=torch.tensor([max(0,r["route"]) for r in rows])
    label=torch.tensor([MACRO_INDEX.get(r["action"],-1) for r in rows])
    source=torch.tensor([r["source"]=="rollin" for r in rows])
    train=torch.tensor([r["split"]=="train" for r in rows])
    samples=np.load(OLD/"samples.npz")
    full=torch.from_numpy(samples["maps"])
    known=torch.arange(n)<len(full)
    target=torch.zeros(n,32,32)
    target[known]=full[torch.arange(len(full)),route[known]]
    assert torch.equal(label[known],torch.tensor(samples["label"]))
    return cache,index,z,route,label,source,train,known,target


@torch.no_grad()
def validate(model,data,mode):
    cache,index,z,route,a,_,tr,known,truth=data
    model.eval()
    values=[]
    for idx in torch.where(~tr)[0].split(64):
        x=pack(cache,index[idx],route[idx])
        maps,acts,hits,poses,prev,valid,r=x
        if mode=="cold":
            valid[:,:-1]=False
            prev.zero_()
        bc,f,q=model(*x)
        if mode=="old":
            bc,f,q=acts[:,-1],maps[:,-1],hits[:,-1,0]
        values.append((bc,f,q))
    bc,f,q=[torch.cat(x) for x in zip(*values)]
    r,a,z,m,k=route[~tr],a[~tr],z[~tr],truth[~tr],known[~tr]
    w=(r==0)&k&(m.flatten(1).amax(1)>.5)
    p=(r==1)&(a>=0)
    tp=int(((z==1)&(q>0)).sum())
    fired=int(((z>=0)&(q>0)).sum())
    pos=int((z==1).sum())
    f1=2*tp/(fired+pos)
    gt=m[w]>.5
    seg=f[w]>0
    iou=float((gt&seg).sum()/(gt|seg).sum())
    loc=f[p].flatten(1).argmax(1)
    aim=m[p].flatten(1).argmax(1)
    near=((loc%32-aim%32).abs()<=3)&((loc//32-aim//32).abs()<=3)
    right=bc[p].argmax(1)==a[p]
    n=int(p.sum())
    with_prev=(index[~tr][p,-2]>=0)
    return dict(score=(int(near.sum())+int(right.sum()))/n+iou+f1,prey_n=n,near=int(near.sum()),
        action=int(right.sum()),linked=int(with_prev.sum()),linked_action=int((right&with_prev).sum()),
        wood_n=int(w.sum()),wood_iou=iou,contact=dict(tp=tp,called=fired,positive=pos,f1=f1),
        chop_correct=int(((a==12)&(r==0)&(bc.argmax(1)==12)).sum()))


def main():
    torch.manual_seed(CFG["seed"])
    torch.set_num_threads(3)
    OUT.mkdir(exist_ok=True)
    assert not (OUT/"bc.pt").exists()
    data=build()
    cache,index,z,r,a,roll,train,k,m=data
    model=Temporal()
    opt=torch.optim.AdamW(model.parameters(),lr=CFG["lr"],weight_decay=.02)
    groups=[torch.where(train&t)[0] for t in (k&(r==0),k&(r==1),k&(r==2),
            (a>=0)&roll,(a>=0)&(r==1),z==1,z==0)]
    old=validate(model,data,"old")
    print("old",old,flush=True)
    drawn=torch.zeros(len(train),dtype=torch.long)
    losses=[]
    history=[]
    best=-1
    for step in range(1,CFG["updates"]+1):
        model.train()
        i=torch.cat([g[torch.randint(len(g),(n,))] for g,n in zip(groups,CFG["groups"])])
        drawn.index_add_(0,i,torch.ones_like(i))
        x=pack(cache,index[i],r[i])
        maps,acts,hits,poses,prev,valid,route=x
        # Teacher actions are previous executed macros only. Random dropout
        # limits reliance on the expert's approach to the same observation.
        prev[torch.rand_like(prev.float())<.25]=0
        valid[torch.rand(len(i))<.18,:-1]=False
        bc,f,q=model(*x)
        valid_z=z[i]>=0
        reach=F.binary_cross_entropy_with_logits(q[valid_z],z[i][valid_z].float())
        ce=F.cross_entropy(bc,a[i],ignore_index=-1)
        mask=k[i]
        spatial=F.binary_cross_entropy_with_logits(f[mask],m[i][mask],
            pos_weight=torch.tensor([3.,24.,6.])[route[mask],None,None])
        loss=ce+.35*reach+.25*spatial
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
        opt.step()
        losses.append([float(j.detach()) for j in (loss,ce,reach,spatial)])
        if step%CFG["every"]:continue
        val=validate(model,data,"full")
        cold=validate(model,data,"cold")
        p=OUT/f"step{step}.pt"
        torch.save(dict(model=model.state_dict(),step=step),p)
        rec=dict(step=step,mean_losses=np.mean(losses,0).tolist(),full=val,cold=cold,sha256=file_sha(p))
        history.append(rec)
        print(step,val["score"],val["action"],val["near"],val["contact"],flush=True)
        losses.clear()
        if val["score"]>best:
            best=val["score"]
            chosen=rec
    assert not drawn[~train].sum()
    dest=OUT/"bc.pt"
    dest.write_bytes((OUT/("step%d.pt"%chosen["step"])).read_bytes())
    assert chosen["sha256"]==file_sha(dest)
    def count(t):
        return [int((train&t).sum()),int(drawn[t].sum())]
    write_json(OUT/"training.json",dict(old=old,selected=chosen,history=history,
        train=count(train),student=count(roll),student_action=count(roll&(a>=0)),
        action=count(a>=0),linked=count(index[:,-2]>=0),draws=drawn.tolist(),
        weights=file_sha(dest),config=file_sha(OUT/"config.json"),updates=step))


if __name__=="__main__":
    main()
