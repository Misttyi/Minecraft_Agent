"""Offline only. No action supervision from unreviewed rays."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from mc_rl.phase32_bc import ContactBC
from scripts.p31_data import OUT as PREV, EXPERT, archive, student, file_sha, write_json, A2
from scripts.p31_train import validate

OUT=PREV.parent/"phase3_2"
CFG=dict(seed=32801,steps=450,interval=90,groups=["wood","animal","ore","rollin_BC","contact","miss"],
         counts=[8,7,3,5,5,10],lr=[.00014,.002],loss=["spatial",.12,.30],
         selection="wood iou + prey near + 0.5 * prey accuracy + contact F1 at logit 0",
         inherited_steps=13531,inherited_worlds=13,new_steps=0,new_worlds=0)


def dataset():
    sources=[PREV/s for s in ("bc.pt","samples.json","samples.npz","config.json","training.json")]
    sources+=[A2/"SHA256SUMS",Path("scripts/p32_train.py"),Path("mc_rl/phase32_bc.py")]
    assert file_sha(PREV/"bc.pt")==json.loads((PREV/"training.json").read_text())["sha256"]
    assert file_sha(PREV/"samples.npz")==json.loads((PREV/"config.json").read_text())["data"]
    rows=json.loads((PREV/"samples.json").read_text())
    raw=dict(np.load(PREV/"samples.npz"))
    imgs=list(raw["pov"])
    keys={r["pov"]:i for i,r in enumerate(rows)}
    assert len(keys)==len(rows)==len(imgs)
    for i,r in enumerate(rows):
        assert r["pov"]==hashlib.sha256(imgs[i].tobytes()).hexdigest()
        r.update(contact=-1,parent_index=i)
    folders=[f for f in sorted((PREV/"collection").iterdir()) if (f/"frames.npz").exists()]
    corpora=[(s,archive(s)) for s in EXPERT]
    for folder in folders:
        sources.extend(folder/name for name in ("frames.npz","steps.jsonl.gz"))
        corpora.append((int(folder.name),student(folder)))
    for seed,frames in corpora:
        part="validation" if seed==96241709 else "train"
        for i,(p,_,r) in enumerate(frames):
            ray=r["ray"] or {}
            if p.std()<2 or p.mean()<3 or not ray.get("type"):continue
            key=hashlib.sha256(p.tobytes()).hexdigest()
            if key not in keys:
                keys[key]=len(imgs)
                imgs.append(p)
                rows.append(dict(seed=seed,step=i,pov=key,source="archive" if seed in EXPERT else "rollin",
                                 split=part,action=None,route=-1,contact=-1,parent_index=None))
            row=rows[keys[key]]
            if (row["seed"],row["step"])!=(seed,i) or row["split"]!=part:continue
            row["contact"]=int(ray["type"]=="log" and ray.get("distance",99)<=4)
    assert not set(r["seed"] for r in rows if r["split"]=="train").intersection(
        r["seed"] for r in rows if r["split"]=="validation")
    write_json(OUT/"manifest.json",rows)
    sources.append(OUT/"manifest.json")
    write_json(OUT/"config.json",dict(**CFG,sha256={str(f):file_sha(f) for f in sources}))
    n=len(rows)
    x=torch.tensor(np.stack(imgs))
    maps=torch.zeros(n,3,32,32)
    a=torch.full((n,),-1)
    k=len(raw["label"])
    maps[:k]=torch.tensor(raw["maps"])
    a[:k]=torch.tensor(raw["label"])
    c=torch.tensor([r["route"] for r in rows])
    contact=torch.tensor([r["contact"] for r in rows])
    train=torch.tensor([r["split"]=="train" for r in rows])
    roll=torch.tensor([r["source"]=="rollin" for r in rows])
    return x,maps,a,c,contact,train,roll,k


def run():
    torch.manual_seed(CFG["seed"])
    torch.set_num_threads(3)
    assert not (OUT/"bc.pt").exists()
    x,m,a,c,z,train,roll,k=dataset()
    shared=torch.arange(len(x))<k
    pools=[torch.where(train&f)[0] for f in (c==0,c==1,c==2,roll&(a>=0),z==1,z==0)]
    net=ContactBC()
    missing,extra=net.load_state_dict(torch.load(PREV/"bc.pt",map_location="cpu",weights_only=True)["model"],strict=False)
    assert not extra and all(p.startswith("contact.") for p in missing)
    net.body[:9].requires_grad_(False)
    opt=torch.optim.AdamW([dict(params=[p for name,p in net.named_parameters()
                                    if p.requires_grad and not name.startswith("contact.")],lr=CFG["lr"][0]),
                           dict(params=net.contact.parameters(),lr=CFG["lr"][1])])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CFG["steps"])
    history=[]
    losses=[]
    draws=torch.zeros(len(x),dtype=torch.long)
    best=-1
    ones=torch.ones(len(x),33,dtype=torch.bool)
    v=shared&~train
    test=(z>=0)&~train
    for step in range(1,CFG["steps"]+1):
        net.train()
        net.body.eval()  # Hold running statistics fixed on the deliberately biased batches.
        idx=torch.cat([p[torch.randint(len(p),(n,))] for p,n in zip(pools,CFG["counts"])])
        draws.index_add_(0,idx,torch.ones_like(idx))
        b=len(idx)
        img=x[idx].float()
        target=m[idx]
        label=a[idx]
        flip=torch.rand(b)<.5
        img[flip]=img[flip].flip(2)
        target[flip]=target[flip].flip(3)
        turn=flip&((label==4)|(label==5))
        label[turn]=9-label[turn]
        img=img*(.8+.4*torch.rand(b,1,1,1))+torch.randn(b,1,1,3)*2
        logits,fields,reach=net.predict(img.clamp(0,255),c[idx].clamp_min(0),ones[idx])
        keep=shared[idx]
        spatial=F.binary_cross_entropy_with_logits(fields[keep],target[keep],
                   pos_weight=torch.tensor([3.,24.,6.])[None,:,None,None])
        bc=F.cross_entropy(logits,label,ignore_index=-1)
        known=z[idx]>=0
        contact=F.binary_cross_entropy_with_logits(reach[known],z[idx][known].float())
        loss=spatial+CFG["loss"][1]*bc+CFG["loss"][2]*contact
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        sched.step()
        losses.append([float(q.detach()) for q in (loss,spatial,bc,contact)])
        if step%CFG["interval"]:continue
        metrics=validate(net,x[v],torch.where(c[v]<0,2,c[v]),m[v],a[v],ones[v])
        with torch.no_grad():
            pred=torch.cat([net.predict(x[i],c[i].clamp_min(0),ones[i])[2]
                            for i in torch.where(test)[0].split(48)])>0
        tp=int((pred&(z[test]==1)).sum())
        f1=2*tp/max(1,int(pred.sum()+z[test].sum()))
        rank=metrics["score"]+f1
        path=OUT/f"step{step}.pt"
        torch.save(dict(model=net.state_dict(),step=step),path)
        rec=dict(step=step,loss=np.mean(losses,axis=0).tolist(),rank=rank,**metrics,
                 contact=dict(n=int(test.sum()),positive=int(z[test].sum()),pred=int(pred.sum()),tp=tp,f1=f1),
                 sha256=file_sha(path))
        history.append(rec)
        losses.clear()
        print(step,rank,rec["contact"],rec["loss"],flush=True)
        if rank>best:
            best=rank
            chosen=rec
    assert not draws[~train].sum()
    (OUT/"bc.pt").write_bytes((OUT/f"step{chosen['step']}.pt").read_bytes())
    assert file_sha(OUT/"bc.pt")==chosen["sha256"]
    def count(mask):
        return dict(unique=int((mask&train).sum()),draws=int(draws[mask].sum()))
    write_json(OUT/"training.json",dict(history=history,selected=chosen,updates=step,
            config_sha256=file_sha(OUT/"config.json"),sha256=chosen["sha256"],
            draws=draws.tolist(),total=count(train),rollin=count(roll),expert_BC=count((a>=0)&~roll),
            student_BC=count(roll&(a>=0)),contact_positive=count(z==1),contact_negative=count(z==0)))


if __name__=="__main__":
    run()
