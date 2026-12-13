"""Offline aggregation and BC training. No student interaction."""
import json
import numpy as np
import torch
from torch.nn import functional as F
from mc_rl.phase31_bc import LocalBC
from mc_rl.phase2_dagger.evaluate import file_sha,write_json
from scripts.p31_data import OUT

CFG=dict(updates=1100,batch_groups=[12,8,5,5,6],eval_every=100,lr=.002,
         seed=31472,order=["wood","prey","ore","background","student_corrections"],
         score="wood foreground IoU + prey center within 6 pixels + .5*prey macro accuracy",
         spatial_pos_weights=[3.,24.,6.],ce_weight=.18)


@torch.no_grad()
def validate(net,x,c,m,a,legal):
    net.eval()
    logits,fields=net(x,c,legal)
    wood=c==0
    prey=(c==1)&(a>=0)
    gt=m[wood,0]>.5
    pred=fields[wood,0]>0
    iou=float((gt&pred).sum()/(gt|pred).sum())
    score=fields[prey,1].flatten(1)
    truth=m[prey,1].flatten(1).argmax(1)
    peak,loc=score.max(1)
    near=float((((truth%32-loc%32).abs()<=3)&((truth//32-loc//32).abs()<=3)).float().mean())
    acc=float((logits[prey].argmax(1)==a[prey]).float().mean())
    conf={}
    for name,f in (("wood",fields[wood,0]),("prey",fields[prey,1]),("nonprey",fields[c!=1,1]),
                   ("background_wood",fields[(c==2)&(a<0),0])):
        conf[name]=np.percentile(f.flatten(1).amax(1).numpy(),[25,50,85,95]).tolist()
    return dict(score=iou+near+.5*acc,wood_iou=iou,wood_n=int(wood.sum()),prey_n=int(prey.sum()),
                prey_near=near,prey_ce_accuracy=acc,peak_percentiles=conf)


def run():
    torch.manual_seed(CFG["seed"])
    torch.set_num_threads(3)
    source=OUT/"samples.npz"
    write_json(OUT/"config.json",dict(CFG,data=file_sha(source)))
    rows=json.loads((OUT/"samples.json").read_text())
    samples=dict(np.load(source))
    x,m,c,a=(torch.tensor(samples[k]) for k in ("pov","maps","route","label"))
    c[c<0]=3
    train=torch.tensor([r["split"]=="train" for r in rows])
    roll=torch.tensor([r["source"]=="rollin" for r in rows])
    groups=[torch.where(train&(c==i))[0] for i in range(4)]
    groups.append(torch.where(train&roll&(a>=0))[0])
    net=LocalBC()
    opt=torch.optim.AdamW(net.parameters(),lr=CFG["lr"])
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,CFG["updates"])
    pos=torch.tensor(CFG["spatial_pos_weights"])[None,:,None,None]
    hist=[]
    losses=[]
    best=-1
    counts=dict(student_draws=0,action_draws=0,total=0,student_actions=0)
    for step in range(1,CFG["updates"]+1):
        net.train()
        i=torch.cat([g[torch.randint(len(g),(n,))] for g,n in zip(groups,CFG["batch_groups"])])
        b=len(i)
        label,route=a[i],c[i].clamp_max(2)
        img,target=x[i].float(),m[i]
        flip=torch.rand(b)<.5
        img[flip]=img[flip].flip(2)
        target[flip]=target[flip].flip(3)
        turn=flip&((label==4)|(label==5))
        label[turn]=9-label[turn]
        img=img*(.78+.47*torch.rand(b,1,1,1))+torch.randn(b,1,1,3)*2
        logits,fields=net(img.clamp(0,255),route,torch.ones(b,33,dtype=torch.bool))
        # Avoid supervising background predictions for unidentified entities.
        spatial=F.binary_cross_entropy_with_logits(fields,target,pos_weight=pos,reduction="none")
        spatial[:,1]*=torch.where((c[i]==1)[:,None,None],1.,.45)
        spatial=spatial.mean()
        valid=label>=0
        ce=F.cross_entropy(logits[valid],label[valid])
        loss=spatial+CFG["ce_weight"]*ce
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        counts["total"]+=b
        counts["student_draws"]+=int(roll[i].sum())
        counts["action_draws"]+=int(valid.sum())
        counts["student_actions"]+=int((valid&roll[i]).sum())
        losses.append([loss.item(),spatial.item(),ce.item()])
        if step%CFG["eval_every"]==0:
            metrics=validate(net,x[~train],c[~train].clamp_max(2),m[~train],a[~train],
                             torch.ones(int((~train).sum()),33,dtype=torch.bool))
            row=dict(step=step,loss=np.mean(losses,0).tolist(),**metrics)
            hist.append(row)
            print(step,row["loss"],metrics["score"],flush=True)
            losses.clear()
            if metrics["score"]>best:
                best=metrics["score"]
                chosen=row
                torch.save(dict(model=net.state_dict(),step=step),OUT/"bc.pt")
    write_json(OUT/"training.json",dict(selected=chosen,history=hist,updates=step,counts=counts,
               sha256=file_sha(OUT/"bc.pt")))


if __name__=="__main__":
    run()
