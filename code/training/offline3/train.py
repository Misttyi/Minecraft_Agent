from data import *
from distill import synthetic,actual
from vision import features
from skills import Actor,OPTIONS,DIM
import torch
import torch.nn.functional as F
from collections import Counter
def fit(x,y,val,records):
    torch.set_num_threads(4)
    torch.manual_seed(672346)
    v=features(x)
    trainx,trainy,src=actual(records,v,np.where(~val)[0])
    validx,validy,vsrc=actual(records,v,np.where(val)[0])
    sx,sy=synthetic(164000,627381)
    vx,vy=synthetic(16400,78213)
    assert set(np.unique(sy))==set(range(len(OPTIONS)))
    print("counts",len(trainx),len(validx),dict(Counter(src)),Counter(OPTIONS[i] for i in sy))
    # Direct teacher actions receive extra weight compared with relabelled frames.
    take=np.repeat(np.arange(len(src)),np.where(src=="teacher",20,2))
    tx=torch.from_numpy(np.concatenate([sx,trainx[take]]));ty=torch.from_numpy(np.r_[sy,trainy[take]])
    assert tx.shape[1]==DIM
    model=Actor()
    opt=torch.optim.AdamW(model.parameters(),lr=.003)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,32,eta_min=.00015)
    best=-1
    weight=(len(ty)/torch.bincount(ty).float()).pow(.28)
    for epoch in range(32):
        model.train()
        for ii in torch.randperm(len(tx)).split(640):
            loss=F.cross_entropy(model(tx[ii]),ty[ii],weight=weight)
            opt.zero_grad();loss.backward();opt.step()
        schedule.step()
        model.eval()
        with torch.no_grad():
            def hits(x,y):
                return model(torch.from_numpy(x)).argmax(1).numpy()==y
            h=hits(validx,validy)
            g=hits(vx,vy)
            guide=h[vsrc=="teacher"]
            m=float(h.mean()*.3+g.mean()*.55+guide.mean()*.15)
        if m>best:
            best=m
            data=torch.load(D/"eyes.pt",map_location="cpu",weights_only=True)
            data["actor"]=model.state_dict()
            torch.save(data,D/"skill.pt")
            stats=dict(epoch=epoch+1,real=len(trainx),val=len(validx),direct=int(sum(src=="teacher")),
                guide=int(len(guide)),direct_accuracy=float(guide.mean()),agreement=float(h.mean()),synthetic=len(sy),
                valid_synthetic=len(vy),synthetic_accuracy=float(g.mean()),epochs=32,draws=len(ty)*32,
                accuracy={a:round(float(g[vy==i].mean()),4) for i,a in enumerate(OPTIONS) if np.any(vy==i)})
            write("actor.json",stats)
        if epoch%4==3:print(epoch+1,m,h.mean(),g.mean(),guide.mean())
    print(read("actor.json"))
    check()
if __name__=="__main__":
    open_training()
    fit(*dataset())
