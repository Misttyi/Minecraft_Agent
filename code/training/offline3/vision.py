from data import *
from skills import Eyes
import torch
from torch.nn import functional as F
def calibration(outputs,y,j):
    o=outputs.clone()
    o[:,2:]-=1.2
    p=Eyes.signals(o,j)
    idx=(p[:,2:4]*8+8).round().long().clamp(0,15)
    blob=F.max_pool2d(y[:,j:j+1],3,1,1)[:,0]
    ok=blob[torch.arange(len(y)),idx[:,1],idx[:,0]]
    true=(y[:,j].flatten(1).sum(1)>0).float().sum().clamp_min(1)
    order=p[:,0].argsort(descending=True)
    tp=ok[order].cumsum(0)
    denom=torch.arange(len(tp))+1
    f1=2*tp/(denom+true)
    cut=int(f1.argmax())
    threshold=float(p[order[cut],0].clamp(.14,.98))
    ap=float(((tp/denom)*ok[order]).sum()/true)
    return dict(ap=round(ap,5),f1=round(float(f1[cut]),5),precision=round(float(tp[cut]/(cut+1)),5),
        recall=round(float(tp[cut]/true),5),threshold=threshold,positive=int(true),n=len(y))
def infer(m,x):
    m.eval()
    with torch.no_grad():return torch.cat([m(a) for a in x.split(128)])
def train(x,y,val,records):
    torch.manual_seed(7632)
    m=Eyes().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(m.parameters(),lr=.002)
    n=28
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,n,eta_min=.00015)
    x=torch.from_numpy(x);y=torch.from_numpy(y)
    labs=y[:,:2].flatten(2).sum(2)
    w=(1+2*(labs[:,0]>0).float()+8*(labs[:,1]>0).float()+3*y[:,0,8,8]+5*y[:,1,8,8])
    w[torch.from_numpy(val)]=0
    ids=(~val).nonzero()[0]
    assert not val[ids].any()
    xv,yv=x[val],y[val]
    best=-1
    for epoch in range(n):
        m.train()
        loss_sum=0.
        batches=torch.multinomial(w,96*80,replacement=True).split(80)
        for i in batches:
            assert not val[i.numpy()].any()
            a=x[i].float();b=y[i]
            if torch.rand(())<.5:
                a=a.flip(2);b=b.flip(3)
            dx,dy=torch.randint(-3,4,(2,)).tolist()
            a=a.roll((dy*4,dx*4),(1,2));b=b.roll((dy,dx),(2,3))
            a=a*(.8+torch.rand(len(i),1,1,1)*.4)+torch.randn(len(i),1,1,3)*3.0
            pred=m(a.clamp(0,255))
            wt=torch.ones_like(b)
            wt[:,0]+=2.5*b[:,0]
            wt[:,1]+=7*b[:,1]
            wt[:,2:]=b[:,:2]*.65
            wt[:,:,8+dy,8+dx]*=4
            loss=(F.binary_cross_entropy_with_logits(pred,b,reduction="none")*wt).mean()
            opt.zero_grad();loss.backward();opt.step()
            loss_sum+=loss.item()
        schedule.step()
        o=infer(m,xv)
        scores=[calibration(o,yv,j) for j in range(2)]
        metric=sum(s["ap"] for s in scores)
        print(epoch+1,round(loss_sum/len(batches),4),scores,flush=True)
        if metric>best:
            best=metric
            bias=torch.tensor([float(torch.logit(torch.tensor(s["threshold"]))) for s in scores]+[0.,0.])[None,:,None,None]
            torch.save(dict(eyes=m.state_dict(),bias=bias),D/"eyes.pt")
            write("vision.json",dict(epoch=epoch+1,scores=scores,train=len(ids),valid=len(yv),draws=96*80*n))
    check()
def features(x):
    c=torch.load(D/"eyes.pt",map_location="cpu",weights_only=True)
    m=Eyes()
    m.load_state_dict(c["eyes"])
    from skills import Reticle,vision_features
    ret=Reticle()
    ret.load_state_dict(c["reticle"])
    o=infer(m,torch.from_numpy(x))
    r=infer(ret,torch.from_numpy(x))
    return np.stack([vision_features(o,r,c,j).numpy() for j in (0,1)],1)
if __name__=="__main__":
    open_training()
    torch.set_num_threads(4)
    train(*dataset())
