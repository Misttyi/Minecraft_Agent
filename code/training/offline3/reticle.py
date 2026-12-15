from vision import *
from skills import Reticle
def hard(y,r):
    p=r.argsort(descending=True)
    tp=y[p].cumsum(0)
    n=torch.arange(len(y))+1
    f=2*tp/(n+y.sum())
    ap=float((tp*y[p]/n).sum()/y.sum())
    k=int(f.argmax())
    return dict(ap=ap,f1=float(f[k]),hit=int(tp[k]),pred=k+1,total=int(y.sum()),cut=float(r[p[k]]))
def run():
    open_training()
    torch.set_num_threads(4)
    torch.manual_seed(3217)
    x,y,val,records=dataset()
    x=torch.from_numpy(x)
    c=torch.load(D/"eyes.pt",map_location="cpu",weights_only=True)
    m=Eyes()
    m.load_state_dict(c["eyes"])
    o=infer(m,x[val])
    ray=torch.tensor([[r["ray"].get("type")=="log",r["ray"].get("type") in ("Pig","Sheep","Cow","Chicken","Rabbit")] for _,r in records],dtype=torch.float32)
    w=1+ray.sum(1)*8
    w[val]=0
    train=x[:,16:48,16:48].float()
    xv=train[val]
    target=ray[val]
    net=Reticle().to(memory_format=torch.channels_last)
    opt=torch.optim.AdamW(net.parameters(),lr=.002)
    sched=torch.optim.lr_scheduler.CosineAnnealingLR(opt,24,eta_min=.0001)
    best=-1
    for epoch in range(24):
        net.train()
        for batch in torch.multinomial(w,8192,replacement=True).split(128):
            assert not val[batch.numpy()].any()
            a=train[batch]
            if torch.rand(())<.5:a=a.flip(2)
            a=a*(.78+torch.rand(len(a),1,1,1)*.44)+torch.randn(len(a),1,1,3)*4
            a=a.roll(tuple(torch.randint(-1,2,(2,)).tolist()),(1,2))
            pred=net(a.clamp(0,255))[:,:,4,4]
            loss=F.binary_cross_entropy_with_logits(pred,ray[batch])
            opt.zero_grad();loss.backward();opt.step()
        sched.step()
        pred=infer(net,xv)[:,:,4,4]
        stats=[hard(target[:,j],pred[:,j]) for j in (0,1)]
        ap=sum(a["ap"] for a in stats)
        if ap>best:
            best=ap
            c["reticle"]={k:v.clone() for k,v in net.state_dict().items()}
            c["cut"]=torch.tensor([s["cut"] for s in stats])+.28
            chosen=dict(epoch=epoch+1,stats=stats,draws=8192*24)
        if epoch%4==3:print(epoch+1,ap,stats,flush=True)
    net.load_state_dict(c["reticle"])
    r=infer(net,x[val])
    gt=torch.from_numpy(y[val])
    chosen["fusion"]=[]
    c["alpha"]=torch.zeros(1,2,1,1)
    for j in (0,1):
        experiments=[]
        for a in (0.,.25,.5,.75,1.):
            h=o.clone()
            h[:,j]=(1-a)*o[:,j]+a*r[:,j]
            score=calibration(h,gt,j)
            experiments.append((score["ap"],a,score))
        _,a,score=max(experiments)
        c["alpha"][:,j]=a
        c["bias"][:,j]=torch.logit(torch.tensor(score["threshold"]))
        chosen["fusion"].append(dict(alpha=a,**score))
    print(chosen)
    torch.save(c,D/"eyes.pt")
    write("reticle.json",chosen)
    check()
if __name__=="__main__":run()
