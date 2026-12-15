from common import *
from student import *
import torch.nn.functional as F
def fit():
    assert not (D/"freeze.json").exists()
    torch.set_num_threads(3)
    torch.manual_seed(29817)
    xs=[];ys=[];ss=[]
    for p in sorted((D/"demo").glob("*.json")):
        r=read(p);guard(r["seed"],"demo")
        with np.load(p.with_suffix(".npz"),allow_pickle=False) as data:xs.extend(data["images"])
        for row in r["rows"]:
            ys.append(float(row["ray"].get("type")=="log"));ss.append(r["seed"])
    x=torch.tensor(np.stack(xs))[:,20:44,20:44]
    y=torch.tensor(ys)
    tr=torch.tensor(ss)%4!=3
    va=~tr
    pos=torch.where(tr & (y>0))[0]
    neg=torch.where(tr & (y==0))[0]
    model=Bark()
    opt=torch.optim.AdamW(model.parameters(),lr=.0018)
    result=[]
    best=-1
    for k in range(50):
        order=torch.cat((neg,pos[torch.randint(len(pos),(len(neg)//2,))]))
        for b in order[torch.randperm(len(order))].split(64):
            t=x[b].float()
            if torch.rand(())>.5:t=t.flip(2)
            t=t*torch.empty(len(b),1,1,1).uniform_(.8,1.15)+torch.randn(len(b),1,1,3)*1.25
            q=model(t)[:,3,3]
            loss=F.binary_cross_entropy_with_logits(q,y[b])
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            p=model(x[va])[:,3,3].sigmoid()
            hit=p>.6
            tp=int((hit*y[va]).sum())
            score=2*tp/max(1,int(hit.sum()+y[va].sum()))
            r=dict(epoch=k+1,f1=score,tp=tp,positive=int(y[va].sum()),pred=int(hit.sum()),maximum=float(p.max()))
            result.append(r)
            if score>best:
                chosen=r;best=score
                torch.save(model.state_dict(),D/"bark.pt")
        if k%10==9:print(r)
    print("Selected",chosen)
    write("refit.json",dict(history=result,selected=chosen))
if __name__=="__main__":fit()

