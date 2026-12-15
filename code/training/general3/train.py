from common import *
import subprocess,concurrent.futures
PAIRS=[("wood","shelter"),("survive_day","nightfall"),("wood","survive_day"),("nightfall","survive_day")]
def job(jobinfo):
    task,seed,pre=jobinfo
    if (D/f"train/{seed}.json").exists():return True
    for attempt in range(2):
        if any(json.loads(r[0]).get("seed")==seed for r in account()[3]):break
        rc=subprocess.call([sys.executable,str(D/"roll.py"),"train",task,str(seed),pre])
        if rc==0:return True
    return False
def update(idx,paths,pre,post):
    from student import load,dump,MACRO_INDEX
    from supervise import target
    from mc_rl.ppo import compute_gae,ppo_loss
    import torch,numpy as np
    from torch.optim import Adam
    torch.set_num_threads(3)
    torch.manual_seed(38500+idx)
    model=load(D/pre)
    data=[]
    for path in paths:
        with np.load(path,allow_pickle=False) as f:
            adv,ret=compute_gae(np.clip(f["r"],-5,5),f["v"],f["done"],float(f["bootstrap"]),.99,.95)
            data.append([f[k] for k in ("x","prior","mask","a","lp","label")]+[adv,ret])
    x,prior,mask,a,lp,teacher,adv,ret=[torch.tensor(np.concatenate(c)) for c in zip(*data)]
    with torch.no_grad():
        labels=target(x)
        labels=torch.where(teacher>=0,teacher,labels)
        labels[~mask.gather(1,labels[:,None]).flatten()]=-1
        logits,_=model.head(x,prior,mask)
        before=logits.log_softmax(1).gather(1,a[:,None]).flatten()
        assert (before-lp).abs().max()<.001
    opt=Adam([dict(params=model.head.actor.parameters(),lr=.00013),dict(params=model.head.value.parameters(),lr=.002)],eps=1e-5)
    metrics=[]
    coef=.9*(.95**idx)
    for epoch in range(3):
        for b in torch.randperm(len(x)).split(128):
            logits,val=model.head(x[b],prior[b],mask[b])
            loss,stats=ppo_loss(logits,val,mask[b],a[b],lp[b],adv[b],ret[b],labels[b],.2,.25,.01,coef)
            assert torch.isfinite(loss)
            if stats["approx_kl"]>.035: break
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.head.actor.parameters(),1.)
            torch.nn.utils.clip_grad_norm_(model.head.value.parameters(),1.)
            opt.step()
            metrics.append(stats)
    assert metrics and any(r.get("bc_loss",0)>0 for r in metrics)
    dump(model,D/post)
    summary=dict(idx=idx,init=sha(D/pre),sha=sha(D/post),updates=len(metrics),samples=len(x),bc_coef=coef,
       metrics=metrics,teacher_corrections=int((teacher>=0).sum()),steps=account()[0],episodes=account()[1])
    write(f"update{idx+1}.json",summary)
    print("PPO",idx+1,len(x),metrics[-1],flush=True)
def main():
    assert not (D/"freeze.json").exists()
    assert sha(OLD/"weights/best.pt")==read("offline.json")["base"]
    (D/"train").mkdir(exist_ok=True)
    for i,pair in enumerate(PAIRS):
        pre="init.pt" if i==0 else ("bridge.pt" if i==1 else f"stage{i}.pt")
        post=f"stage{i+1}.pt"
        if (D/f"update{i+1}.json").exists():
            assert sha(D/post)==read(f"update{i+1}.json")["sha"]
            continue
        write("status.json",dict(msg=f"真实 DAPG 续训，第 {i+1}/4 批"))
        jobs=[(task,SPLITS["online"][2*i+j],pre) for j,task in enumerate(pair)]
        with concurrent.futures.ThreadPoolExecutor(2) as pool:ok=list(pool.map(job,jobs))
        assert not account()[2]
        paths=[D/f"train/{s}.npz" for (_,s,_),success in zip(jobs,ok) if success]
        assert paths
        update(i,paths,pre,post)
    write("status.json",dict(msg="续训已结束，待开发验证"))
if __name__=="__main__":main()

