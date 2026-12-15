"""Fresh, isolated route 3. Run from the project root with the course Python."""
import sys, os, json, sqlite3, hashlib, time
from pathlib import Path
from collections import Counter
D=Path(__file__).resolve().parent
ROOT=next(p for p in D.parents if (p/"survive_day").is_dir())
sys.path.insert(0,str(ROOT))
os.chdir(ROOT)
from survive_day.constants import EVAL_SEEDS
LEDGER=D/"budget.sqlite3"
TASKS="survive_day nightfall shelter explore wood craft tools hunt eat torch".split()
SPLITS={"demo":(21000,21199),"valid":(22000,22199),"dagger":(23000,23199),
        "dapg":(24000,24199),"dev":(25000,25099),"transfer":(26000,26099)}
def seeds(name):
    a,b=SPLITS[name]
    return list(range(a,b+1))
all_seeds=sum([seeds(k) for k in SPLITS],[])
assert len(set(all_seeds))==len(all_seeds) and not set(all_seeds).intersection(EVAL_SEEDS)
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def write(path,obj):
    p=D/path
    tmp=p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding="utf8")
    tmp.replace(p)
def read(path):
    return json.loads((D/path).read_bytes())
def event(phase,**kwargs):
    row=dict(phase=phase,at=time.time(),**kwargs)
    with open(D/"events.jsonl","a",encoding="utf8") as f:
        print(json.dumps(row,ensure_ascii=False),file=f)
    print(row,flush=True)
def demos(split):
    import numpy as np
    from mc_rl.task_env import TaskEnv,make_base_factory
    from mc_rl.expert import Expert
    from mc_rl.macros import MACROS
    data={k:[] for k in ("vec","pov","mask","labels","groups")}
    episodes=[]
    for i,t in enumerate(TASKS):
        for j in range((9 if i==0 else 6) if split=="demo" else 2):
            seed=seeds(split)[i*16+j]
            teacher=Expert(seed,shelter_tick=10000+200*(j%5))
            env=TaskEnv(make_base_factory("mock",privileged=True),expert=teacher)
            try:
                obs=env.reset(t,seed)
                steps=0
                while True:
                    a=env.expert_action()
                    assert obs["mask"][a]
                    steps+=1
                    if MACROS[a]!="sneak" or steps%12==0:
                        for k in ("vec","pov","mask"):
                            data[k].append(obs[k])
                        data["labels"].append(a)
                        data["groups"].append(seed)
                    obs,_,done,info=env.step(a)
                    if done: break
                episodes.append(dict(seed=seed,task=t,steps=steps,score=info["episode"]["score"]))
                event(split,episodes=len(episodes),samples=len(data["labels"]),**episodes[-1])
            finally:
                env.close()
    path=D/(split+".npz")
    np.savez_compressed(path,**{k:np.stack(v) for k,v in data.items()})
    write(split+".json",dict(sha256=digest(path),episodes=episodes,samples=len(data["labels"]),
                              actions=Counter(MACROS[i] for i in data["labels"])))
def load(split):
    from mc_rl.imitation import load_demos
    path=D/(split+".npz")
    info=read(split+".json")
    assert digest(path)==info["sha256"]
    assert all(e["seed"] in seeds(split) for e in info["episodes"])
    return load_demos([path])
def bc():
    from mc_rl.imitation import train_bc
    from mc_rl.models import save_checkpoint
    from mc_rl.ppo import DecisionBudget
    assert not LEDGER.exists() and not (D/"bc.pt").exists()
    for name in ("demo","valid"):
        if not (D/(name+".json")).exists(): demos(name)
    cfg=dict(epochs=20,batch_size=192,lr=0.0006,seed=32891,balance=0.55,arch="cnn")
    meta=dict(phase="bc_offline",updates_parameters=True,config=cfg,environment="mock",
              demos=read("demo.json")["sha256"],samples=read("demo.json")["samples"],
              teacher_steps=sum(r["steps"] for r in read("demo.json")["episodes"]),
              teacher_episodes=len(read("demo.json")["episodes"]),init="random")
    with DecisionBudget(0,0,LEDGER,meta):
        model,hist=train_bc(load("demo"),validation_data=load("valid"),device="cpu",
                             log_fn=lambda line:event("bc",message=line),**cfg)
        save_checkpoint(D/"bc.pt",model,meta)
        write("bc.json",dict(**meta,history=hist,sha256=digest(D/"bc.pt")))
    event("bc_complete",sha256=digest(D/"bc.pt"))
if __name__=="__main__":
    import torch
    torch.set_num_threads(5)
    if sys.argv[1]=="bc": bc()

