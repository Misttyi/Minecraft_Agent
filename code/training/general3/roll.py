from common import *
from student import *
from mc_rl.task_env import TaskEnv,make_base_factory
from mc_rl.ppo import DecisionBudget
from contextlib import nullcontext
import traceback
def stats(env,policy,counts,repeated,phase):
    r=env.episode_summary(not env.state["alive"])
    n=sum(counts.values())
    r.update(phase=phase,n=n,turn=sum(v for k,v in counts.items() if k.startswith("turn_"))/max(1,n),
             repeats=repeated,wood=r["collected"].get("log",0),roof=r["milestones"].get("shelter",r["milestones"].get("sealed")),
             calls=policy.calls,counts=dict(counts))
    return r
def rollout(phase,task,seed,weights,kind="minerl",random=False,record=False):
    train=phase=="online"
    if phase in ("online","dev"):
        assert not (D/"freeze.json").exists()
        guard(seed,phase)
    else:
        assert (D/"freeze.json").exists()
        if phase=="holdout":guard(seed,"holdout")
        else:assert seed in EVAL_SEEDS
    torch.set_num_threads(1)
    model=load(weights)
    policy=Student(model,task,random)
    teacher=None
    if train:
        from mc_rl.expert import Expert
        teacher=Expert(seed)
        torch.manual_seed(seed+1131)
        assert not any(json.loads(r[0]).get("seed")==seed for r in account()[3])
    env=TaskEnv(make_base_factory(kind,privileged=train,action_repeat=8),expert=teacher,record=record,record_every=2)
    counts=Counter()
    data=[]
    repeated=0
    meta=dict(phase="dapg_continue",seed=seed,task=task,environment=kind,init_sha256=sha(weights),updates_parameters=True)
    try:
        ob=env.reset(task,seed)
        if train:assert env.priv is not None
        with (DecisionBudget(2157,1,str(LEDGER),meta) if train else nullcontext()) as budget:
            while True:
                if train and not budget.reserve(1):raise RuntimeError("No reserved decision available")
                before=env.mem.ticks
                try:
                    name=policy.decide(env.state,ob,sample=train)
                    counts[name]+=1
                    old=env.state.copy()
                    if train:
                        teacher_action=env.expert_action()
                        label_ok=bool(env.priv.get("logs")) and task=="wood"
                    ob,reward,done,info=env.step_macro(name,macro(name,env.state))
                    if done and env.state["alive"] and env.mem.ticks<env.task.horizon-100 and not (env.task.stop_on_success and env.tracker.complete):
                        raise RuntimeError("Unexpected early live termination")
                except BaseException:
                    if train: budget.settle([(True,True,env.mem.ticks-before)])
                    raise
                stall=int(name.startswith("turn_") and policy.history.turns>=2)
                repeated+=stall
                if train:
                    cutoff=env.mem.decisions>=2157
                    budget.settle([(done or cutoff,False,env.mem.ticks-before)])
                    reward+=2*max(0,env.state["log"]-old["log"])-.14*stall
                    if "shelter" in info["newly"] or "sealed" in info["newly"]:reward+=8.
                    data.append((*policy.record,reward,done,teacher_action if label_ok else -1))
                    if env.mem.decisions%150==0:print(seed,env.mem.decisions,env.mem.ticks,name,flush=True)
                    if cutoff: break
                if done:break
        result=stats(env,policy,counts,repeated,phase)
        if not random:assert result["n"]==policy.calls==env.mem.decisions
        if train:
            last=0.
            if not data[-1][-2]:
                policy.decide(env.state,ob)
                last=policy.record[-1]
            np.savez_compressed(D/f"train/{seed}.npz",**{k:np.stack(v) for k,v in zip(
                       ("x","prior","mask","a","lp","v","r","done","label"),zip(*data))},bootstrap=last)
            write(f"train/{seed}.json",result)
        if record:
            from mc_rl.render import save_replay,render_replay
            out=D/"eval"/task
            path=save_replay(str(out),f"seed_{seed}",dict(frames=np.stack(env.frames),trace=env.trace,episode=result,seed=seed))
            result["replay"]=Path(render_replay(path)).relative_to(D).as_posix()
        print(phase,task,seed,result["score"],result["turn"],result["wood"],result["roof"],counts.most_common(5),flush=True)
        return result
    finally: env.close()
if __name__=="__main__":
    if sys.argv[1]=="train":
        rollout("online",sys.argv[2],int(sys.argv[3]),D/sys.argv[4])
    elif sys.argv[1]=="test":
        for i,t in enumerate(["survive_day","wood","shelter","nightfall","explore"]):
            rollout("dev",t,36300+i,D/sys.argv[2],kind="mock")

