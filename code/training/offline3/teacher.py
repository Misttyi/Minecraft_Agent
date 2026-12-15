from common import *
from mc_rl.task_env import TaskEnv,make_base_factory
from mc_rl.expert import Expert
from mc_rl.macros import MACROS,expand
import food_teacher as ft
import numpy as np

def collect(seed,split):
    open_training()
    if split not in ("food","wood","mine"):raise ValueError(split)
    guard(seed,split)
    if (D/f"demo/{seed}.json").exists():return
    task={"food":"eat","wood":["wood","craft","tools"][seed%3],"mine":"torch"}[split]
    env=TaskEnv(make_base_factory("minerl",privileged=True,action_repeat=8),expert=Expert(seed))
    t=ft.Teacher(seed)
    imgs=[]; rows=[]
    try:
        ob=env.reset(task,seed)
        assert str(env.base.env.task.world_seed)==str(seed) and env.priv is not None
        for i in range(460 if split!="wood" else 310):
            s=env.state; priv=env.priv
            ray=priv.get("ray") or {}
            logs=priv.get("logs") or []
            labels=ft.targets(s,priv)
            if split=="food" and not s["meat"]:
                a=t.act(s,priv,env.mem.ticks)
                name="attack" if a.get("attack") else ("forward_jump" if a.get("forward") else "noop")
                steps=[a]
            else:
                name=MACROS[env.expert_action()]
                if split!="food" and not logs and s["log"]<3 and not s["planks"] and not s["wooden_pickaxe"] and name in ("turn_left_big","turn_right_big","forward","forward_jump","noop"):
                    if i%11==0:name="turn_right_big"
                    elif i%11<4:name="forward_jump"
                steps=[{"attack":1}]*9 if name=="chop" else expand(name,s,8)
            rows.append(dict(action=name,t=env.mem.ticks,ray=ray,logs=logs,labels=labels,state={k:v for k,v in s.items() if isinstance(v,(str,float,int,bool))},camera=np.asarray(steps[0].get("camera",[0,0])).tolist()))
            imgs.append(ob["pov"].copy())
            ob,_,done,info=env.step_macro(name,steps)
            if done:break
        np.savez_compressed(D/f"demo/{seed}.npz",images=np.stack(imgs))
        meta=dict(seed=seed,task=task,n=len(rows),ticks=env.mem.ticks,logs=int(env.tracker.collected["log"]),meat=int(env.tracker.collected["meat"]),targets=sum(bool(r["labels"]) for r in rows),trunk=sum(r["ray"].get("type")=="log" for r in rows),milestones=list(env.tracker.done))
        write(f"demo/{seed}.json",dict(**meta,rows=rows))
        print(meta)
    finally:env.close()
if __name__=="__main__":collect(int(sys.argv[1]),sys.argv[2])
