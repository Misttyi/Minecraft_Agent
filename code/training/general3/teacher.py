from common import *
from mc_rl.task_env import TaskEnv,make_base_factory
from mc_rl.expert import Expert
from mc_rl.macros import MACROS,MACRO_INDEX
import numpy as np
def collect(seed):
    guard(seed,"demo")
    assert not (D/"freeze.json").exists()
    if (D/f"demo/{seed}.json").exists(): return
    env=TaskEnv(make_base_factory("minerl",privileged=True,action_repeat=8),expert=Expert(seed))
    images=[]; rows=[]
    try:
        obs=env.reset("wood",seed)
        for i in range(300):
            s=env.state
            ray=env.priv.get("ray") or {}
            logs=env.priv.get("logs") or []
            a=env.expert_action()
            if not logs and i%11==0: a=MACRO_INDEX["turn_right_big"]
            if not logs and i%11 in (1,2,3): a=MACRO_INDEX["forward_jump"]
            rows.append(dict(action=MACROS[a],pitch=s["pitch"],yaw=s["yaw"],ray=ray,logs=logs,wood=s["log"],t=env.mem.ticks))
            images.append(obs["pov"].copy())
            obs,_,done,info=env.step(a)
            if done: break
        np.savez_compressed(D/f"demo/{seed}.npz",images=np.stack(images))
        report=dict(seed=seed,n=len(rows),logs=env.state["log"],ticks=env.mem.ticks,ray=sum(r["ray"].get("type")=="log" for r in rows))
        print(report,flush=True)
        write(f"demo/{seed}.json",dict(**report,rows=rows))
    finally: env.close()
if __name__=="__main__":collect(int(sys.argv[1]))

