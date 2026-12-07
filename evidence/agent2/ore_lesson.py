"""Find natural wood-and-ore spawns for a targeted real torch lesson; log every reset."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

from evidence.agent2.collect import DATA, EVIDENCE, ROOT, observed_factory, record_episode
from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv
from survive_day.constants import EVAL_SEEDS


def run(seeds, limit):
    if set(seeds).intersection(EVAL_SEEDS):
        raise ValueError("Official evaluation seeds are reserved")
    packet=[]
    env=TaskEnv(observed_factory(packet),expert=Expert(seeds[0]),record=True)
    revision=hashlib.sha256((ROOT/"mc_rl/expert.py").read_bytes()).hexdigest()
    successes=0
    try:
        for seed in seeds:
            stem=f"torch_{seed}_ore"
            marker=DATA/(stem+".jsonl")
            if marker.exists():
                successes+=int(json.loads(marker.read_text())["success"])
                if successes>=limit: break
                continue
            obs=env.reset("torch",seed)
            grid=np.asarray(env.priv["grid"]).reshape(9,21,21)
            exposed=0
            for h,z,x in np.argwhere(grid==6):
                if 0<h<8 and 0<x<20 and 0<z<20:
                    exposed+=int(any(grid[h+dh,z+dz,x+dx]==1 for dh,dz,dx in
                                    ((1,0,0),(0,0,1),(0,0,-1),(0,1,0),(0,-1,0))))
            logs=sum(-1<=p[1]<=4 for p in env.priv["logs"])
            accepted=bool(logs and exposed)
            with (EVIDENCE/f"ore_screen_{seeds[0]}.jsonl").open("a",encoding="utf8") as f:
                f.write(json.dumps(dict(seed=seed,logs=logs,exposed=exposed,accepted=accepted))+"\n")
            if accepted:
                record_episode(env,packet,obs,"minerl",DATA,stem,marker,revision)
                successes+=int(json.loads(marker.read_text())["success"])
                if successes>=limit: break
    finally:
        env.close()


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("seeds",nargs="+",type=int)
    p.add_argument("--successes",default=1,type=int)
    args=p.parse_args()
    run(args.seeds,args.successes)

