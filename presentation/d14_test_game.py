"""One fresh standard MineRL world for a matched Agent 3 development test."""
import os, sys, pickle, contextlib
from pathlib import Path
import numpy as np

def main(out):
    os.environ['JAVA_HOME']='/opt/minecraft-agent4/env38'
    os.environ['PATH']=os.environ['JAVA_HOME']+'/bin:'+os.environ['PATH']
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from mc_rl.display import ensure_display
    ensure_display(force_new=True)
    import minerl
    from survive_day import make_env
    seed=int(sys.argv[1])
    print('Standard MineRL',minerl.__file__,seed,flush=True)
    env=make_env(seed,action_repeat=8,strip_reward=True,resolution=(64,64))
    try:
        raw=env.reset()
        pickle.dump((dict(raw),dict(env.action_space.no_op())),out,protocol=4)
        out.flush()
        while True:
            msg=pickle.load(sys.stdin.buffer)
            if msg is None:break
            act=env.action_space.no_op()
            act.update(msg)
            act['camera']=np.asarray(act['camera'],dtype=np.float32)
            raw,_,done,info=env.step(act)
            pickle.dump((dict(raw),bool(done),int(info['survival_steps']),bool(info.get('alive',True))),out,protocol=4)
            out.flush()
    except EOFError:
        pass
    finally:
        env.close()

if __name__=='__main__':
    out=sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):
        main(out)
