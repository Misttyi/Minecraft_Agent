"""One Python 3.8 MineRL worker. The policy and optimizer never run here."""
import contextlib, os, pickle, sys
from pathlib import Path
import numpy as np

def main():
    os.environ['JAVA_HOME']='/opt/minecraft-agent4/env38'
    os.environ['PATH']=os.environ['JAVA_HOME']+'/bin:'+os.environ['PATH']
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
    from mc_rl.display import ensure_display
    ensure_display(force_new=True)
    import minerl
    from evidence.agent2.phase2_expert_followup.typed_privileged import install
    from mc_rl.privileged import make_privileged_env, set_world_seed
    from survive_day import make_env
    install()
    train=sys.argv[1]=='train'
    print('MineRL',minerl.__file__, 'training_teacher',train,flush=True)
    env=None
    try:
        while True:
            cmd,data=pickle.load(sys.stdin.buffer)
            if cmd=='close': break
            if cmd=='reset':
                if env is None:
                    factory=make_privileged_env if train else make_env
                    env=factory(data,action_repeat=1,strip_reward=True,resolution=(64,64))
                elif not set_world_seed(env,data):
                    raise RuntimeError('seed reset unsupported')
                raw=env.reset()
                response=(dict(raw),dict(env.action_space.no_op()))
            elif cmd=='step':
                act=env.action_space.no_op()
                act.update(data)
                act['camera']=np.asarray(act['camera'],dtype=np.float32)
                raw,_,done,info=env.step(act)
                response=(dict(raw),bool(done),int(info['survival_steps']),bool(info.get('alive',True)))
            else: raise ValueError(cmd)
            pickle.dump(response,output,protocol=4)
            output.flush()
    except EOFError:
        pass
    finally:
        if env is not None:env.close()

if __name__=='__main__':
    output=sys.stdout.buffer
    with contextlib.redirect_stdout(sys.stderr):main()
