"""取得课程wheel后在Linux Python3.8下执行；只验证reset/一步/close，不训练。"""
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == '__main__':
    import minerl
    os.environ['JAVA_HOME'] = '/opt/minecraft-agent4/env38'
    os.environ['PATH'] = os.environ['JAVA_HOME'] + '/bin:' + os.environ['PATH']
    from mc_rl.display import ensure_display
    ensure_display(force_new=True)
    from survive_day import make_env
    env = make_env(1001, action_repeat=8, strip_reward=True)
    try:
        obs = env.reset()
        next_obs, reward, done, info = env.step(env.action_space.noop())
        result = dict(reset_ok=True, step_ok=True, keys=sorted(obs),
                      pov_shape=list(obs['pov'].shape), reward=float(reward), done=bool(done),
                      survival_steps=int(info.get('survival_steps', 0)))
        path = ROOT/'evidence/agent4/real_env_smoke.json'
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(result, indent=2), encoding='utf-8')
        print('REAL_ENV_RESET_OK', result)
    finally:
        env.close()
