"""真实环境小规模前置验证；记录实际交互，不更新权重。"""
import json
from pathlib import Path
import sys
import numpy as np
import torch
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.models import load_checkpoint, to_tensors
from mc_rl.task_env import as_batch
from wsl_vec_env import WSLVecEnv

if __name__ == '__main__':
    torch.set_num_threads(2)
    assert torch.cuda.is_available()
    run = ROOT/'runs/dapg/real_preflight'
    run.mkdir(parents=True, exist_ok=True)
    model, _ = load_checkpoint(str(ROOT/'runs/dagger/bc.pt'), 'cuda', upgrade=True)
    spec = dict(kind='minerl', expert=True, privileged=True, action_repeat=8, launch_stagger=3.)
    vec = WSLVecEnv(2, spec, run)
    count, episodes = 0, 0
    try:
        obs, labels = vec.reset(['wood', 'survive_day'], [1001, 1002])
        initial = [{k: list(v.shape) for k,v in o.items()} for o in obs]
        for _ in range(16):
            batch = to_tensors(as_batch(obs), 'cuda')
            assert all(np.isfinite(o['vec']).all() for o in obs)
            with torch.no_grad():
                actions, logp, value = model.act(batch)
            assert torch.isfinite(logp).all() and torch.isfinite(value).all()
            assert batch['mask'].gather(1, actions[:, None]).all()
            for i in range(2):
                assert labels[i] >= 0 and obs[i]['mask'][labels[i]]
                vec.step_one(i, int(actions[i]), ['wood','survive_day'][i], 1001+i, False)
                count += 1
            waiting = {0, 1}
            while waiting:
                for i, result in vec.poll(waiting):
                    obs[i], reward, done, info, labels[i] = result
                    if info.get('crash'):
                        raise RuntimeError('真实Minecraft step崩溃')
                    episodes += int(done)
                    waiting.remove(i)
        summary = dict(passed=True, device=torch.cuda.get_device_name(),
                       decision_steps=count, completed_episodes=episodes, initial_shapes=initial)
        (ROOT/'evidence/agent4/real_gpu_preflight.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
        print('REAL_GPU_PREFLIGHT_OK', summary, flush=True)
    finally:
        (run/'budget.json').write_text(json.dumps(dict(decision_steps=count, completed_episodes=episodes)), encoding='utf-8')
        vec.close()
