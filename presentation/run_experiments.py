"""串行执行4号两组真实实验，严格共享预算，失败时不自动重试。"""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT/'runs/dapg'
STATUS = BASE/'pipeline_status.json'


def status(phase, **kwargs):
    row = dict(phase=phase, utc=datetime.now(timezone.utc).isoformat(), **kwargs)
    STATUS.write_text(json.dumps(row, indent=2), encoding='utf-8')
    print(json.dumps(row), flush=True)


if __name__ == '__main__':
    check = json.loads((ROOT/'evidence/agent4/real_gpu_preflight.json').read_text())
    assert check['passed']
    used_steps = 2400 + check['decision_steps']
    used_eps = 5 + check['completed_episodes']
    per_steps = (100000-used_steps)//2
    per_eps = (100-used_eps)//2
    plan = dict(prior_decision_steps=used_steps, prior_completed_episodes=used_eps,
                decision_budget_each=per_steps, episode_budget_each=per_eps,
                start_stage=3, device='cuda', num_envs=2,
                reason='DAgger已预训练；有限局数下包含survive_day，并保留已解锁早期任务采样')
    BASE.mkdir(exist_ok=True, parents=True)
    (BASE/'experiment_plan.json').write_text(json.dumps(plan, ensure_ascii=False, indent=2), encoding='utf-8')
    summaries = {}
    try:
        for mode, name in [('dapg','main'), ('ablation','no_bc')]:
            status('training_' + name, used_decisions=used_steps, used_episodes=used_eps)
            cmd = [sys.executable, '-u', str(ROOT/'presentation/train_agent4.py'),
                   '--run', 'runs/dapg/'+name, '--mode', mode, '--backend','wsl', '--env','minerl',
                   '--used-decisions',str(used_steps),'--used-episodes',str(used_eps),
                   '--decision-budget',str(per_steps),'--episode-budget',str(per_eps),
                   '--num-envs','2','--device','cuda','--seed','0','--start-stage','3']
            subprocess.run(cmd, cwd=ROOT, check=True)
            summary = json.loads((BASE/name/'budget_summary.json').read_text())
            used_steps += summary['decision_steps']
            used_eps += summary['episodes_finished']
            assert used_steps <= 100000 and used_eps <= 100
            summaries[name] = summary
        best = BASE/'main/best.pt'
        exported = False
        if best.is_file():
            import torch
            cp = torch.load(best, map_location='cpu', weights_only=True)
            assert all(torch.isfinite(t).all() for t in cp['state_dict'].values())
            target = ROOT/'weights/best.pt'
            target.parent.mkdir(exist_ok=True)
            if target.exists():
                raise FileExistsError('拒绝覆盖已有正式权重：'+str(target))
            shutil.copy2(best, target)
            exported = True
        status('completed', used_decisions=used_steps, used_episodes=used_eps,
               exported=exported, summaries=summaries)
    except BaseException as error:
        status('failed', error=repr(error), used_decisions_before_current_run=used_steps,
               used_episodes_before_current_run=used_eps)
        raise
