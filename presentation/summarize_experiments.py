"""从真实训练日志生成4号交接数据；不替代1号固定种子评测。"""
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding='utf-8').splitlines() if line.strip()]


if __name__ == '__main__':
    dest = ROOT/'evidence/agent4'
    dest.mkdir(parents=True, exist_ok=True)
    report = {'scope': 'training tasks, not fixed-seed formal evaluation', 'runs': {}}
    for name in ('main','no_bc'):
        run = ROOT/'runs/dapg'/name
        if not (run/'budget_summary.json').is_file():
            continue
        metrics = rows(run/'metrics.jsonl')
        episodes = rows(run/'episodes.jsonl')
        manifest = json.loads((run/'input_manifest.json').read_text(encoding='utf-8'))
        per_task = {}
        for task in sorted({ep['task'] for ep in episodes}):
            group = [ep for ep in episodes if ep['task']==task]
            per_task[task] = dict(episodes=len(group), success=sum(bool(ep['success']) for ep in group),
                                 mean_score=float(np.mean([ep['score'] for ep in group])),
                                 median_survival=float(np.median([ep['survival_steps'] for ep in group])))
        report['runs'][name] = dict(budget=json.loads((run/'budget_summary.json').read_text()),
                       initialization_sha256=manifest['init_sha256'], config=manifest['config'],
                       per_task=per_task, updates=len(metrics),
                       checkpoints={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                    for p in (run/'best.pt',run/'last.pt') if p.is_file()},
                       finite_metrics=all(np.isfinite(row.get(key,0)) for row in metrics
                                        for key in ('pg_loss','vf_loss','entropy','approx_kl','bc_loss')))
    if len(report['runs'])==2:
        a,b = [report['runs'][name] for name in ('main','no_bc')]
        assert a['initialization_sha256']==b['initialization_sha256']
        changed = {k:[a['config'][k],b['config'][k]] for k in a['config'] if a['config'][k]!=b['config'][k]}
        report['config_differences'] = changed
        assert set(changed)=={'bc_coef'}
    (dest/'training_comparison.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    lines = ['# 4号真实训练结果（非正式10种子评测）','',
             '|实验|实际决策|结束局|更新数|有合格best.pt|指标有限|',
             '|---|---:|---:|---:|---|---|']
    for name, value in report['runs'].items():
        b = value['budget']
        lines.append(f"|{name}|{b['decision_steps']}|{b['episodes_finished']}|{value['updates']}|{b['best_eligible']}|{value['finite_metrics']}|")
    lines += ['', '逐任务训练结果、配置和模型SHA256见training_comparison.json。',
              '训练任务/训练种子不同于正式固定10种子，不能把本表当作正式生存成绩。',
              '两组相同初始化、分配预算与随机种子，但异步环境调度、策略选择和提前终止可导致实际轨迹与消耗不同。',
              '初始化与训练均使用团队旧框架；最终课程v1.2.0加载兼容性需单独验证。']
    (dest/'training_comparison.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(json.dumps({k:v['budget']['decision_steps'] for k,v in report['runs'].items()}))
