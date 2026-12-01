"""两组完成后生成训练交接包；不生成尚无正式评测依据的PPT。"""
from pathlib import Path
import shutil
import subprocess
import sys
import json
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = Path('C:/Users/hyw_0/Documents/Codex/2026-11-24/c-users-hyw-0-desktop-project/outputs/agent4_20261201_training')

if __name__ == '__main__':
    for name in ('main','no_bc'):
        assert (ROOT/'runs/dapg'/name/'budget_summary.json').is_file(), name
    subprocess.run([sys.executable, str(ROOT/'presentation/summarize_experiments.py')],cwd=ROOT,check=True)
    from mc_rl.render import render_dashboard
    render_dashboard([str(ROOT/'runs/dapg'/n) for n in ('main','no_bc')],str(ROOT/'evidence/agent4/ppo_dashboard.html'))
    OUT.mkdir(parents=True,exist_ok=True)
    for name in ('main','no_bc'):
        source=ROOT/'runs/dapg'/name
        dest=OUT/name
        dest.mkdir(exist_ok=True)
        for filename in ('budget_summary.json','metrics.jsonl','episodes.jsonl','config.json','input_manifest.json','log.txt','best.pt','last.pt'):
            if (source/filename).is_file():
                shutil.copy2(source/filename,dest/filename)
    shutil.copytree(ROOT/'evidence/agent4',OUT/'evidence',dirs_exist_ok=True)
    (OUT/'code/mc_rl').mkdir(parents=True,exist_ok=True)
    shutil.copy2(ROOT/'mc_rl/ppo.py',OUT/'code/mc_rl/ppo.py')
    completion = '\n\n## 自动完成记录\n\nDAPG与无BC消融均已结束；实际训练预算和异常情况见evidence/agent4/training_comparison.json。这里只是训练完成，固定10种子正式评测、技能核验和最终PPT仍待下游成员。\n'
    original = (ROOT/'handoff/agent4.md').read_text(encoding='utf-8')
    (OUT/'agent4_handoff.md').write_text(completion + '\n' + original, encoding='utf-8')
    (OUT/'README.md').write_text('# 4号真实训练交付\n\n两组训练已完成；统计见evidence/training_comparison.md。main/best.pt为按训练survive_day得分选出的候选，不能代替固定10种子正式评测。无best.pt时说明该候选未满足选取条件，不能用last.pt冒充。\n\n1号需要在统一正式接口中评测主模型与消融；3号读取各目录的JSON/JSONL更新报告；最终PPT仍等待正式成绩和技能核验。当前模型为团队旧框架格式，课程v1.2.0提交需转换并验证。\n',encoding='utf-8')
    print('AGENT4_TRAINING_PACKAGE_READY',OUT,flush=True)
