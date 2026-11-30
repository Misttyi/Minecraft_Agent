"""从交接日志生成离线看板，保留课程框架的 PPO 看板入口。"""

import json
import sys
from html import escape
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mc_rl.render import _page
from survive_day.constants import EVAL_SEEDS


CHARTS = """
const groups = [{name:'BC', rows: DATA.bc}, ...DATA.dagger.map((r, i) =>
  ({name:'DAgger ' + (i + 1), rows:r.epochs}))];
const series = key => groups.map((g,i) => ({name:g.name, color:cssVar(SERIES[i % 8]),
  points:g.rows.map(r => [r.epoch,r[key]])}));
legend(document.querySelector('#curves'), series('loss'));
lineChart(document.querySelector('#loss'),series('loss'),{xLabel:'训练轮次',yMin:0,height:230});
lineChart(document.querySelector('#acc'),series('val_acc'),{xLabel:'训练轮次',yMin:0,yMax:1,height:230});
lineChart(document.querySelector('#rare'),series('val_rare_acc'),{xLabel:'训练轮次',yMin:0,yMax:1,height:230});
if (DATA.ppo.length) {
  const runs = DATA.ppo.map((r,i) => ({name:r.name,color:cssVar(SERIES[i % 8]),points:r.points}));
  legend(document.querySelector('#ppo-legend'), runs);
  lineChart(document.querySelector('#ppo-score'), runs, {xLabel:'环境刻',yMin:0,yMax:100,height:240});
}
"""


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding="utf-8"))


def percentage(value):
    return "样本不足" if value is None else f"{value:.1%}"


def table(headers, rows):
    head = "".join(f"<th>{escape(str(x))}</th>" for x in headers)
    body = "".join("<tr>" + "".join(f"<td>{escape(str(x))}</td>" for x in row) + "</tr>" for row in rows)
    return f"<div class='card' style='overflow-x:auto'><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"


def eval_table(inputs, seeds):
    episodes_by_model = {}
    summaries = []
    for label, path in inputs:
        episodes = read_json(path)["episodes"] if (ROOT / path).is_file() else []
        by_seed = {ep["seed"]: ep for ep in episodes}
        if not episodes or len(by_seed) != len(episodes) or set(by_seed) != set(seeds):
            summaries.append((label, "待完整评测", "待完整评测", path))
            continue
        episodes_by_model[label] = by_seed
        alive = sum(ep["survival_steps"] >= 23800 and (ep.get("life") or 0) > 0 for ep in episodes)
        summaries.append((label, f"{median(ep['survival_steps'] for ep in episodes):,.1f}", f"{alive}/{len(seeds)}", path))
    summary = table(("策略", "中位存活游戏刻", "活过一天", "数据来源"), summaries)
    if not episodes_by_model:
        return summary
    details = table(("种子", *episodes_by_model),
                    [(seed, *(episodes[seed]["survival_steps"] for episodes in episodes_by_model.values()))
                     for seed in seeds])
    return summary + f"<details><summary>逐种子存活游戏刻</summary>{details}</details>"


def main():
    bc_path = "runs/bc/bc_history.json"
    real_dagger = (ROOT / "runs/dagger/dagger_history.json").is_file()
    dagger_path = "runs/dagger/dagger_history.json" if real_dagger else "runs/dagger/mock/dagger_history.json"
    bc = read_json(bc_path)
    dagger = read_json(dagger_path)
    best = next(row for row in reversed(bc) if row.get("best"))
    dagger_label = "真实 MineRL" if real_dagger else "mock"
    round_rows = [
        (row["round"] + 1, f"{row['beta']:g}", row["labeled_samples"], row["completed_episodes"],
         f"{row['disagreements']}/{row['student_compared']} · {percentage(row['disagreement_rate'])}",
         percentage(row["bc"]["val_acc"]), percentage(row["bc"]["val_rare_acc"]), row["bc"]["val_rare_samples"])
        for row in dagger
    ]
    counts = table(("动作", "训练样本", "验证样本", "验证准确率"),
                   [(name, count, best["val_class_counts"][name], percentage(best["per_class"].get(name)))
                    for name, count in best["train_class_counts"].items()])
    course_eval = [
        ("noop", "results/noop.json"), ("daytime", "results/daytime.json"),
        ("random_macro", "results/random_macro.json"), ("DAgger · CLI", "runs/eval/dagger.json"),
        ("DAPG · CLI", "runs/eval/policy.json"), ("关闭持续 BC · CLI", "runs/eval/ablation.json"),
        ("DAPG · 正式接口", "results/policy.json"),
    ]
    mock_eval = [
        ("BC", "runs/bc/mock-eval/policy.json"),
        ("真实训练 DAgger", "runs/dagger/real-checkpoint-mock-eval/policy.json"),
        ("mock 训练 DAgger", "runs/dagger/mock-eval/policy.json"),
    ]
    ppo_runs = []
    for pattern in ("dapg*/metrics.jsonl", "ablation*/metrics.jsonl"):
        for path in sorted((ROOT / "runs").glob(pattern)):
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
            points = [[row["ticks"], row["mean_score"]] for row in rows if "ticks" in row and "mean_score" in row]
            if points:
                ppo_runs.append({"name": path.parent.name, "points": points,
                                 "source": path.relative_to(ROOT).as_posix()})
    ppo_section = "<p class='sub'>待 4 号交付训练日志。</p>"
    if ppo_runs:
        sources = "、".join(escape(run["source"]) for run in ppo_runs)
        ppo_section = (f"<div class='card'><div id='ppo-legend'></div><div id='ppo-score'></div></div>"
                       f"<p class='muted'>曲线为各组训练中的平均任务分。来源 {sources}。</p>")
    body = f"""
<h1>Minecraft 生存策略训练看板</h1>
<p class="sub">BC 使用真实老师示范。DAgger 采样环境为 {dagger_label}。存活指标采用 23800 游戏刻且角色存活。</p>
<h2>BC 与 DAgger 学习曲线</h2>
<p class="sub">BC 选用第 {best['epoch']} 轮，验证准确率 {percentage(best['val_acc'])}，稀有动作准确率
{percentage(best['val_rare_acc'])}（{best['val_rare_samples']} 条）。稀有动作占当前数据集不到 2%。</p>
<div id="curves"></div>
<div class="grid2"><div class="card"><h3>加权交叉熵</h3><div id="loss"></div></div>
<div class="card"><h3>总体准确率</h3><div id="acc"></div></div>
<div class="card"><h3>稀有动作准确率</h3><div id="rare"></div></div></div>
<p class="muted">来源 <code>{bc_path}</code> 与 <code>{dagger_path}</code>。不同轮次的训练集和验证样本量会变化。</p>
<h2>DAgger 采样</h2>
{table(("轮次", "老师接管概率", "新增有效标签", "完成局数", "学生分歧", "总体准确率", "稀有准确率", "稀有样本"), round_rows)}
<p class="muted">分歧率的分母包含执行学生动作且有有效老师标签的状态。</p>
<details><summary>BC 每类动作的样本数与验证准确率</summary>{counts}</details>
<h2>PPO 微调与消融曲线</h2>
{ppo_section}
<h2>真实 MineRL 评测</h2>
{eval_table(course_eval, EVAL_SEEDS)}
<h2>Mock 检查</h2>
<p class="sub">三套权重使用相同的 mock 种子 2001–2010。真实 DAgger 的技能表现由真实回放和正式评测核验。</p>
{eval_table(mock_eval, range(2001, 2011))}
"""
    curve_keys = ("epoch", "loss", "val_acc", "val_rare_acc")
    payload = {
        "bc": [{k: row[k] for k in curve_keys} for row in bc],
        "dagger": [{"epochs": [{k: row[k] for k in curve_keys} for row in r["bc_history"]]} for r in dagger],
        "ppo": ppo_runs,
    }
    path = ROOT / "deliverables" / "dashboard.html"
    with path.open("w", encoding="utf-8", newline="\n") as output:
        output.write(_page("Minecraft 生存策略训练看板", body, payload, CHARTS))


if __name__ == "__main__":
    main()
