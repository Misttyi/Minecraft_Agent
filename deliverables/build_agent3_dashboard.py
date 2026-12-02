"""Build a self-contained, offline dashboard from recorded experiment results.

Run from any directory: python deliverables/build_agent3_dashboard.py
Incomplete evaluation directories are shown as incomplete, never as zero successes.
"""

import hashlib
import json
import sys
from html import escape
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.render import _page

TASKS = {"wood": "采木", "craft": "合成", "tools": "工具", "hunt": "狩猎", "eat": "进食"}
RUNS = {"dapg_repair": "DAPG + 本次修复", "dagger_refresh": "DAgger + 本次修复",
        "dapg_balance08": "较高平衡权重（探索）"}
EXPECTED = {"dapg_original": "83e674aa9372a09fa9178ad335b6ff1f0f442422c0514503fe7d7c873de118ba",
            "dapg_repair": "5998cc72bc5fa5fdf072f1944376cd6df9c3978ed6dc7823fc8233a5695e49e1"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def file_sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def collect():
    bc = ROOT / "runs/bc/rework_v3"
    runs = {}
    for key, name in RUNS.items():
        folder = bc / key
        val = read(folder / "validation.json")
        if file_sha(folder / "bc.pt") != val["checkpoint_sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch for {key}")
        hist = read(folder / "history.json")
        runs[key] = {"name": name, "validation": val,
                     "history": [{"epoch": row["epoch"], "loss": row["loss"],
                                  "selection_score": row["selection_score"],
                                  "old_accuracy": row["original_validation"]["accuracy"],
                                  "v1_accuracy": row["repair_v1_validation"]["accuracy"],
                                  "v1_macro": row["repair_v1_validation"]["macro_class_accuracy"]}
                                 for row in hist]}
    episodes = {}
    for model, expected_sha in EXPECTED.items():
        episodes[model] = {}
        folder = ROOT / "runs/eval/rework_v3" / model
        for task in TASKS:
            for seed in (2301, 2302):
                path = folder / f"{task}_{seed}.json"
                if not path.exists():
                    continue
                result = read(path)
                episode = result["episode"]
                if (result["checkpoint_sha256"] != expected_sha or result["environment"] != "minerl" or
                        episode["task"] != task or episode["seed"] != seed or not result["deterministic"]):
                    raise ValueError(f"Evaluation metadata mismatch: {path}")
                if result.get("replay"):
                    replay = ROOT / result["replay"]
                    with np.load(replay, allow_pickle=False) as content:
                        meta = json.loads(str(content["meta"].item()))
                        if (len(content["frames"]) == 0 or meta["seed"] != seed or
                                meta["episode"]["task"] != task or meta["episode"]["success"] != episode["success"]):
                            raise ValueError(f"Replay metadata mismatch: {replay}")
                    result["replay_sha256"] = file_sha(replay)
                episodes[model][f"{task}_{seed}"] = result
    evaluation_count = sum(len(v) for v in episodes.values())
    evaluation_decisions = sum(row["episode"]["decisions"] for group in episodes.values() for row in group.values())
    return {"runs": runs, "episodes": episodes,
            "dataset": {"original_train": 8008, "repair_v1_train": 5197, "v3_train": 5462,
                        "v3_validation": 2969},
            "budget": {"prior_training_decisions": 77261, "prior_training_episodes": 99,
                       "new_training_decisions": 0, "new_training_episodes": 0,
                       "evaluation_episodes": evaluation_count, "evaluation_decisions": evaluation_decisions}}


def ratio(v):
    return f"{100*v:.2f}%"


def build(data):
    rows = []
    for key, run in data["runs"].items():
        val = run["validation"]
        before, after = val["v3_validation"]["initial"], val["v3_validation"]["repaired"]
        rows.append(f"<tr><td>{escape(run['name'])}</td><td>{val['selected_epoch']}</td>"
                    f"<td>{ratio(before['accuracy'])} → {ratio(after['accuracy'])}</td>"
                    f"<td>{ratio(before['rare_accuracy'])} → {ratio(after['rare_accuracy'])}</td>"
                    f"<td>{ratio(before['macro_class_accuracy'])} → {ratio(after['macro_class_accuracy'])}</td></tr>")
    main = data["runs"]["dapg_repair"]["validation"]["v3_validation"]
    action_rows = []
    for action, label in (("chop", "砍木"), ("attack", "攻击"), ("equip_meat", "装备肉"), ("eat", "进食")):
        old = main["initial"]["per_class"].get(action, {"correct": 0, "count": 0})
        new = main["repaired"]["per_class"].get(action, {"correct": 0, "count": 0})
        action_rows.append(f"<tr><td>{label} <code>{action}</code></td><td>{old['correct']}/{old['count']}</td>"
                           f"<td>{new['correct']}/{new['count']}</td></tr>")
    eval_rows = []
    for task, name in TASKS.items():
        for seed in (2301, 2302):
            cells = []
            for model in EXPECTED:
                result = data["episodes"][model].get(f"{task}_{seed}")
                if result is None:
                    cells.append("<td class='muted'>未完成 / 未记录</td>")
                else:
                    episode = result["episode"]
                    status = "成功" if episode["success"] else "失败"
                    cells.append(f"<td>{status} / {episode['score']:.0f}分 / "
                                 f"{episode['decisions']}次决策</td>")
            eval_rows.append(f"<tr><td>{name}</td><td>{seed}</td>{''.join(cells)}</tr>")
    body = f"""<h1>3号返工：离线模仿与技能验证</h1>
<div class='sub'>基于2号 repair_v1 / foraging_v3 示范，以及4号已有 DAPG 检查点；此页面为阶段记录。</div>
<div class='stats'><div class='stat'><b>18,667</b><span>离线训练样本</span></div>
<div class='stat'><b>2,969</b><span>v3 按种子留出的动作样本</span></div>
<div class='stat'><b>0</b><span>本次新增在线训练局数</span></div></div>
<h2>离线学习曲线</h2><div class='card'><div id='curve'></div></div>
<p class='muted'>选点分数使用原示范留出块准确率、v1验证准确率和v1动作类别平均准确率；v3不用于主方案选epoch。
原示范按连续块而非按完整回合切分。探索性0.8方案在看过第一次v3结果后启动，不是独立复验。</p>
<h2>v3 示范留出样本：动作一致率</h2><div class='card'><table><tr><th>方案</th><th>选定epoch</th><th>全部动作</th><th>稀有动作</th><th>按动作类别平均</th></tr>{''.join(rows)}</table></div>
<p class='muted'>v3验证集由成功示范筛选而来；按种子与示范训练集隔离，但4号历史在线训练用过1000–1999种子，
其中1824确已出现；因此不能称为相对全部历史训练严格未见。准确率只是动作模仿指标，不等于技能成功率。</p>
<div class='card'><table><tr><th>动作</th><th>原DAPG</th><th>修复候选</th></tr>{''.join(action_rows)}</table></div>
<h2>真实 MineRL：冻结策略的小样本测试</h2><div class='card'><table><tr><th>任务</th><th>种子</th><th>原DAPG</th><th>本次修复</th></tr>{''.join(eval_rows)}</table></div>
<p class='muted'>TaskEnv 原有任务成功标准；标准观测、动作重复8、无专家和无参数更新。每种任务只有两个种子，
用于发现问题，不能代表正式固定10种子测评或总体成功率；分数不是课程得分。同种子也不保证游戏过程完全相同。</p>
<h2>预算和未完成事项</h2><div class='card'>既有策略训练台账：77,261次决策、99个已结束训练局。
本次是离线BC，新增训练决策和训练局均为0；冻结策略评估另外记录 {data['budget']['evaluation_episodes']} 局、
{data['budget']['evaluation_decisions']:,} 次决策。是否允许再训练应由组长和课程口径确认。
课程正式接口、固定10种子、完整一天生存、技能链及最终候选选择仍需由小组验证。</div>"""
    script = r"""
const runs=Object.values(DATA.runs);const color=i=>cssVar(SERIES[i%8]);
const series=runs.map((r,i)=>({name:r.name,color:color(i),points:r.history.map(h=>[h.epoch,h.selection_score])}));
lineChart(document.getElementById('curve'),series,{xLabel:'epoch',yMin:0,yMax:1,height:230,right:20,directLabels:false});
const legendContainer=document.createElement('div');legendContainer.className='legend';
runs.forEach((r,i)=>{const item=document.createElement('span');item.innerHTML='<i style="background:'+color(i)+'"></i>'+r.name;legendContainer.appendChild(item);});
document.getElementById('curve').before(legendContainer);
"""
    return _page("3号返工实验看板", body, data, script)


def main():
    data = collect()
    output = ROOT / "runs/bc/rework_v3/summary.json"
    with output.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    dashboard = ROOT / "deliverables/agent3_rework_dashboard.html"
    with dashboard.open("w", encoding="utf-8", newline="\n") as handle:
        handle.write(build(data))
    print(f"Wrote {output.relative_to(ROOT)} and {dashboard.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
