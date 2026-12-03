"""Verify v4 result files and generate the report source and local dashboard."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from mc_rl.render import _page

TASKS = {"tools": "工具", "hunt": "狩猎", "eat": "进食"}
MODELS = {"v3_baseline": "上一版 v3", "v4_candidate": "本轮 v4"}
SEEDS = (2800, 2801)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_text(path, content):
    with path.open("w", encoding="utf-8", newline="\n") as target:
        target.write(content)


def collect(allow_incomplete=False):
    run = ROOT / "runs/bc/rework_v4"
    manifest, validation, history = [read(run / name) for name in ("manifest.json", "validation.json", "history.json")]
    expected = {"v3_baseline": manifest["initial_sha256"], "v4_candidate": validation["checkpoint_sha256"]}
    old = ROOT / "runs/bc/rework_v3/dapg_repair/bc.pt"
    if sha(old) != expected["v3_baseline"] or sha(run / "bc.pt") != expected["v4_candidate"]:
        raise ValueError("Model checksum disagrees with the recorded experiment")
    episodes = {model: {} for model in MODELS}
    for model in MODELS:
        for task in TASKS:
            for seed in SEEDS:
                key = f"{task}_{seed}"
                folder = ROOT / "runs/eval/rework_v4" / model
                path = folder / f"{key}.json"
                if allow_incomplete and not path.exists():
                    continue
                result = read(path)
                ep = result["episode"]
                if (result["checkpoint_sha256"] != expected[model] or result["environment"] != "minerl" or
                        result["action_repeat"] != 8 or not result["deterministic"] or
                        (ep["task"], ep["seed"]) != (task, seed)):
                    raise ValueError(f"Invalid evaluation metadata: {path}")
                replay_path = folder / "replays" / f"{key}.npz"
                with np.load(replay_path, allow_pickle=False) as replay:
                    replay_episode = json.loads(replay["meta"].item())["episode"]
                    if replay_episode != ep or not len(replay["frames"]):
                        raise ValueError(f"Replay does not match its recorded episode: {path}")
                result["replay_sha256"] = sha(replay_path)
                episodes[model][key] = result
    return {"manifest": manifest, "validation": validation, "history": history, "episodes": episodes}


def pct(value):
    return f"{100 * value:.2f}%" if value is not None else "无样本"


def offline_rows(data):
    before, after = (data["validation"]["v4_validation"][key] for key in ("initial", "repaired"))
    yield "全部动作", before["samples"], pct(before["accuracy"]), pct(after["accuracy"])
    yield "稀有动作", before["rare_samples"], pct(before["rare_accuracy"]), pct(after["rare_accuracy"])
    yield "按类别平均", len(before["per_class"]), pct(before["macro_class_accuracy"]), pct(after["macro_class_accuracy"])
    for key, title in (("reacquisition", "主动找回动作区间"), ("bench_resupply", "缺料补回原台区间"),
                       ("full_to_meal", "满饱食到吃下区间"), ("equipped", "装备肉事件"), ("meal", "吃下事件")):
        a, b = (v["event_agreement"][key] for v in (before, after))
        yield title, a["samples"], pct(a["accuracy"]), pct(b["accuracy"])


def task_summary(data, model, task):
    matching = [row["episode"] for row in data["episodes"][model].values() if row["episode"]["task"] == task]
    if not matching:
        return "待完成"
    return f"{sum(ep['success'] for ep in matching)}/{len(matching)}"


def skill_detail(ep):
    if ep["task"] == "tools":
        return "，".join(f"{title} {ep['collected'].get(key, 0):g}" for key, title in (
            ("log", "原木"), ("stick", "木棍"), ("wooden_sword", "木剑"), ("wooden_pickaxe", "木镐")
        )) + f"，放台 {ep['events'].get('table_placed', 0)} 次"
    return (f"肉 {ep['collected'].get('meat', 0):g}，" +
            ("已吃下" if "ate" in ep["milestones"] else "未吃下")) if ep["task"] == "eat" else f"肉 {ep['collected'].get('meat', 0):g}"


def table_md(headers, rows):
    rows = [headers, ["---"] * len(headers), *rows]
    return "\n".join("| " + " | ".join(map(str, row)) + " |" for row in rows)


def table_html(headers, rows):
    def cells(row, tag):
        return "<tr>" + "".join(f"<{tag}>{item}</{tag}>" for item in row) + "</tr>"
    return "<div class='card'><table>" + cells(headers, "th") + "".join(cells(row, "td") for row in rows) + "</table></div>"


def build(data):
    run = ROOT / "runs/bc/rework_v4"
    dest = ROOT / "deliverables"
    offline_headers = ["v4 留出指标", "样本数或类别数", *MODELS.values()]
    game_headers = ["任务", *MODELS.values()]
    game_rows = [[label, *(task_summary(data, model, task) for model in MODELS)] for task, label in TASKS.items()]
    detail_rows = []
    for task, label in TASKS.items():
        for seed in SEEDS:
            cells = []
            for model in MODELS:
                result = data["episodes"][model].get(f"{task}_{seed}")
                if result is None:
                    cells.append("待完成")
                else:
                    ep = result["episode"]
                    cells.append(f"{'成功' if ep['success'] else '失败'} · {ep['score']:g}分 · {skill_detail(ep)}")
            detail_rows.append([label, seed, *cells])
    epoch = data["validation"]["selected_epoch"]
    draws = data["manifest"]["weighted_sample_draws_per_epoch"]
    total = sum(len(v) for v in data["episodes"].values())
    decisions = sum(r["episode"]["decisions"] for v in data["episodes"].values() for r in v.values())
    method = (
        f"基于 v3 修复权重继续做离线 BC。将 2 号 recovery_v4 的 2,949 条训练样本与原有 18,667 条合并。"
        f"训练样本共 21,616 条。对确认命中、拾取、装备、吃下、找回及工具补料区间额外抽取两次，每轮共 {draws:,} 次抽取。"
        f"学习率 5e-5，批量 256，训练 12 轮。采用旧留出块准确率、v1 类别平均准确率、v3 准确率和 v3 类别平均准确率等权选点，选中第 {epoch} 轮。"
    )
    limits = (
        "本轮 v4 的验证标签来自 5 个文件、4 个世界种子，包含经过筛选的成功轨迹和定向恢复片段。"
        "示范动作一致率无法衡量学生能否在游戏中走完全程。长区间可能由少量轨迹主导，装备和吃下各仅 1 条验证标签。"
    )
    evaluate = (
        f"两个冻结模型在 2800、2801 两个新种子上分别测试工具、狩猎、进食。"
        f"已记录 {total}/12 局、{decisions:,} 次评测决策。使用标准观测、贪心策略、动作重复 8。"
        "两次同种子运行中的出生点或实体仍可能不同，正式十种子生存成绩由 1 号验收。"
    )
    budget = "已有策略训练 77,261 次决策、99 局。本轮新训练全部离线，新增在线训练 0 回合。真实测试单列。"
    headings = ["任务", "种子", *MODELS.values()]
    report = "\n\n".join([
        "# Minecraft 恢复技能返工\n路线 3 · 3号 v4 阶段报告",
        "## 2 号数据与本轮训练",
        "2 号提交 e9efdf0 共记录 24 局。普通狩猎 5/6、进食 4/8、工具 5/6，定向失联狩猎 2/4。"
        "训练读取清单中的 12 个文件，验证读取 5 个文件。失败原局只用于诊断，已核验的找回片段可用于训练。",
        method, budget, "## v4 留出示范", table_md(offline_headers, list(offline_rows(data))), limits,
        "<!-- pagebreak -->", "## 真实 MineRL 对照", evaluate, table_md(game_headers, game_rows),
        table_md(headings, detail_rows),
        "逐局 JSON 和回放位于 runs/eval/rework_v4/。训练记录及校验值位于 runs/bc/rework_v4/。"
        "采集证据见 handoff/agent2_recovery_v4.md，复现命令见 handoff/agent3_rework_v4.md。",
    ]) + "\n"
    content = f"""<h1>3号 v4 返工 · 恢复技能</h1>
<p class='sub'>{method}</p>
<h2>开发集选点曲线</h2><div class='card'><div id='curve'></div></div>
<h2>v4 留出示范</h2>{table_html(offline_headers, list(offline_rows(data)))}<p class='muted'>{limits}</p>
<h2>真实 MineRL 对照</h2>{table_html(game_headers, game_rows)}<p class='muted'>{evaluate}</p>
{table_html(headings, detail_rows)}<p class='muted'>{budget}</p>"""
    plot = [[row["epoch"], row["selection_score"]] for row in data["history"]]
    script = """lineChart(document.getElementById('curve'),
    [{name:'开发集选点分数',color:cssVar('--s1'),points:DATA.curve}],
    {xLabel:'epoch',yMin:0,yMax:1,markers:[{x:DATA.selected,label:'选中'}],directLabels:false});"""
    summary = {**data, "history": [{"epoch": row["epoch"], "loss": row["loss"],
                                    "selection_score": row["selection_score"]} for row in data["history"]],
               "game_totals": {"episodes": total, "decisions": decisions}}
    save_text(run / "summary.json", json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    save_text(dest / "report_agent3_rework_v4.md", report)
    save_text(dest / "agent3_rework_v4_dashboard.html",
              _page("3号 v4 返工", content, {"curve": plot, "selected": epoch}, script))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-incomplete", action="store_true", help="Generate an explicitly partial report while jobs run.")
    build(collect(parser.parse_args().allow_incomplete))
