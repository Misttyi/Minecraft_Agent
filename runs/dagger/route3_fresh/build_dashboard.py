"""Build the route 3 imitation dashboard from this run's logs."""

import json
from html import escape
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
BC = ROOT / "runs/bc/route3_fresh"
DAGGER = ROOT / "runs/dagger/route3_fresh"
OUT = ROOT / "deliverables/dashboard.html"


def read_json(path, default=None):
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else default


def table(headers, rows):
    headings = "".join(f"<th scope='col'>{escape(title)}</th>" for title in headers)
    body = "".join("<tr>" + "".join(f"<td>{cell}</td>" for cell in row) + "</tr>" for row in rows)
    return f"<table><thead><tr>{headings}</tr></thead><tbody>{body}</tbody></table>"


def chart(title, epochs, series, domain, color, as_percent=False):
    top, bottom = 19, 157
    width, left, right = 510, 53, 486
    last = len(epochs) - 1
    x = [left + (right - left) * i / max(1, last) for i in range(len(epochs))]
    coords = [bottom - value / domain * (bottom - top) for value in series]
    points = " ".join(f"{xi:.2f},{yi:.2f}" for xi, yi in zip(x, coords))
    ticks = []
    for fraction in (0, 1 / 3, 2 / 3, 1):
        y = bottom - fraction * (bottom - top)
        label = f"{domain * fraction:.0%}" if as_percent else f"{domain * fraction:.1f}"
        ticks.append(f"<path class='grid' d='M{left} {y}H{right}'/>"
                     f"<text x='{left - 9}' y='{y + 4}' text-anchor='end'>{label}</text>")
    for i in sorted({0, last // 3, 2 * last // 3, last}):
        ticks.append(f"<text x='{x[i]:.2f}' y='179' text-anchor='middle'>{epochs[i]}</text>")
    dots = "".join(f"<circle cx='{a:.2f}' cy='{b:.2f}' r='3.3' fill='{color}'>"
                   f"<title>第 {ep} 轮，{value:.3f}</title></circle>"
                   for ep, value, a, b in zip(epochs, series, x, coords))
    return (f"<figure><figcaption>{title}</figcaption>"
            f"<svg viewBox='0 0 {width} 190' role='img' aria-label='{title}'>"
            f"{''.join(ticks)}<polyline points='{points}' fill='none' stroke='{color}' stroke-width='2.6'/>"
            f"{dots}</svg><small>横轴为 BC 训练轮次</small></figure>")


def main():
    history = read_json(BC / "bc_history.json")
    selection = read_json(BC / "selection.json")
    dagger = read_json(DAGGER / "dagger_history.json", [])
    budget = read_json(DAGGER / "budget.json")
    smoke = read_json(DAGGER / "smoke/budget.json")["used"]
    epochs = [row["epoch"] for row in history]
    runs = (
        ("BC 验证集最优", BC / "heldout_best"), ("BC 最后一轮", BC / "last"),
        ("DAgger 第 1 轮", DAGGER / "frozen_round_1"), ("DAgger 第 2 轮", DAGGER / "frozen_round_2"),
        ("DAgger", DAGGER / "development"),
    )
    config = read_json(BC / "config.json")["source"]

    dev = []
    days = {}
    for name, folder in runs:
        development = read_json(folder / "development.json", {"episodes": []})
        for ep in development["episodes"]:
            if ep["task"] == "survive_day":
                days[name] = ep
            href = escape("../" + ep["replay"], quote=True)
            shelter = ep["first_events"].get("shelter", "—")
            dev.append([name, str(ep["seed"]), escape(ep["task"]), str(ep["survival_steps"]),
                        f"{ep['score']:.0f}", "达成" if ep["success"] else "未达成", str(shelter),
                        escape(ep.get("death_cause") or "—"), f"<a href='{href}'>查看</a>"])

    budget_line = "真实 DAgger 采样待结算。"
    if budget:
        used = budget["used"]
        reasons = {"planned_windows_complete": "计划窗口结束", "decision_cap": "达到决策上限",
                   "episode_cap": "达到局数上限", "interrupted": "运行中断", "running": "仍在训练"}
        samples = sum(row["new_samples"] for row in budget["rounds"])
        budget_line = (f"真实训练已计 {used['decisions']:,} 次决策和 {used['episodes']} 局。"
                       f"保留 {samples:,} 个新样本。{reasons[budget['stop_reason']]}。")
    correction_rows = []
    dagger_rows = []
    for row in dagger:
        bc = next((ep for ep in reversed(row["bc"]) if ep.get("best")), None)
        dagger_rows.append([str(row["round"]), str(row["beta"]), f"{row['decisions']:,}",
                            str(row["episodes"]), str(row["new_samples"]), f"{row['student_fraction']:.1%}",
                            f"{row['disagreement']:.1%}", f"{bc['val_rare_acc']:.1%}" if bc else "—"])
        case = row["common_correction"]
        if case:
            correction_rows.append([str(row["round"]), escape(case["task"]), str(case["seed"]),
                                    escape(case["student"]), escape(case["teacher"]), str(case["count"])])

    dev_table = (table(["候选", "种子", "任务", "游戏刻", "任务分", "结果", "首次庇护", "死因", "回放"], dev)
                 if dev else "等待真实开发结果。")
    round_table = table(["轮次", "β", "决策", "计入局数", "新增", "学生出手", "分歧率", "稀有准确率"],
                        dagger_rows) if dagger_rows else ""
    cases = table(["轮次", "任务", "种子", "学生宏动作", "老师标签", "次数"], correction_rows) if correction_rows else ""
    candidate = "真实冻结选点进行中"
    if selection:
        chosen = history[-1] if selection["candidate"] == "last" else next(
            row for row in reversed(history) if row.get("best"))
        candidate = f"选用第 {chosen['epoch']} 轮"
    day_note = ""
    if selection and "DAgger" in days:
        after = days["DAgger"]
        before = days["BC 最后一轮" if selection["candidate"] == "last" else "BC 验证集最优"]
        first_log = after["first_events"].get("log1")
        log_note = f"DAgger 于第 {first_log:,} 刻采到首根原木。" if first_log is not None else ""
        day_note = (f"<p>全天种子 {after['seed']} 上，BC 存活 {before['survival_steps']:,} 刻，"
                    f"DAgger 存活 {after['survival_steps']:,} 刻。{log_note}</p>")
    html = f"""<!doctype html>
<html lang="zh-CN">
<head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>MineRL 路线 3 · 模仿学习阶段看板</title>
<style>
:root{{color-scheme:light;--ink:#15241f;--muted:#51615a;--line:#dbe6e0;--accent:#19684d}}
*{{box-sizing:border-box}}body{{margin:0;background:#f3f7f4;color:var(--ink);font:16px/1.65 "Microsoft YaHei","Noto Sans CJK SC",sans-serif}}
main{{max-width:1120px;margin:0 auto;padding:48px 26px 42px}}h1,h2,p{{margin:0}}h1{{font-size:clamp(30px,4.6vw,46px);line-height:1.2;letter-spacing:-.035em}}
h2{{font-size:24px;line-height:1.3;margin-bottom:12px}}p{{margin:8px 0;color:var(--muted)}}header{{padding-bottom:20px;border-bottom:1px solid var(--line)}}section{{margin-top:26px}}
.charts{{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px}}figure{{margin:0;background:white;border:1px solid var(--line);border-radius:10px;padding:13px 14px}}
figcaption{{font-weight:650}}svg{{display:block;width:100%;height:auto;overflow:visible}}svg text{{font-size:13px;fill:var(--muted)}}.grid{{stroke:var(--line);fill:none}}
small{{color:var(--muted)}}.scroll{{overflow-x:auto;margin:10px 0 14px}}table{{border-collapse:collapse;width:100%;background:white;font-variant-numeric:tabular-nums}}
td,th{{border-bottom:1px solid var(--line);padding:7px 11px;text-align:left;white-space:nowrap}}th{{color:#254b3b;background:#eaf2ed}}a{{color:var(--accent)}}code{{font-size:.88em;overflow-wrap:anywhere}}
@media(max-width:800px){{.charts{{grid-template-columns:1fr}}figure svg{{max-width:520px}}main{{padding-top:26px}}}}
@media print{{@page{{size:A4;margin:10mm}}body{{background:#fff;font-size:11px}}main{{padding:0;width:100%}}header{{padding-bottom:10px}}h1{{font-size:26px}}h2{{font-size:17px;margin-bottom:7px}}section{{margin-top:12px}}p{{margin:5px 0}}figure, tr{{break-inside:avoid}}figure{{padding:7px 9px}}figure svg{{max-height:88px}}thead{{display:table-header-group}}td,th{{padding:2px 5px}}.scroll{{margin:5px 0 7px}}.charts{{grid-template-columns:repeat(3,minmax(0,1fr))}}}}
</style></head>
<body><main>
<header><h1>MineRL 路线 3 · 模仿学习</h1>
<p>3 号阶段结果。真实 MineRL 开发种子用于选点和诊断。正式对照等候三基线、DAPG、消融和十种子交付。</p></header>
<section><h2>行为克隆</h2>
<p>从随机初始化开始。训练 {config["train"]["decisions"]:,} 帧，独立验证 {config["validation"]["decisions"]:,} 帧。累计 {sum(row["updates"] for row in history):,} 次更新。{candidate}。</p>
<div class="charts">
{chart("加权训练损失", epochs, [row["loss"] for row in history], 3, "#19684d")}
{chart("全动作准确率", epochs, [row["val_acc"] for row in history], .9, "#28719b", True)}
{chart("稀有动作准确率", epochs, [row["val_rare_acc"] for row in history], .3, "#9a5628", True)}
</div><p>稀有类在训练集占比小于 2%，并且在训练中出现过。准确率来自按世界隔离的验证集。</p></section>
<section><h2>真实开发评测</h2><div class="scroll">{dev_table}</div>
{day_note}<p>评测冻结参数，动作重复为 8。全天任务以 ≥23800 刻为成功，其余任务沿用相应任务的里程碑。早于 10800 刻触发庇护是过早入坑的诊断信号。</p></section>
<section><h2>有界 DAgger</h2>
<p>{budget_line} Mock 冒烟另计 {smoke["decisions"]} 次决策、{smoke["episodes"]} 局。窗口截断按保守规则计入局数。</p>
<div class="scroll">{round_table}</div><div class="scroll">{cases}</div></section>
<section><h2>原始记录</h2><p>
<a href="../runs/bc/route3_fresh/bc_history.json">BC 逐轮日志</a> ·
<a href="../runs/dagger/route3_fresh/budget.json">DAgger 预算流水</a> ·
<a href="../runs/demo/route3_fresh/samples.jsonl">示范索引</a> ·
<a href="../handoff/agent3.md">复现与交接</a></p></section>
</main></body></html>
"""
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(html, encoding="utf-8")
    print(OUT)


if __name__ == "__main__":
    main()
