"""Audit the pinned BC manifests. Each event names its source rows; support requires decisive labels in the manifest."""

import json, math, re
from pathlib import Path
from collections import defaultdict, Counter
import numpy as np
from evidence.agent2.transfer.build import sha, read_rows, write_jsonl
from mc_rl.macros import MACROS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
DATA = ROOT / "runs/demo/route3_dagger01_lessons"
BASE = ROOT / "evidence/agent2"
STAGES = {
    "search": "搜索至树干入画",
    "approach": "可见远木到接近",
    "aim": "调整后瞄准可及原木",
    "chop": "瞄准后实际砍掉木格",
    "miss": "连续打偏后重新瞄准并拾木",
    "pickup": "已砍下未入包到拾取",
    "again_one": "首木为 1 后再次入包",
    "again_bulk": "首次批量后再次入包",
    "same": "同列继续砍并拾取",
    "next": "换列继续砍并拾取",
    "shore": "沿干岸绕行后拾木",
    "swim": "缺氧到干岸且空气回满",
    "swim_wood": "回岸后采到木",
    "materials": "8 板分界到实际落台",
    "retry": "首放失败后换位落台",
    "dusk": "黄昏后开始下挖",
    "depth2": "约两格继续挖到三格",
    "roof": "三格后用料封顶",
}
CUES = [
    "画面出现树干",
    "树干逐帧放大，前方可通行",
    "树干向画面中心移动",
    "树皮裂纹、原木格消失",
    "反复挥击没有木材进展，随后改变视角或站位",
    "树干消失后库存仍未增，随后靠近或拾取",
    "首次库存 0→1，随后再次增加",
    "首次库存一次增加多根，之后另有一次增加",
    "断口同列还有可采树干",
    "需走向另一列树干",
    "近岸水面和干地移动",
    "空气、脚部和脚下方块",
    "回岸后原木增加",
    "库存中木板、木棍和工作台的变化",
    "点击后工作台仍在背包",
    "游戏刻、光照、地面",
    "相对高度继续下降",
    "深度停止增加，材料扣减和头顶实堵",
]
CUES = dict(zip(STAGES, CUES))


def ray(r):
    s = r.get("sight") or {}
    if s.get("type"):
        return s["type"], s.get("distance", 99)
    m = re.match(r"block:(.+)@([\d.]+)", r.get("ray") or "")
    return (m[1], float(m[2])) if m else ("?", 99)


def wood(r):
    typ, d = ray(r)
    return typ in ("log", "log2") and d <= 4


def cuts(t, a, b, key):
    return [i for i in range(a, b) if key(i)]


def first(it):
    return next(iter(it), None)


def generate():
    index = read_rows(DATA / "samples.jsonl")
    new = read_rows(DATA / "added_samples.jsonl")
    group = defaultdict(list)
    for r in index:
        group[r["source"]].append(r)
    episodes = {r["source"]: r for r in read_rows(BASE / "dagger01/episodes.jsonl")}
    srcs = set(episodes) | {p for p, g in group.items() if g[0]["task"] in ("survive_day", "wood", "shelter")}
    cases = []
    scope = []
    for src in sorted(srcs):
        e = episodes.get(src, {})
        g = group[src]
        p = ROOT / src
        rp = p if not src.startswith("runs/demo/route3_fresh/") else BASE / "replays" / p.name
        with np.load(rp) as f:
            if "trace" in f:
                t = json.loads(str(f["trace"]))
                meta = json.loads(str(f["metadata"]))
            else:
                m = json.loads(str(f["meta"]))
                t = m["trace"]
                meta = {}
        sp = e.get("split") or g[0]["split"]
        seed = e.get("seed") or g[0]["seed"]
        name = p.stem
        task = g[0]["task"] if g else "survive_day"
        n = len(t) - 1
        setup = set(meta.get("setup", []))
        cor = set(e.get("corrective_actions", meta.get("correction", [])))
        gains = [i for i in range(1, n + 1) if t[i]["log"] > t[i - 1]["log"]]
        f0 = gains[0] if gains else None
        acts = [r["macro"] for r in t[1:]]
        hits = [i for i in range(n) if acts[i] == "chop" and wood(t[i])]
        breaks = [b["row"] for b in e.get("breaks", [])]
        scope.append(
            dict(
                episode=name,
                source=src,
                split=sp,
                seed=seed,
                task=task,
                rows=n,
                end_tick=int(t[-1]["ticks"]),
                first_stock=int(t[f0]["log"]) if f0 else 0,
            )
        )

        def add(skill, a, b, state, critical, detail, change=None):
            a = max(0, min(a, n - 1))
            b = max(a + 1, min(b, n))
            critical = sorted(set(i for i in critical if a <= i < b and i not in setup))
            intervals = [r for r in g if r["start"] < b and r["stop"] > a]
            labelrows = {i for r in intervals for i in range(max(a, r["start"]), min(b, r["stop"]))}
            covers = bool(critical) and all(i in labelrows for i in critical)
            cases.append(
                dict(
                    teacher_basis="采集时没有完整逐步分支日志；可核验观测与结果见 evidence，内部记忆不作事后断言",
                    case_id=f"{name}.{skill}.{a}",
                    seed=seed,
                    episode_id=name,
                    task=task,
                    source=src,
                    replay=rp.relative_to(ROOT).as_posix(),
                    split=sp,
                    skill=skill,
                    start=a,
                    stop=b,
                    tick=int(t[a]["ticks"]),
                    end_tick=int(t[b]["ticks"]),
                    outcome=state,
                    previous=acts[max(0, a - 8) : a],
                    actions=acts[a:b],
                    cue=CUES[skill],
                    evidence=detail,
                    first_change_row=change,
                    first_change_tick=int(t[change]["ticks"]) if change is not None else None,
                    final_wood=int(t[-1]["log"]),
                    first_wood_row=f0,
                    mode="定向采集修正" if any(i in cor for i in range(a, b)) else "历史老师（采集时版本）",
                    setup_rows=sorted(setup.intersection(range(a, b))),
                    critical=critical,
                    covered=covers,
                    covered_rows=len(labelrows),
                    files=[
                        r["path"] for r in intervals if any(r["start"] <= i < r["stop"] for i in critical)
                    ],
                )
            )

        # Hand-checked POV boundaries. A missing annotated event is unknown, not failure.
        if name == "survive_day_3955_offset":
            add(
                "search",
                19,
                26,
                "success",
                [21, 22, 23, 24, 25],
                "19 和 21 帧前方没有清晰树干，24 帧树干重新出现，26 帧可辨。",
                24,
            )
        if name == "survive_day_3950_offset":
            add(
                "search",
                9,
                18,
                "success",
                [11, 12, 13, 14, 15, 16, 17],
                "9–11 帧前方草地无明确树干，随后树回到视野。",
                14,
            )
        if task != "shelter":
            end = f0 or n
            # Conservative distance proof for approach: same raw ray-target block identity preferred, plus movement.
            a = first(i for i in range(end) if ray(t[i])[0] in ("log", "log2") and ray(t[i])[1] > 4)
            if a is not None:
                h = first(i for i in hits if a < i <= end)
                if h is not None:
                    mv = [i for i in range(a, h) if acts[i] in ("forward", "forward_jump", "sprint_jump")]
                    moved = math.hypot(t[h]["x"] - t[a]["x"], t[h]["z"] - t[a]["z"])
                    p0, p1 = t[a].get("sight", {}), t[h].get("sight", {})
                    same = (
                        all(k in p0 and k in p1 for k in "xyz")
                        and math.hypot(p0["x"] - p1["x"], p0["z"] - p1["z"]) < 1.5
                    )
                    add(
                        "approach",
                        a,
                        h + 1,
                        "success" if mv and moved > 0.5 and same else "insufficient",
                        mv + [h],
                        f"起点射线 {ray(t[a])}，终点 {ray(t[h])}，水平位移 {moved:.1f}，命中同列近似核验 {same}",
                        h,
                    )
                else:
                    add("approach", a, end, "insufficient", [], "看见远木，窗口内没有后续可核实的近木砍击")
            h = first(
                i
                for i in hits
                if i and not wood(t[i - 1]) and acts[i - 1].startswith(("turn", "look", "forward", "back"))
            )
            if h is not None:
                add(
                    "aim", h - 1, h + 1, "success", [h - 1, h], f"动作前后射线 {ray(t[h-1])} → {ray(t[h])}", h
                )
            if hits:
                h = hits[0]
                b = first(i for i in breaks if h < i <= h + 4)
                add(
                    "chop",
                    h,
                    b or min(n, h + 4),
                    "success" if b else "insufficient",
                    [b - 1 if b else h],
                    "命中原木世界格随后从局部网格消失" if b else "有近木射线和砍击，缺同格消失的独立证据",
                    b,
                )
            i = 0
            while i < end:

                def off(j):
                    v, d = ray(t[j])
                    return (
                        acts[j] in ("attack", "chop")
                        and (v not in ("?", "log", "log2") or v in ("log", "log2") and d > 4)
                        and t[j]["log"] == t[j + 1]["log"]
                        and j + 1 not in breaks
                    )

                if not off(i):
                    i += 1
                    continue
                a = i
                while i < end and off(i):
                    i += 1
                if i - a < 2:
                    continue
                lim = first(j for j in range(i, n + 1) if t[j]["ticks"] >= t[i]["ticks"] + 1600) or n
                h = first(
                    j
                    for j in hits
                    if i < j < lim
                    and any(
                        acts[l].startswith(("look", "turn", "forward", "back", "sprint")) for l in range(i, j)
                    )
                )
                gain = first(j for j in gains if h is not None and h < j <= lim)
                res = (
                    "success"
                    if gain
                    else (
                        "failure"
                        if t[lim]["life"] <= 0 or t[lim]["ticks"] - t[i]["ticks"] >= 1600
                        else "insufficient"
                    )
                )
                stop = gain or lim
                add(
                    "miss",
                    a,
                    stop,
                    res,
                    range(i, stop),
                    f"{i-a} 次连续偏击，纠正后可及木命中行 {h}，拾木观察行 {gain}",
                    h,
                )
            b = first(i for i in breaks if t[i]["log"] == t[i - 1]["log"])
            if b is not None and b < n:
                g1 = first(j for j in gains if j > b)
                add(
                    "pickup",
                    b,
                    g1 or n,
                    "success" if g1 else "insufficient",
                    range(b, g1 or b + 1),
                    "砍掉木格后库存未变，后续增加只证明拾到木，不追认具体 Item 身份",
                    g1,
                )
            if f0 is not None and f0 < n:
                g1 = first(j for j in gains if j > f0)
                add(
                    "again_one" if t[f0]["log"] == 1 else "again_bulk",
                    f0,
                    g1 or n,
                    "success" if g1 else "insufficient",
                    range(f0, g1 or f0 + 1),
                    f"第一次入包 {t[f0]['log']:.0f} 根，另一次增量行 {g1}",
                    g1,
                )
                for route, skill in (("same_column", "same"), ("different_column_4plus", "next")):
                    v = first(
                        r
                        for r in e.get("cases", {}).get("stockpile", {}).get("detail", {}).get("routes", [])
                        if r["route"] == route
                    )
                    if v:
                        j = v["row"]
                        stop = first(k for k in gains if k >= j)
                        if stop:
                            add(
                                skill,
                                j - 1,
                                stop,
                                "success",
                                range(j - 1, stop),
                                f"原木坐标 {v['origin']} → {v['target']}；再次入包行 {stop}",
                                j,
                            )
        for k, skill in (
            ("avoid_to_log", "shore"),
            ("swim_to_log", "swim"),
            ("materials", "materials"),
            ("table_retry", "retry"),
        ):
            d = e.get("cases", {}).get(k, {}).get("detail", {})
            if not d:
                continue
            if skill == "swim":
                if d["low"] is None:
                    continue
                a = d["low"]
                b = d["land"]
                add(skill, a, b or n, "success" if b else "insufficient", range(a, b or a + 1), str(d), b)
                if b is not None and b < n:
                    add(
                        "swim_wood",
                        b,
                        d["wood"] or n,
                        "success" if d["wood"] else "insufficient",
                        range(b, d["wood"] or b + 1),
                        str(d),
                        d["wood"],
                    )
            elif skill == "shore" and d.get("window"):
                a, mid, b = d["window"]
                add(skill, a, b, "success", range(a, b), str(d), mid)
            elif skill == "materials" and d["eight_rows"]:
                a = d["eight_rows"][0]
                b = d.get("placed")
                ok = e["cases"][k]["success"]
                add(
                    skill,
                    a,
                    b or n,
                    "success" if ok else "insufficient",
                    [j - 1 for j in d["craft_rows"]] + ([b - 1] if b else []),
                    str(d),
                    first(d["craft_rows"]),
                )
            elif skill == "retry" and d["first_try"] is not None and not d["first_ok"]:
                a = d["first_try"]
                b = first(v["row"] + 1 for v in e["attempts"] if v.get("new_table"))
                add(
                    skill,
                    a,
                    b or n,
                    "success" if b and d["changed"] else "insufficient",
                    [j for j in range(a + 1, b or a + 2) if j not in e.get("excluded", [])],
                    str(d),
                    b,
                )
        if task == "survive_day":
            a = first(i for i in range(n) if t[i]["ticks"] >= 10800)
            if a is not None:
                b = first(
                    i + 1 for i in range(a, n) if acts[i] == "dig_down" and (t[i + 1].get("shaft") or 0) > 0
                )
                add(
                    "dusk",
                    a,
                    b or n,
                    "success" if b else "insufficient",
                    [a, b - 1] if b else [a],
                    "跨阈值后首次实际下挖，安全站位还需结合局地证据",
                    b,
                )
        for level, skill in ((2, "depth2"), (3, "roof")):
            a = first(
                i for i in range(n) if t[i].get("shaft") == level and (t[i].get("overhead") or [0])[0] == 1
            )
            if a is None:
                continue
            b = first(
                j
                for j in range(a + 1, min(n, a + 32) + 1)
                if t[j].get("shaft") == 3
                and (
                    skill == "depth2"
                    or acts[j - 1] == "seal_above"
                    and (t[j].get("overhead") or [1])[0] not in (0, 1, 7, 8)
                    and any(t[j].get(k, 0) < t[j - 1].get(k, 0) for k in ("dirt", "cobblestone"))
                )
            )
            add(
                skill,
                a,
                b or min(n, a + 32),
                "success" if b else "insufficient",
                [b - 1 if b else a],
                "井口相对深度、头顶邻格、封顶材料变化",
                b,
            )
    write_jsonl(HERE / "cases.jsonl", cases)
    write_jsonl(HERE / "scope.jsonl", scope)
    lines = [
        "# 9a403d4 示范覆盖",
        "",
        "单元格为关键标签齐全的成功段／轨迹／世界。事件栏为原始记录中触发／成功／失败／证据不足。每个连续偏击段计一次，其他阶段每条轨迹取首个可核验例。旧库主查全天、采木及庇护，视野搜索为人工核验下界。未归类的状态不充作失败。",
        "",
        "| 阶段 | 训练 | 验证 | 训练事件 | 验证事件 | 原始成功但关键标签不全 | 2+2 | 成功 / 失败示例 ID |",
        "|---|---|---|---|---|---:|---|---|",
    ]
    for k, title in STAGES.items():
        rows = [r for r in cases if r["skill"] == k]
        cells = []
        events = []
        ws = []
        for split in ("train", "validation"):
            rr = [r for r in rows if r["split"] == split]
            s = [r for r in rr if r["outcome"] == "success" and r["covered"]]
            worlds = len({r["seed"] for r in s})
            ws.append(worlds)
            cells.append(f"{len(s)}/{len({r['episode_id'] for r in s})}/{worlds}")
            events.append(
                "/".join(
                    map(
                        str,
                        [len(rr)]
                        + [
                            sum(r["outcome"] == a for r in rr) for a in ("success", "failure", "insufficient")
                        ],
                    )
                )
            )
        ex = [
            next((r["case_id"] for r in rows if r["outcome"] == state), "无已核实例")
            for state in ("success", "failure")
        ]
        lines.append(
            "| "
            + " | ".join(
                [
                    title,
                    *cells,
                    *events,
                    str(sum(not r["covered"] and r["outcome"] == "success" for r in rows)),
                    "达到" if min(ws) >= 2 else "缺口",
                    " / ".join(ex),
                ]
            )
            + " |"
        )
    checks = []
    for ep in scope:
        for skill in STAGES:
            rr = [r for r in cases if r["episode_id"] == ep["episode"] and r["skill"] == skill]
            if rr:
                continue
            status = "insufficient"
            if skill == "dusk":
                # Raw end tick, not last selected label, defines whether the threshold was reached.
                if ep["end_tick"] < 10800:
                    status = "not_triggered"
            if skill in ("again_one", "again_bulk", "same", "next") and ep["first_stock"] == 0:
                status = "not_triggered"
            if (
                skill == "again_one"
                and ep["first_stock"] > 1
                or skill == "again_bulk"
                and ep["first_stock"] == 1
            ):
                status = "not_triggered"
            checks.append(dict(episode_id=ep["episode"], seed=ep["seed"], skill=skill, status=status))
    write_jsonl(HERE / "no_case.jsonl", checks)
    import os

    examples = [
        "# 分阶段示例",
        "",
        "行号均指动作之前的观察；区间结尾是结果观察。",
        "",
        "|阶段|成功例|已核实失败例|证据不足例|",
        "|---|---|---|---|",
    ]
    for skill, title in STAGES.items():
        cells = []
        for state in ("success", "failure", "insufficient"):
            r = next((r for r in cases if r["skill"] == skill and r["outcome"] == state), None)
            if not r:
                cells.append("本口径没有已核实案例")
                continue
            raw = ROOT / r["replay"]
            player = (
                BASE
                / "dagger01"
                / "replays"
                / ("episode_" + r["episode_id"].split("survive_day_")[-1] + ".html")
            )
            url = os.path.relpath(player if player.exists() else raw, HERE).replace(chr(92), "/")
            cells.append(
                f"[{r['seed']} · {r['tick']}–{r['end_tick']} 刻]({url})，行 {r['start']}–{r['stop']}"
            )
        examples.append("| " + " | ".join([title, *cells]) + " |")
    (HERE / "examples.md").write_text("\n".join(examples) + "\n", encoding="utf8")
    (HERE / "coverage.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    generate()
