"""Render the continuous evidence windows and summarize outcomes from the saved episodes."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from evidence.agent2.dagger01.build import HERE, OUT, PRIOR, ROOT, read_rows
from evidence.agent2.table_lessons.build import frame

TITLES = {
    "first_log": "连续挥空后取得首木",
    "stockpile": "一根原木后继续攒木到合成",
    "avoid_to_log": "岸上绕行后采木",
    "swim_to_log": "落水后上岸并采到木",
    "materials": "缺料补木、料齐合成并放台",
    "table_retry": "首次放置失败后换位放台",
    "table_direct": "首次放置即成功",
}


def render(w, e, html):
    with np.load(ROOT / e["source"]) as f:
        t = json.loads(str(f["trace"]))
        images = np.concatenate([f["pov"], f["final_pov"][None]])
        mids = f["look_pov"]
    attempts = {a["row"] + 1: (idx, a) for idx, a in enumerate(e["attempts"])}
    breaks = {b["row"]: b["blocks"] for b in e["breaks"]}
    view = []
    for i in range(w["start"], w["stop"] + 1):
        r = t[i]
        pos = [r[k] for k in ("x", "y", "z")]
        extra = f"空气 {int(r['air'])}　脚部 / 脚下 {r['foot']} / {r['ground']}\n"
        extra += f"本帧普通掉落物 {len(r['items'])}　视野内原木格 {len(r['logs'])}"
        if r.get("items_during"):
            extra += f"\n动作期间出现的掉落物 {len(r['items_during'])}"
        if i in breaks:
            extra += f"\n本次砍后消失的原木格 {breaks[i]}"
        if i in attempts and i > w["start"]:
            idx, a = attempts[i]
            mid = a["phases"][1]
            hit = mid["sight"]
            view.append(
                frame(
                    mid["ticks"],
                    "已低头，即将点击",
                    mid["inventory"],
                    mid["xyz"],
                    json.dumps(hit, ensure_ascii=False),
                    mids[idx],
                    f"贴面候选格 {a.get('adjacent_candidate','未定位')}",
                )
            )
            extra += f"\n新增工作台格 {a['new_table']}"
        label = r["macro"]
        if i > 0 and i - 1 in e["setup"]:
            label += "（布置起点）"
        view.append(
            frame(r["ticks"], label, r, pos, json.dumps(r["sight"], ensure_ascii=False), images[i], extra)
        )
    name = f"{w['skill']}_{e['seed']}_{e['scenario']}.html"
    rec = dict(
        title=TITLES.get(w["skill"], "完整采集 · 含未达标过程"),
        note=f"survive_day · 种子 {e['seed']} · {e['split']} · 脚部编码 1 空气、2 原木、3 树叶、4 泥土类、5 石头、7 水、9 沙砾类。",
        frames=view,
    )
    if html:
        page = (HERE.parent / "table_lessons/player.html").read_text(encoding="utf8")
        (HERE / "replays" / name).write_bytes(
            page.replace("REPLAY_PAYLOAD", json.dumps(rec).replace("</", "<\\/")).encode()
        )
    ids = [int(j) for j in np.linspace(w["start"], w["stop"], 6)]
    return name, [(images[i], int(t[i]["ticks"])) for i in ids]


def review():
    windows = read_rows(HERE / "windows.jsonl")
    episodes = read_rows(HERE / "episodes.jsonl")
    by_source = {e["source"]: e for e in episodes}
    (HERE / "replays").mkdir(exist_ok=True)
    lines = [
        "| 场景 | 尝试 | 成功 | 失败 | 尝试训练 / 验证世界 | 成功训练 / 验证世界 | 连续回放 |",
        "|---|---:|---:|---:|---:|---:|---|",
    ]
    strips = []
    for skill, title in TITLES.items():
        cases = [e for e in episodes if skill in e["cases"]]
        good = [w for w in windows if w["skill"] == skill]
        links = []
        for split in ("train", "validation"):
            group = [w for w in good if w["split"] == split]
            if not group:
                continue
            w = min(
                group,
                key=lambda r: (
                    skill == "swim_to_log"
                    and by_source[r["source"]]["cases"][skill]["detail"].get("dry_bank_before_entry") is None,
                    r["stop"] - r["start"],
                ),
            )
            file, strip = render(w, by_source[w["source"]], True)
            links.append(f"[{w['seed']}](replays/{file})")
            if len(links) == 1:
                strips.append((skill, w["seed"], strip))
        counts = [len({w["seed"] for w in good if w["split"] == split}) for split in ("train", "validation")]
        attempted = [
            len({e["seed"] for e in cases if e["split"] == split}) for split in ("train", "validation")
        ]
        lines.append(
            f"| {title} | {len(cases)} | {len(good)} | {len(cases)-len(good)} | {attempted[0]} / {attempted[1]} | {counts[0]} / {counts[1]} | {' · '.join(links) or '无'} |"
        )
    (HERE / "coverage.md").write_bytes(
        (
            "# 本轮真实采集统计\n\n"
            + "\n".join(lines)
            + "\n\n每次进入一类场景按一局计数；成功训练和验证世界数按种子去重。计数条件见[交接说明](README.md)。下载 HTML 后可离线逐帧查看。\n"
        ).encode()
    )
    log = [
        "# 逐局回放",
        "",
        "每行从自然出生开始，同一世界的不同录制分行列出。下载 HTML 后可离线拖动逐步核对。空气一栏给出全局最低值，库存里的 0 表示没有拾到原木。",
        "",
        "| 世界 / 集合 | 录制目的 | 首次原木库存 | 最低空气 | 在 8 板、0 棍、0 台时持有的原木数 | 实际放台 | 完整回放 |",
        "|---|---|---:|---:|---|---|---|",
    ]
    for e in episodes:
        with np.load(ROOT / e["source"]) as f:
            trace = json.loads(str(f["trace"]))
            air = int(min(r["air"] for r in trace))
        a = e["attempts"]
        placed = next(
            (
                i + 1
                for i, v in enumerate(a)
                if v.get("new_table")
                and v["phases"][0]["inventory"]["crafting_table"]
                > v["phases"][-1]["inventory"]["crafting_table"]
            ),
            None,
        )
        wood = int(e["gains"][0]["after"]) if e["gains"] else 0
        stocks = sorted(
            {int(r["log"]) for r in trace if r["planks"] == 8 and r["stick"] == r["crafting_table"] == 0}
        )
        w = dict(skill="episode", start=0, stop=e["decisions"])
        page, _ = render(w, e, True)
        placement = f"第 {placed} 次落台" if placed else (f"尝试 {len(a)} 次未落台" if a else "未尝试")
        log.append(
            f"| {e['seed']} / {e['split']} | {e['scenario']} | {wood} | {air} | {', '.join(map(str,stocks)) or '未到该状态'} | {placement} | [0–{e['end_tick']} 刻](replays/{page}) |"
        )
    (HERE / "logs.md").write_bytes(("\n".join(log) + "\n").encode())
    if strips:
        out = Image.new("RGB", (660, len(strips) * 138), "white")
        d = ImageDraw.Draw(out)
        for j, (name, seed, images) in enumerate(strips):
            y = j * 138
            d.text((6, y + 2), f"{name} / {seed}", fill="black")
            for k, (img, tick) in enumerate(images):
                out.paste(
                    Image.fromarray(img).resize((96, 96), Image.Resampling.NEAREST), (k * 110 + 6, y + 18)
                )
                d.text((k * 110 + 6, y + 116), f"tick {tick}", fill="black")
        out.save(HERE / "keyframes.png")
    for split in ("train", "validation"):
        rows = [r for r in read_rows(OUT / "added_samples.jsonl") if r["split"] == split]
        print(split, len(rows), sum(r["decisions"] for r in rows))


if __name__ == "__main__":
    review()
