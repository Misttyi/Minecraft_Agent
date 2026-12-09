"""Classify paired development trials without turning unequal resets into matched pairs."""

import json, hashlib, math
from collections import Counter
from pathlib import Path
import numpy as np
from .coverage import HERE, DATA, ROOT, read_rows, write_jsonl
from mc_rl.macros import MACROS


def result():
    trials = {}
    notes = []
    for p in sorted((HERE / "trials").glob("*.npz")):
        if p.name.startswith("altitude_"):
            continue  # Separate locked protocol and report: altitude_results.py.
        with np.load(p) as f:
            r = json.loads(str(f["record"]))
            labels = f["labels"]
            n = len(labels)
            assert len(r["states"]) == n + 1 and len(r["actions"]) == n
            assert (
                np.array_equal(labels, [a["actual"] for a in r["actions"]])
                and f["mask"][np.arange(n), labels].all()
            )
            assert f["pov"].shape == (n + 1, 64, 64, 3)
            tr = r["trigger"]
            s = r["states"]
            acts = r["actions"]
            isbc = p.name.startswith("bc")
            mode = p.stem.rsplit("_", 3)[0]
            signature = None
            ok = False
            status = "未匹配" if r["end"] == "unmatched_reference" else "未触发"
            transition = None
            valid = None
            if tr is not None:
                last = s[tr]

                def missed(i):
                    rr = s[i]["ray"] or {}
                    return (
                        MACROS[labels[i]] in ("attack", "chop")
                        and (rr.get("type") != "log" or rr.get("distance", 99) > 4)
                        and s[i]["grid"] == s[i + 1]["grid"]
                        and s[i]["inv"]["log"] == s[i + 1]["inv"]["log"]
                    )

                valid = (
                    all(missed(i) for i in (tr - 2, tr - 1))
                    if r["kind"] == "miss" and tr >= 2
                    else (
                        s[tr]["inv"]["log"] > s[tr - 1]["inv"]["log"]
                        if r["kind"] == "first_log"
                        else (last["ray"] or {}).get("type") == "log"
                        and (last["ray"] or {}).get("distance", 99) <= 4
                    )
                )
                aim = next(
                    (
                        i
                        for i in range(tr, n)
                        if MACROS[labels[i]] == "chop"
                        and (s[i]["ray"] or {}).get("type") == "log"
                        and (s[i]["ray"] or {}).get("distance", 99) <= 4
                    ),
                    None,
                )
                move = next(
                    (
                        i
                        for i in range(tr, aim or tr)
                        if MACROS[labels[i]].startswith(("turn", "look", "back", "forward", "sprint"))
                    ),
                    None,
                )
                gain = next(
                    (i for i in range(tr + 1, n + 1) if s[i]["inv"]["log"] > last["inv"]["log"]), None
                )
                ok = bool(
                    valid
                    and gain is not None
                    and (r["kind"] != "miss" or move is not None and aim is not None and aim < gain)
                )
                status = (
                    "达标"
                    if ok
                    else (
                        "未触发"
                        if not valid
                        else "失败" if r["end"] in ("window_end", "death", "pickup") else "证据不足"
                    )
                )
                transition = dict(move=move, aim=aim, gain=gain)
                signature = dict(
                    pose=last["pose"],
                    inv=last["inv"],
                    t=last["t"],
                    grid=last["grid"],
                    air=last["air"],
                    life=last["life"],
                    ray=last["ray"],
                )
            key = (mode, r["seed"], r["condition"])
            trial = dict(
                case_id=p.stem,
                seed=r["seed"],
                task="survive_day",
                mode=mode,
                arm=r["arm"],
                kind=r["kind"],
                condition=r["condition"],
                trigger=tr,
                status=status,
                transition=transition,
                end=r["end"],
                decisions=n,
                post_ticks=s[-1]["t"] - s[tr]["t"] if tr is not None else None,
                trigger_state=signature,
                successful=ok,
                source=p.relative_to(ROOT).as_posix(),
                file_sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                pre_rows=list(range(max(0, (tr or 0) - 8), tr or 0)),
                setup=[i for i, a in enumerate(acts) if a["source"] == "setup"],
                water_rows=[i for i, v in enumerate(s) if v["foot"] == 7 and v["air"] < 295],
                table_clicks=[i for i, v in enumerate(labels) if MACROS[v] == "place_table"],
            )
            trials.setdefault(key, []).append(
                (
                    trial,
                    labels[:tr].tolist() if tr else [],
                    f["pov"][tr or 0].copy(),
                    f["vec"][tr or 0].copy(),
                )
            )
            notes.append(trial)
    write_jsonl(HERE / "trial_cases.jsonl", notes)
    for (mode, seed, cond), values in list(trials.items()):
        if mode == "bc_live":
            values.extend(x for x in trials.get(("bc_near", seed, cond), []) if x[0]["arm"] == "student")
        if mode == "gated":
            values.extend(x for x in trials.get(("ab", seed, cond), []) if x[0]["arm"] == "old")
    pairs = []
    for (mode, seed, cond), values in sorted(trials.items()):
        values.sort(key=lambda v: v[0]["arm"] not in ("student", "old"))
        a, p, im, vec = values[0]
        b = values[1][0] if len(values) > 1 else None
        matched = False
        rgb = None
        vd = None
        if b and a["trigger_state"] and b["trigger_state"]:
            x, y = a["trigger_state"], b["trigger_state"]
            # Different nearby entities and pixels can diverge across independently reset worlds.
            matched = p == values[1][1] and x == y and a["kind"] == b["kind"]
            rgb = round(float(np.abs(im.astype(float) - values[1][2]).mean()), 2)
            vd = round(float(np.max(np.abs(vec - values[1][3]))), 5)
        group = (
            "未匹配"
            if a["end"] == "unmatched_reference" or (b and b["end"] == "unmatched_reference")
            else (
                "未触发"
                if a["status"] == "未触发"
                else (
                    "未匹配"
                    if not matched
                    else (
                        "证据不足"
                        if "证据不足" in (a["status"], b["status"])
                        else (
                            ("仅干预达标" if b["successful"] else "双方均失败")
                            if not a["successful"]
                            else ("双方达标" if b["successful"] else "仅对照达标")
                        )
                    )
                )
            )
        )
        pairs.append(
            dict(
                mode=mode,
                seed=seed,
                condition=cond,
                kind=a["kind"],
                comparison=group,
                matched_trigger=matched,
                rgb_mean_abs_difference=rgb,
                vec_max_abs_difference=vd,
                control=a["case_id"],
                intervention=b["case_id"] if b else None,
            )
        )
    write_jsonl(HERE / "pairs.jsonl", pairs)
    lines = [
        "# 配对实测",
        "",
        "两个比较分别检验候选老师和正式在线接管。每个数字是接手至最后观察的游戏刻。匹配指前缀、接手刻、姿态、五项库存、空气、生命、准星和局部网格相同。独立重置仍可能有实体和画面差异，像素差记在 pairs.jsonl。",
        "",
        "| 世界 | 比较 / 触发 | 对照 | 干预 | 配对结果 |",
        "|---|---|---|---|---|",
    ]
    for r in pairs:

        def fmt(k):
            v = next((v for v in notes if v["case_id"] == r[k]), None)
            return (
                f"[{v['status']} · {v['post_ticks'] if v['post_ticks'] is not None else '—'}](trials/{v['case_id']}.npz)"
                if v
                else "无接管"
            )

        lines.append(
            f"| {r['seed']} | {r['mode']} / {r['kind'] or '未触发'} | {fmt('control')} | {fmt('intervention')} | {r['comparison']} |"
        )
    lines += [
        "",
        "### 自然出生的 BC 接管",
        "",
        "| 触发类别 | 完整配对 | BC 自行恢复 | 在线老师恢复 | 双方均失败 | 仅老师恢复世界 | 未匹配 | 证据不足 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for kind in ("miss", "first_log"):
        xs = [x for x in pairs if x["mode"] == "bc" and x["kind"] == kind]
        paired = [x for x in xs if x["matched_trigger"]]
        c = Counter(x["comparison"] for x in paired)
        lines.append(
            "| "
            + " | ".join(
                map(
                    str,
                    [
                        kind,
                        len(paired),
                        c["双方达标"] + c["仅对照达标"],
                        c["双方达标"] + c["仅干预达标"],
                        c["双方均失败"],
                        len({x["seed"] for x in paired if x["comparison"] == "仅干预达标"}),
                        sum(x["comparison"] == "未匹配" for x in xs),
                        c["证据不足"],
                    ],
                )
            )
            + " |"
        )
    lines += [
        "",
        "首次拾木专项的重复自然开局、历史前缀重放及近树诊断起点均在上表逐行列出，单独解释。开放窗口到时记失败，未触发不入恢复率分母。",
        "",
        f"共保留 {len(notes)} 条实际动作轨迹、{sum(v['decisions'] for v in notes)} 次决策。为定位出生姿态而额外执行的重置不算动作轨迹。训练更新 0。触发水下空气下降的轨迹 {sum(bool(v['water_rows']) for v in notes)} 条，有工作台点击的轨迹 {sum(bool(v['table_clicks']) for v in notes)} 条。",
    ]
    (HERE / "paired.md").write_text("\n".join(lines) + "\n", encoding="utf8")


if __name__ == "__main__":
    result()
