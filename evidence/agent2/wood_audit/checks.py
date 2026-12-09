"""Validate each merged BC slice and report historical dusk outcomes with their exact denominators."""

import json, hashlib
from collections import Counter
from pathlib import Path
import numpy as np
from mc_rl.imitation import load_demos
from .coverage import HERE, ROOT, BASE, DATA, read_rows, sha, write_jsonl


def check():
    index = read_rows(DATA / "samples.jsonl")
    added = read_rows(DATA / "added_samples.jsonl")
    parts = {}
    result = {}
    for split in ("train", "validation"):
        paths = (DATA / (split + ".txt")).read_text().splitlines()
        selected = [r for r in index if r["split"] == split]
        a = [r for r in added if r["split"] == split]
        assert len(paths) == len(set(paths)) and set(paths) == {r["path"] for r in selected}
        dat = load_demos([ROOT / p for p in paths])
        n = len(dat["labels"])
        assert dat["mask"][np.arange(n), dat["labels"]].all()
        del dat
        for r in selected:
            assert parts.setdefault(r["seed"], split) == split
            p = ROOT / r["path"]
            assert sha(p) == r["sha256"]
            with np.load(ROOT / r["source"]) as raw, np.load(p) as f:
                assert set(f.files) == {"vec", "pov", "labels", "mask"}
                assert all(np.array_equal(f[k], raw[k][r["start"] : r["stop"]]) for k in f.files)
        count = Counter()
        for r in a:
            count.update(r["actions"])
        result[split] = dict(
            files=len(paths),
            actions=n,
            added_files=len(a),
            added_actions=sum(r["decisions"] for r in a),
            added_episodes=len({r["source"] for r in a}),
            added_worlds=len({r["seed"] for r in a}),
            action_counts=count,
        )
    dusk = []
    for e in read_rows(HERE / "scope.jsonl"):
        if e["task"] != "survive_day" or e["end_tick"] < 10800:
            continue
        fpath = ROOT / e["source"]
        if not str(e["source"]).startswith("evidence/"):
            fpath = BASE / "replays" / fpath.name
        with np.load(fpath) as f:
            t = json.loads(str(f["trace"])) if "trace" in f else json.loads(str(f["meta"]))["trace"]
        cross = next(i for i, r in enumerate(t) if r["ticks"] >= 10800)
        digs = [i for i, r in enumerate(t) if r["macro"] == "dig_down"]
        start = next((i for i in digs if i > cross), None)
        depth = next((i for i in range(cross, len(t)) if t[i].get("shaft") == 3), None)
        caps = [
            i
            for i in range(cross + 1, len(t))
            if t[i]["macro"] == "seal_above"
            and (t[i].get("overhead") or [1])[0] not in (0, 1, 7, 8)
            and (t[i - 1].get("overhead") or [0])[0] == 1
            and any(t[i].get(k, 0) < t[i - 1].get(k, 0) for k in ("dirt", "cobblestone"))
        ]

        def when(i):
            return int(t[i]["ticks"]) if i is not None else None

        dusk.append(
            dict(
                episode=e["episode"],
                seed=e["seed"],
                split=e["split"],
                cross=when(cross),
                before_action=t[cross]["macro"],
                next_action=t[cross + 1]["macro"] if cross + 1 < len(t) else None,
                early_dig_ticks=[when(i) for i in digs if t[i - 1]["ticks"] < 10800 and i > 0][:5],
                first_dig=when(start),
                depth_three=when(depth),
                first_verified_roof=when(caps[0]) if caps else None,
                roof_depth=t[caps[0]].get("shaft") if caps else None,
                ground_at_cross=t[cross].get("ground"),
                first_station_after_cross=next(
                    (when(i) for i in range(cross, len(t)) if t[i].get("shaft") is not None), None
                ),
                source=fpath.relative_to(ROOT).as_posix(),
            )
        )
    write_jsonl(HERE / "dusk.jsonl", dusk)
    (HERE / "accounting.md").write_text(
        "# 合并训练清单核对\n\n|集合|合并文件 / 动作|净增动作 / 段 / 轨迹 / 世界|做棍 / 做台 / 放台 / 下挖 / 封顶标签|\n|---|---|---|---|\n"
        + "".join(
            f"|{s}|{v['files']} / {v['actions']}|{v['added_actions']} / {v['added_files']} / {v['added_episodes']} / {v['added_worlds']}|"
            + " / ".join(
                str(v["action_counts"][k])
                for k in ("craft_stick", "craft_table", "place_table", "dig_down", "seal_above")
            )
            + "|\n"
            for s, v in result.items()
        )
        + "\n两个集合分别由正式加载器读取。每个文件逐字段比对源切片并校验哈希、合法掩码、世界隔离。\n",
        encoding="utf8",
    )
    print(result)


if __name__ == "__main__":
    check()
