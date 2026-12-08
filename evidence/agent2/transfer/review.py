"""Summarize every fresh capture, including diagnostic attempts, and draw decision-aligned frames."""
import json

import numpy as np
from PIL import Image, ImageDraw

from .build import HERE, ROOT, rel, sha, write_jsonl


def summarize():
    cases = []
    for p in sorted((HERE / "raw").glob("*.npz")):
        with np.load(p) as f:
            t = json.loads(str(f["trace"]))
            m = json.loads(str(f["metadata"]))
        def first(predicate):
            return next((int(r["ticks"]) for i, r in enumerate(t) if i and predicate(t[i-1], r)), None)
        cases.append(dict(**m, path=rel(p), sha256=sha(p), decisions=len(t)-1,
                          first_pickaxe=first(lambda a, b: b["wooden_pickaxe"] > a["wooden_pickaxe"]),
                          min_air=min(r["air"] for r in t),
                          max_shaft=max((r.get("shaft") or 0) for r in t),
                          exact_three=first(lambda a, b: b.get("shaft") == 3),
                          cap_inventory=first(lambda a, b: b["macro"] == "seal_above" and
                                              (b["dirt"] < a["dirt"] or b["cobblestone"] < a["cobblestone"])),
                          physical_cap=first(lambda a, b: b["macro"] == "seal_above" and
                                             a["overhead"][0] == 1 and b["overhead"][0] in (4, 5, 0))))
    write_jsonl(HERE / "captures.jsonl", cases)


def gallery():
    scenes = [
        ("3131 shallow bank > tree", "survive_day_3131_water", [90, 96, 114, 116, 130]),
        ("3921 soil > log", "survive_day_3921_slope", [85, 88, 90, 97, 107]),
        ("3922 dawn birch", "survive_day_3922_down", [0, 4, 8, 15, 16]),
        ("3920 materials > tools", "survive_day_3920_natural", [59, 61, 63, 65, 66]),
        ("3924 keep to dry shore", "survive_day_3924_dusk", [396, 398, 401, 404, 408]),
        ("3142 dusk > capped shaft", "survive_day_3142", [930, 942, 943, 944, 945]),
        ("3122 water > dry shore", "survive_day_3122_water", [7, 11, 15, 19, 20]),
    ]
    sheet = Image.new("RGB", (680, 151 * len(scenes)), "white")
    d = ImageDraw.Draw(sheet)
    for j, (label, name, ids) in enumerate(scenes):
        p = HERE / "raw" / (name + ".npz")
        if not p.exists():
            p = ROOT / "evidence/agent2/replays" / (name + ".npz")
        with np.load(p) as f:
            if "metadata" in f:
                t = json.loads(str(f["trace"]))
                imgs = np.concatenate([f["pov"], f["final_pov"][None]])
            else:
                t = json.loads(str(f["meta"]))["trace"]
                imgs = f["frames"]
            y = 151 * j
            d.text((7, y+2), label, fill="black")
            for col, i in enumerate(ids):
                r = t[i]
                x = col*136+7
                sheet.paste(Image.fromarray(imgs[i]).resize((106, 106), Image.Resampling.NEAREST), (x, y+19))
                d.text((x, y+126), f"t{int(r['ticks'])} {r['macro']}", fill="black")
    sheet.save(HERE / "keyframes.png")


if __name__ == "__main__":
    summarize()
    gallery()
