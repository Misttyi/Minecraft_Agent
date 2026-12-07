"""Export selected unmodified POV frames and corresponding measured values."""

import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from evidence.agent2.collect import DATA, EVIDENCE


def sheet(name, panels):
    canvas = Image.new("RGB", (196 * len(panels), 203), "#ffffff")
    draw = ImageDraw.Draw(canvas)
    for j, (replay, index, title) in enumerate(panels):
        with np.load(replay) as f:
            meta = json.loads(str(f["meta"]))
            row = meta["trace"][index]
            frame = Image.fromarray(f["frames"][index]).resize((150, 150), Image.Resampling.NEAREST)
        x = 196 * j + 8
        canvas.paste(frame, (x, 4))
        draw.text((x, 157), title, fill="black")
        draw.text((x, 173), f'{meta["seed"]} | tick {int(row["ticks"])}', fill="black")
        draw.text((x, 187), f'food {row["food"]:g} | meat {row["meat"]:g}', fill="black")
    canvas.save(EVIDENCE / (name + ".png"))


def main():
    rows = [json.loads(s) for s in (DATA / "episodes.jsonl").read_text().splitlines()]
    good = next(
        r for r in rows if r["task"] == "survive_day" and {"meal", "roof_at_three"} <= r["events"].keys()
    )
    replay = Path(good["replay"])
    sheet(
        "teacher_day",
        [
            (replay, good["events"][k]["observation"], title)
            for k, title in [
                ("wooden_sword", "Wooden sword"),
                ("meat", "Meat acquired"),
                ("meal", "Ate meat"),
                ("start_shaft", "Begin shelter"),
                ("roof_at_three", "Roof at depth 3"),
            ]
        ],
    )
    stalled = next(r for r in rows if r["task"] == "survive_day" and r["success"] and r["max_depth"] == 0)
    with np.load(stalled["replay"]) as f:
        trace = json.loads(str(f["meta"]))["trace"]
    panels = [
        (stalled["replay"], next(i for i, x in enumerate(trace) if x["ticks"] >= tick), title)
        for tick, title in [
            (10880, "Digging started"),
            (12000, "Depth still zero"),
            (20000, "No sealed shelter"),
        ]
    ]
    sheet("teacher_stalled", panels)


if __name__ == "__main__":
    main()
