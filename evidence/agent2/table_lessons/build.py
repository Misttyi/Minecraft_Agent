"""Export continuous review players and add only selected, previously unused BC rows."""
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

from evidence.agent2.transfer.build import ROOT, rel, runs, sha, write_jsonl, read_rows
from mc_rl.macros import MACROS
from mc_rl.render import encode_frame

HERE = Path(__file__).resolve().parent
PRIOR = ROOT / "runs/demo/route3_agent2_supplement"
OUT = ROOT / "runs/demo/route3_tables"
FIELDS = ("log", "planks", "stick", "crafting_table", "dirt", "cobblestone", "wooden_sword", "wooden_pickaxe")
ZH = ("原木", "木板", "木棍", "工作台", "泥土", "圆石", "木剑", "木镐")


def frame(tick, action, st, pos, sight, picture, extra=""):
    position = " / ".join(f"{v:.2f}" for v in pos)
    inv = "  ".join(f"{name} {int(st[key]) if key in st else chr(8212)}" for key, name in zip(FIELDS, ZH))
    return dict(tick=int(tick), action=action, image=encode_frame(picture),
                details=f"位置  {position}\n准星  {sight or '无记录或未命中'}\n背包  {inv}\n{extra}".rstrip())


def face_cells(phase):
    """Cells astride an observed full-block face. Omit partial blocks and ambiguous edges."""
    hit = phase["sight"]
    if hit.get("hitType") != "block" or hit.get("type") not in ("grass","dirt","log","log2","leaves","leaves2","stone","sand","gravel"):
        return {}
    yaw, pitch = map(math.radians, (phase["yaw"], phase["pitch"]))
    direction = (-math.sin(yaw)*math.cos(pitch), -math.sin(pitch), math.cos(yaw)*math.cos(pitch))
    point = [hit[k] for k in ("x","y","z")]
    inside = [math.floor(v + .0001*d) for v,d in zip(point,direction)]
    outside = [math.floor(v - .0001*d) for v,d in zip(point,direction)]
    if sum(abs(a-b) for a,b in zip(inside,outside)) == 1:
        return dict(hit_block=inside, adjacent_candidate=outside)
    return {}


def verify_lesson(kind, trace, start, stop, attempts):
    end = trace[stop]
    assert end["macro"] == "place_table" and end["crafting_table"] < trace[stop-1]["crafting_table"]
    if kind == "materials":
        eight = next(i for i in range(start, stop) if trace[i]["planks"] == 8
                     and not trace[i]["stick"] and not trace[i]["crafting_table"])
        craft = next(i for i in range(eight+1, stop) if trace[i]["macro"] == "craft_stick"
                     and trace[i]["stick"] > trace[i-1]["stick"])
        assert any(r["macro"] == "chop" for r in trace[start+1:craft])
        assert any(trace[i]["macro"] == "craft_table" and trace[i]["crafting_table"] > trace[i-1]["crafting_table"]
                   for i in range(craft+1, stop))
    elif kind == "recovery":
        assert len(attempts) >= 2 and attempts[0]["index"] == 0
        first, last = attempts[0], attempts[-1]
        assert not first["new_table"] and len(last["new_table"]) == 1
        assert any(r["macro"] == "back" or r["macro"].startswith("turn_")
                   for r in trace[first["row"]+2:last["row"]+1])
        for at in attempts:
            before, aimed, after = at["phases"]
            assert before["ticks"] < aimed["ticks"] < after["ticks"]
            assert abs(aimed["pitch"]-50) <= 1 and "x" in aimed["sight"]
            spent = before["inventory"]["crafting_table"] - after["inventory"]["crafting_table"]
            assert spent == len(at["new_table"]) and trace[at["row"]+1]["ticks"] == after["ticks"]


def render(name, title, t, pictures, start, stop, attempts, look):
    by_tick = {s["phases"][-1]["ticks"]: s for s in attempts}
    view = []
    for i in range(start, stop + 1):
        r = t[i]
        attempt = by_tick.get(int(r["ticks"]))
        note = ""
        if attempt and i > start:
            mid = attempt["phases"][1]
            hit = mid["sight"]
            view.append(frame(mid["ticks"], "已低头，即将放置", mid["inventory"], mid["xyz"],
                              json.dumps(hit, ensure_ascii=False), look[attempt["index"]], f"俯仰 {mid['pitch']:.1f}°\n命中方块 {attempt.get('hit_block', '未定位')}\n贴面候选格 {attempt.get('adjacent_candidate', '未定位')}"))
            note = f"新增工作台方块  {attempt['new_table']}"
        view.append(frame(r["ticks"], r["macro"], r, (r["x"], r["y"], r["z"]), r["ray"], pictures[i], note))
    data = dict(title=title, note=f"survive_day · 种子 {name.split('_')[2]} · 库存与坐标为当前帧的观测。", frames=view)
    page = (HERE / "player.html").read_text(encoding="utf-8-sig")
    (HERE / (name + ".html")).write_bytes(page.replace("REPLAY_PAYLOAD", json.dumps(data).replace("</", "<\\/")).encode())


def build():
    OUT.mkdir(parents=True, exist_ok=True)
    old = read_rows(PRIOR / "samples.jsonl")
    added, windows = [], []
    covered = {}
    for sample in old:
        covered.setdefault(sample["source"], set()).update(range(sample["start"], sample["stop"]))
    partitions = {s["seed"]:s["split"] for s in old}
    for j in json.loads((HERE / "selection.json").read_text(encoding="utf-8-sig")):
        src = ROOT / j["source"]
        with np.load(src) as f:
            t = json.loads(str(f["trace"]))
            m = json.loads(str(f["metadata"]))
            pictures = np.concatenate([f["pov"], f["final_pov"][None]])
            labels = f["labels"]
            assert len(t) == len(pictures) == len(labels)+1
            assert all(t[i+1]["macro"] == MACROS[a] for i,a in enumerate(labels))
            assert f["mask"][np.arange(len(labels)), labels].all()
            seed, split = m["seed"], j["split"]
            assert partitions.setdefault(seed,split) == split
            start, stop = j["range"]
            assert 0 <= start < stop <= len(labels)
            attempts = []
            for k, att in enumerate(m.get("attempts", [])):
                if start <= att["row"] < stop:
                    attempts.append(dict(index=k, **att, **face_cells(att["phases"][1])))
            verify_lesson(j["lesson"], t, start, stop, attempts)
            look = f["look_pov"] if attempts else []
            name = f"survive_day_{seed}_{j['lesson']}"
            render(name, j["title"], t, pictures, start, stop, attempts, look)
            positives = set(range(start, stop)) - set(m["setup"])
            positives -= {att["row"] for att in attempts if not att.get("new_table")}
            # Archive clips already in the previous training/validation lists are view-only.
            new = positives - covered.setdefault(rel(src), set())
            for a,b in runs(new):
                out = OUT / f"{name}_{a}_{b}.npz"
                arr = {key:f[key][a:b] for key in ("vec","pov","mask","labels")}
                np.savez_compressed(out, **arr)
                with np.load(out) as check:
                    assert set(check.files) == set(arr) and all(np.array_equal(arr[k],check[k]) for k in arr)
                added.append(dict(path=rel(out), source=rel(src), source_sha256=sha(src), sha256=sha(out),
                                  task="survive_day", seed=seed, split=split, selection=j["lesson"],
                                  start=a, stop=b, decisions=b-a, actions=dict(Counter(MACROS[i] for i in labels[a:b]))))
            covered[rel(src)].update(new)
            windows.append(dict(**j, seed=seed, from_tick=int(t[start]["ticks"]), to_tick=int(t[stop]["ticks"]),
                                replay=rel(HERE/(name+".html")), attempts=attempts, added_rows=len(new)))
    write_jsonl(HERE/"windows.jsonl", windows)
    write_jsonl(OUT/"added_samples.jsonl", added)
    write_jsonl(OUT/"samples.jsonl", old+added)
    for split in ("train", "validation"):
        paths = (PRIOR / (split+".txt")).read_text().splitlines() + [r["path"] for r in added if r["split"]==split]
        assert len(set(paths)) == len(paths)
        (OUT/(split+".txt")).write_bytes(("\n".join(paths)+"\n").encode())
    print([(r["seed"], r["selection"], r["decisions"]) for r in added])


if __name__ == "__main__":
    build()
