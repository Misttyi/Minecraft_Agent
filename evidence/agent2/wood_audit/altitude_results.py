"""Rebuild the bounded altitude-trigger experiment, keeping gate decisions explicit."""
import hashlib
import json
from collections import Counter
import numpy as np
from mc_rl.macros import MACROS
from mc_rl.expert import aimed_block, block_at
from .coverage import HERE


def read(path):
    with np.load(path) as f:
        r = json.loads(str(f["record"]))
        n = len(f["labels"])
        assert len(r["states"]) == n + 1 == len(f["pov"])
        assert len(r["actions"]) == n
        assert np.array_equal(f["labels"], [a["actual"] for a in r["actions"]])
        assert f["mask"][np.arange(n), f["labels"]].all()
        tr = r["trigger"]
        r["trigger_pov"], r["trigger_vec"] = f["pov"][tr].copy(), f["vec"][tr].copy()
        r["pretrigger_breaks"] = []
        if "grids" in f:
            grids = f["grids"].reshape(-1,9,21,21)
            for i in range(tr):
                if MACROS[r["actions"][i]["actual"]] != "chop":
                    continue
                before = dict(zip(("x","y","z","yaw","pitch"), r["states"][i]["pose"]))
                after = dict(zip(("x","y","z","yaw","pitch"), r["states"][i+1]["pose"]))
                ray = r["states"][i]["ray"] or {}
                if ray.get("type") != "log":
                    continue
                cell = aimed_block(before, dict(grid=grids[i],ray=ray))
                if cell and block_at(grids[i+1],after,cell) == 1:
                    r["pretrigger_breaks"].append(dict(row=i,cell=cell))
    return r


def match(a, b):
    ta, tb = a["trigger"], b["trigger"]
    sa, sb = a["states"][ta], b["states"][tb]
    fields = ["t", "inv", "air", "life", "foot", "ground", "ray", "grid"]
    mismatches = [k for k in fields if sa[k] != sb[k]]
    error = max(abs(x-y) for x, y in zip(sa["pose"], sb["pose"]))
    prefix_equal = [x["actual"] for x in a["actions"][:ta]] == [x["actual"] for x in b["actions"][:tb]]
    return dict(matched=not mismatches and error < 1e-6 and prefix_equal,
                mismatches=mismatches, pose_max_error=error, prefix_equal=prefix_equal,
                rgb_mae=float(np.abs(a["trigger_pov"].astype(float)-b["trigger_pov"]).mean()),
                vec_max_error=float(np.abs(a["trigger_vec"]-b["trigger_vec"]).max()))


def summarize(r):
    t = r["trigger"]
    s = r["states"]
    a = r["actions"]
    gain = next((i for i in range(t+1,len(s)) if s[i]["inv"]["log"] > s[t]["inv"]["log"]), None)
    aimed = next((i for i in range(t,len(a)) if MACROS[a[i]["actual"]] == "chop"
                  and (s[i]["ray"] or {}).get("type") == "log"
                  and (s[i]["ray"] or {}).get("distance",99) <= 4), None)
    valid = True
    if r["kind"] == "miss":
        valid = all(MACROS[a[i]["actual"]] in ("attack", "chop")
                    and ((s[i]["ray"] or {}).get("type") != "log"
                         or (s[i]["ray"] or {}).get("distance", 99) > 4)
                    and s[i]["grid"] == s[i+1]["grid"]
                    and s[i]["inv"]["log"] == s[i+1]["inv"]["log"]
                    for i in (t-2,t-1))
    else:
        valid = (s[t]["ray"] or {}).get("type") == "log" and (s[t]["ray"] or {}).get("distance",99) <= 4
    return dict(trigger_valid=valid, end=r["end"], success=bool(valid and gain is not None),
                reaim_and_chop_after_trigger=bool(aimed is not None and gain is not None),
                pretrigger_breaks=r["pretrigger_breaks"],
                ticks=(s[gain]["t"] if gain is not None else s[-1]["t"]) - s[t]["t"],
                aimed_row=aimed, gain_row=gain, inventory_before=s[t]["inv"], inventory_after=s[-1]["inv"],
                actions=dict(Counter(MACROS[x["actual"]] for x in a[t:])),
                lower_ground_decisions=sum(bool(x.get("reason",{}).get("lower_ground")) for x in a[t:]),
                life_before=s[t]["life"], life_after=s[-1]["life"])


def main():
    pairs = []
    rows = []
    for condition, seeds in (("recovery", (4110,4112)), ("normal", (3955,3958))):
        for seed in seeds:
            paths = [HERE / "trials" / f"altitude_{seed}_{condition}_{arm}.npz" for arm in ("old","new")]
            if not all(p.exists() for p in paths):
                continue
            old, new = [read(p) for p in paths]
            result = dict(seed=seed, condition=condition, match=match(old,new), old=summarize(old), new=summarize(new),
                          files=[p.name for p in paths], sha256=[hashlib.sha256(p.read_bytes()).hexdigest() for p in paths])
            if condition == "recovery":
                bc = read(HERE / "trials" / f"bc_{seed}_bc_student.npz")
                result["bc_match"] = match(bc,new)
                result["bc"] = summarize(bc)
            pairs.append(result)
            show = lambda arm: ("拾木 " if arm["success"] else arm["end"]+" ")+str(arm["ticks"])+" 刻"
            rows.append(f'| {seed} {condition} | {show(result["old"])} | {show(result["new"])} | {result["match"]["matched"]} |')
    (HERE / "altitude_pairs.jsonl").write_text("".join(json.dumps(p,ensure_ascii=False)+"\n" for p in pairs),encoding="utf8")
    text = "# 低处安全站位的采木恢复对照\n\n独立重置，真实游戏，固定前缀。拾木列只代表实际库存增加；接手后是否重新瞄准并砍木另记。完整配对和像素/向量误差见 [逐局账](altitude_pairs.jsonl)。\n\n| 世界 / 条件 | 原老师 | 修正版 | 触发诊断匹配 |\n|---|---|---|---|\n"+"\n".join(rows)+"\n"
    (HERE / "altitude_table.md").write_text(text,encoding="utf8")
    print(json.dumps(pairs,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
