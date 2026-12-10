"""Read the frozen Agent 2 historical package for design evidence, separately from Phase 0 signoff."""

from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np

from mc_rl.features import task_of_vectors
from mc_rl.macros import MACROS
from mc_rl.tasks import TASK_INDEX


ROOT = Path.cwd()
HISTORICAL = ROOT / "runs/demo/route3_dagger01_lessons"
RAW = ROOT / "evidence/agent2/dagger01/raw"
KEYS = {"pov", "vec", "mask", "labels"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_lists():
    index = {r["path"]: r for r in map(json.loads, (HISTORICAL / "samples.jsonl").read_text().splitlines())}
    worlds = {}
    for split in ("train", "validation"):
        manifest = HISTORICAL / (split + ".txt")
        paths = manifest.read_text().splitlines()
        assert len(paths) == len(set(paths))
        assert set(paths) == {path for path, row in index.items() if row["split"] == split}
        worlds[split] = {index[path]["seed"] for path in paths}
        widths = Counter()
        decisions = 0
        for rel in paths:
            row = index[rel]
            path = ROOT / rel
            assert sha(path) == row["sha256"], rel
            with np.load(path, allow_pickle=False) as data:
                n = len(data["labels"])
                assert n == row["stop"] - row["start"] == row["decisions"], rel
                assert set(data.files) == KEYS, rel
                vec, mask, labels, pov = (data[k] for k in ("vec", "mask", "labels", "pov"))
                assert (vec.dtype, mask.dtype, labels.dtype, pov.dtype) == (np.float32, np.bool_, np.int64, np.uint8)
                assert pov.shape == (n, 64, 64, 3) and mask.shape[0] == vec.shape[0] == n
                assert np.isfinite(vec).all() and ((0 <= labels) & (labels < mask.shape[1])).all()
                assert mask[np.arange(n), labels].all(), rel
                assert (task_of_vectors(vec) == TASK_INDEX[row["task"]]).all(), rel
                widths[(vec.shape[1], mask.shape[1])] += 1
                decisions += n
        print(f"{split}: {len(paths)} files, {decisions} actions, {len(worlds[split])} worlds, widths={dict(widths)}")
        print(f"  manifest SHA-256 {sha(manifest)}")
    assert worlds["train"].isdisjoint(worlds["validation"])
    print("samples.jsonl SHA-256", sha(HISTORICAL / "samples.jsonl"))
    return index


def audit_rows(index):
    cases = {
        "3958_obstacle": ({"craft_planks", "craft_stick", "craft_table", "place_table"}, 64, 79),
        "3972_water": ({"forward", "forward_jump", "chop"}, 0, 16),
    }
    for name, (macros, start, stop) in cases.items():
        path = RAW / f"survive_day_{name}.npz"
        rel = path.relative_to(ROOT).as_posix()
        with np.load(path, allow_pickle=False) as raw:
            trace = json.loads(str(raw["trace"]))
            labels = raw["labels"]
            assert len(trace) == len(labels) + 1 and raw["final_pov"].shape == (64, 64, 3)
            windows = [r for r in index.values() if r["source"] == rel]
            for row in windows:
                assert row["source_sha256"] == sha(path)
                a, b = row["start"], row["stop"]
                with np.load(ROOT / row["path"], allow_pickle=False) as cut:
                    for key in KEYS:
                        assert np.array_equal(cut[key], raw[key][a:b]), row["path"]
                print(f"{name} {row['split']} checked original rows [{a},{b})")
            print(f"{name}: source SHA-256 {sha(path)}")
            for i in range(start, min(stop, len(labels))):
                pre, post = trace[i:i + 2]
                action = MACROS[int(labels[i])]
                assert pre["ticks"] < post["ticks"] and action == post["macro"]
                assert raw["mask"][i, labels[i]]
                if action in macros or name == "3972_water":
                    cut = next((i - r["start"] for r in windows if r["start"] <= i < r["stop"]), None)
                    fields = ("log", "planks", "stick", "crafting_table") if name == "3958_obstacle" else ("air", "foot", "ground", "log")
                    changes = ", ".join(f"{field} {pre[field]:g}->{post[field]:g}" for field in fields)
                    print(f"  row={cut} step={i} ticks={pre['ticks']:g}->{post['ticks']:g} "
                          f"action={labels[i]}({action}) {changes}")


if __name__ == "__main__":
    audit_rows(verify_lists())
