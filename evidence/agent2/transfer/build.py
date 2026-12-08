"""Build additive BC lists from reviewed action ranges and verify observation/action alignment."""
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mc_rl.features import task_of_vectors
from mc_rl.macros import MACROS
from mc_rl.tasks import TASK_INDEX
from survive_day.constants import EVAL_SEEDS

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BASE = ROOT / "runs/demo/route3_fresh"
OUT = ROOT / "runs/demo/route3_agent2_supplement"
KEYS = ("vec", "pov", "mask", "labels")


def rel(p):
    return p.relative_to(ROOT).as_posix()


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def read_rows(p):
    return [json.loads(v) for v in p.read_text(encoding="utf8").splitlines()]


def write_jsonl(p, rows):
    p.write_bytes("".join(json.dumps(v, ensure_ascii=False) + "\n" for v in rows).encode())


def runs(indices):
    last = start = None
    for i in sorted(indices):
        if last is not None and i != last + 1:
            yield start, last + 1
            start = i
        if start is None:
            start = i
        last = i
    if start is not None:
        yield start, last + 1


def build():
    OUT.mkdir(exist_ok=True, parents=True)
    previous = read_rows(BASE / "samples.jsonl")
    partitions = {r["seed"]: r["split"] for r in read_rows(BASE / "episodes.jsonl")}
    covered = defaultdict(set)
    for r in previous:
        assert partitions[r["seed"]] == r["split"]
        covered[r["source"]].update(range(r["start"], r["stop"]))
    selected, windows = [], []
    for spec in json.loads((HERE / "lessons.json").read_text(encoding="utf-8-sig")):
        name, split = spec["name"], spec["split"]
        assert split in ("train", "validation")
        fresh = (HERE / "raw" / (name + ".npz")).exists()
        src = (HERE / "raw" if fresh else BASE) / (name + ".npz")
        source = rel(src)
        rp = src if fresh else ROOT / "evidence/agent2/replays" / (name + ".npz")
        with np.load(rp) as r:
            if fresh:
                trace = json.loads(str(r["trace"]))
                meta = json.loads(str(r["metadata"]))
            else:
                replay = json.loads(str(r["meta"]))
                trace, meta = replay["trace"], {"seed": replay["seed"], "setup": []}
        seed = meta["seed"]
        assert partitions.setdefault(seed, split) == split and seed not in (*EVAL_SEEDS, 3860, 3861, 3862)
        setup = set(meta["setup"])
        indices = set()
        with np.load(src) as f:
            labels, masks = f["labels"], f["mask"]
            assert len(labels) == len(masks) == len(f["vec"])
            assert f["pov"].shape == (len(labels), 64, 64, 3)
            if not fresh:
                with np.load(rp) as replay_data:
                    assert np.array_equal(replay_data["frames"][:-1], f["pov"])
            assert len(labels) + 1 == len(trace)
            assert [MACROS[i] for i in labels] == [r["macro"] for r in trace[1:]]
            assert masks[np.arange(len(labels)), labels].all()
            task = next(k for k in TASK_INDEX if name.startswith(k + "_"))
            assert (task_of_vectors(f["vec"]) == TASK_INDEX[task]).all()
            for skill, start, stop in spec["windows"]:
                assert 0 <= start < stop <= len(labels)
                rows = set(range(start, stop))
                assert not rows.intersection(setup), (name, skill, setup)
                indices.update(rows)
                windows.append(dict(source=source, replay=rel(rp), seed=seed, split=split, skill=skill,
                                    start=start, stop=stop, from_tick=int(trace[start]["ticks"]),
                                    to_tick=int(trace[stop]["ticks"]), previous_rows=len(rows & covered[source])))
            # Overlapping lessons stay separately addressable, but contribute only one copy of each action.
            arrays = {k: f[k] for k in KEYS} if indices - covered[source] else {}
            for start, stop in runs(indices - covered[source]):
                clip = OUT / f"{name}_{start}_{stop}.npz"
                sl = slice(start, stop)
                np.savez_compressed(clip, **{k: v[sl] for k, v in arrays.items()})
                with np.load(clip) as check:
                    assert set(check.files) == set(KEYS)
                    assert all(np.array_equal(check[k], arrays[k][sl]) for k in KEYS)
                selected.append(dict(path=rel(clip), sha256=sha(clip), source=source, source_sha256=sha(src),
                                     selection="transfer", task=task, seed=seed, split=split,
                                     start=start, stop=stop, decisions=stop-start,
                                     actions=dict(Counter(MACROS[i] for i in labels[sl]))))
                covered[source].update(range(start, stop))
    write_jsonl(OUT / "added_samples.jsonl", selected)
    write_jsonl(OUT / "samples.jsonl", previous + selected)
    write_jsonl(HERE / "windows.jsonl", windows)
    for split in ("train", "validation"):
        paths = (BASE / (split + ".txt")).read_text().splitlines()
        extra = [r["path"] for r in selected if r["split"] == split]
        assert len(set(paths + extra)) == len(paths + extra)
        (OUT / (split + ".txt")).write_bytes(("\n".join(paths + extra) + "\n").encode())
        print(split, len(extra), "new clips,", sum(r["decisions"] for r in selected if r["split"] == split), "new rows")


if __name__ == "__main__":
    build()
