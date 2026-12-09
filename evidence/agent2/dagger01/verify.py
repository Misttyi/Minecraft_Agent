"""Verify source provenance, section boundaries, student-only fields and the production BC reader."""

import json
import re
from collections import defaultdict

import numpy as np

from evidence.agent2.dagger01.build import HERE, OUT, ROOT, PRIOR, read_rows, sha
from mc_rl.imitation import load_demos


def verify():
    episodes = {e["source"]: e for e in read_rows(HERE / "episodes.jsonl")}
    index = read_rows(OUT / "samples.jsonl")
    new = read_rows(OUT / "added_samples.jsonl")
    assert index == read_rows(PRIOR / "samples.jsonl") + new
    seeds = {s: {r["seed"] for r in index if r["split"] == s} for s in ("train", "validation")}
    assert seeds["train"].isdisjoint(seeds["validation"])
    seen_rows = defaultdict(set)
    keys = {"vec", "mask", "labels", "pov"}
    windows = read_rows(HERE / "windows.jsonl")
    assert {r["source"] for r in new} <= episodes.keys()
    for src, e in episodes.items():
        assert sha(ROOT / src) == e["sha256"]
        assert e["seed"] not in {3884, 3885, 3886}
        with np.load(ROOT / src) as raw:
            n = len(raw["labels"])
            trace = json.loads(str(raw["trace"]))
            assert len(trace) == n + 1 and np.all(np.diff([r["ticks"] for r in trace]) > 0)
            for w in (r for r in windows if r["source"] == src):
                a, b = w["start"], w["stop"]
                assert (w["seed"], w["split"]) == (e["seed"], e["split"])
                assert 0 <= a < b <= n and (w["from_tick"], w["to_tick"]) == (
                    trace[a]["ticks"],
                    trace[b]["ticks"],
                )
                assert w["skill"] == "bulk_first" or e["cases"][w["skill"]]["success"]
            for s in (r for r in new if r["source"] == src):
                assert (s["seed"], s["split"], s["source_sha256"]) == (e["seed"], e["split"], e["sha256"])
                a, b = s["start"], s["stop"]
                assert (s["from_tick"], s["to_tick"]) == (trace[a]["ticks"], trace[b]["ticks"])
                ids = set(range(a, b))
                assert 0 <= a < b <= n and ids.isdisjoint(e["excluded"])
                assert ids.isdisjoint(seen_rows[src])
                seen_rows[src].update(ids)
                p = ROOT / s["path"]
                assert sha(p) == s["sha256"]
                with np.load(p) as f:
                    assert set(f.files) == keys
                    assert all(np.array_equal(f[k], raw[k][a:b]) for k in keys)
    for split in seeds:
        paths = (OUT / (split + ".txt")).read_text().splitlines()
        assert len(paths) == len(set(paths)) and set(paths) == {
            r["path"] for r in index if r["split"] == split
        }
        data = load_demos([str(ROOT / p) for p in paths])
        n = len(data["labels"])
        assert set(data) == keys and all(len(v) == n for v in data.values())
        assert data["mask"][np.arange(n), data["labels"]].all()
        print(split, len(paths), "files,", n, "decisions")
    for p in (HERE / "replays").glob("*.html"):
        payload = json.loads(
            re.search(
                r'<script id="record" type="application/json">(.*?)</script>',
                p.read_text(encoding="utf8"),
                re.S,
            )[1]
        )
        frames = payload["frames"]
        assert len(frames) >= 2 and np.all(np.diff([f["tick"] for f in frames]) >= 0)
        assert all(f["image"].startswith("data:image/") for f in frames)
    print(len(episodes), "raw captures verified")


if __name__ == "__main__":
    verify()
