"""Read-only artifact tests. Never launch MineRL."""
import unittest
from collections import Counter

import torch
import numpy as np

from scripts.dagger12_eval import OUT, PATHS, schedule, load_dagger12, read_json, file_sha


class Dagger12Evidence(unittest.TestCase):
    def test_freeze(self):
        def load(arm):
            return torch.load(PATHS[arm], map_location="cpu", weights_only=True)
        base, candidate = load("cbc"), load("dagger12")
        self.assertEqual(base["conditions"], candidate["conditions"])
        a, b = base["model"], candidate["model"]
        self.assertEqual(set(a), set(b))
        self.assertEqual([k for k in a if not torch.equal(a[k], b[k])], ["condition.weight"])
        changed = (a["condition.weight"] != b["condition.weight"]).any(1).nonzero().flatten()
        self.assertEqual({base["conditions"][i.item()] for i in changed},
                         {"goal:navigation", "goal:gathering"})
        agent = load_dagger12()
        self.assertEqual(len(agent.dispatch.conditions), 39)

    def test_data(self):
        folder = OUT / "data"
        m = read_json(folder / "manifest.json")
        self.assertEqual(m["data_sha256"], file_sha(folder / "dagger.npz"))
        with np.load(folder / "dagger.npz", allow_pickle=False) as arrays:
            n = len(m["rows"])
            self.assertEqual(arrays["pov"].shape, (n, 64, 64, 3))
            self.assertEqual(arrays["vec"].shape, (n, 67))
            self.assertEqual(arrays["mask"].shape, (n, 33))
            self.assertTrue(arrays["mask"][np.arange(n), arrays["labels"]].all())
            self.assertEqual(arrays["conditions"].tolist(),
                             [m["conditions"][r["actual_condition"]] for r in m["rows"]])
        counts = Counter(r["source"] for r in m["rows"])
        self.assertEqual(counts, m["sources"])
        self.assertEqual(sum(counts[k] for k in ("intervention", "offline", "shadow")), 37)
        self.assertEqual(len({r["row_id"] for r in m["rows"]}), n)

    def test_selection(self):
        updates = 0
        for stage in ("conditional", "focus"):
            folder = OUT / stage
            history = read_json(folder / "history.json")
            for r in history:
                self.assertEqual(file_sha(folder / ("epoch_%02d.pt" % r["epoch"])), r["sha256"])
            updates += history[-1]["updates"]
        selection = read_json(OUT / "selection.json")
        self.assertEqual(selection["total_updates"], updates)
        self.assertEqual(file_sha(PATHS["dagger12"]), selection["sha256"])

    def test_seeds(self):
        runs = schedule()
        self.assertEqual(len(set((s, a) for s, a, _ in runs)), 21)
        self.assertEqual(sum(reuse for _, _, reuse in runs), 8)
        self.assertEqual(Counter(s for s, _, _ in runs), {s: 3 for s, _, _ in runs})
