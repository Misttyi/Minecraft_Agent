"""Collect and audit real v3 teacher episodes from the project root."""

import argparse
import json

from mc_rl.expert import Expert
from mc_rl.task_env import TaskEnv, make_base_factory
from scripts import collect_agent2_repair as collector
from scripts.agent2_foraging_stages import animal_stages, verify
from survive_day.constants import EVAL_SEEDS


TASKS = ("wood", "tools", "hunt", "eat")
SEEDS = {
    "development": (1522, 1525, 1527),
    "holdout": tuple(range(1720, 1730)),
    "endurance_dev": (1525,),
    "habitat_holdout": tuple(range(2020, 2030)),
    "inland_holdout": tuple(range(2120, 2130)),
    "field_holdout": tuple(range(1920, 1930)),
    "tracking_dev": (1525,),
    "tracking_holdout": tuple(range(1820, 1830)),
}


class ForagingEnv(TaskEnv):
    def __init__(self, *args, **kwargs):
        self.livestock_packet = kwargs.pop("livestock_packet", {})
        self.view_buffer = kwargs.pop("view_buffer", None)
        super().__init__(*args, **kwargs)
        path = collector.ROOT / "evidence/agent2/foraging_v3/timber_calibration.json"
        self.timber_weights = json.loads(path.read_text(encoding="utf8"))["weights"]

    def observation(self, raw):
        obs = super().observation(raw)
        if self.priv is not None:
            self.priv["teacher_view"] = obs["pov"]
            if self.trace:
                self.trace[-1]["animals_in_range"] = sorted(
                    {
                        e["name"]
                        for e in self.priv["entities"]
                        if e["name"] in ("Cow", "Pig", "Sheep", "Chicken")
                    }
                )
        if self.priv is not None:
            if self.view_buffer is not None:
                self.priv["view_hits"] = list(dict.fromkeys(self.view_buffer))
                self.view_buffer.clear()
                if self.trace:
                    self.trace[-1]["distant_animals"] = [
                        h for h in self.priv["view_hits"] if h[0] in ("Pig", "Cow")
                    ]
            for e in self.priv["entities"]:
                key = (e["name"], e["dx"], e["dy"], e["dz"])
                if key in self.livestock_packet:
                    e["id"], e["life"] = self.livestock_packet[key]
            self.priv["timber_weights"] = self.timber_weights
            self.priv["biome"] = int(raw.get("location_stats", {}).get("biome_id", -1))
        if self.trace and self.priv is not None:
            row = self.trace[-1]
            row["biome"] = int(raw.get("location_stats", {}).get("biome_id", -1))
            row["targets"] = [
                e for e in self.priv["entities"] if e["name"] in ("Cow", "Pig", "porkchop", "beef")
            ]
        return obs


def run(batch, seed, tasks):
    collector.DATA = collector.ROOT / "runs/demo/foraging_v3" / batch
    collector.EVIDENCE = collector.ROOT / "evidence/agent2/foraging_v3" / batch
    collector.DATA.mkdir(parents=True, exist_ok=True)
    teacher = Expert
    if batch.startswith("endurance"):
        from scripts.agent2_endurance import EnduranceExpert

        teacher = EnduranceExpert
    if batch.startswith("tracking"):
        from scripts.agent2_tracking import TrackingExpert

        teacher = TrackingExpert
    if batch == "field_holdout":
        from scripts.agent2_field import FieldExpert

        teacher = FieldExpert
    from collections import deque

    view_buffer = deque(maxlen=64) if batch == "inland_holdout" else None
    packet = {}
    factory = make_base_factory("minerl")
    if batch in ("habitat_holdout", "inland_holdout"):
        from scripts.agent2_livestock import make_livestock_factory

        factory = make_livestock_factory(packet, view_buffer)
        from scripts.agent2_habitat import HabitatExpert

        teacher = HabitatExpert
        if batch == "inland_holdout":
            from scripts.agent2_inland import InlandExpert

            teacher = InlandExpert
    env = ForagingEnv(
        factory, expert=teacher(seed), record=True, livestock_packet=packet, view_buffer=view_buffer
    )
    try:
        for task in tasks:
            collector.collect(env, task, seed)
    finally:
        env.close()


def audit(batch, final=False):
    data = collector.ROOT / "runs/demo/foraging_v3" / batch
    evidence = collector.ROOT / "evidence/agent2/foraging_v3" / batch
    rows = []
    for path in sorted(data.glob("*.json")):
        task, seed = path.stem.split("_")
        assert task in TASKS and int(seed) in SEEDS[batch], path
        row = verify(data, evidence / "replays", task, int(seed))
        if task in ("hunt", "eat"):
            row.update(animal_stages(evidence / "replays" / (path.stem + ".npz")))
        rows.append(row)
    if batch == "holdout":
        assert {(r["task"], r["seed"]) for r in rows} == {(t, s) for t in TASKS for s in SEEDS[batch]}
    if final and batch.endswith("_holdout"):
        for task in sorted({row["task"] for row in rows}):
            sample = sorted((row for row in rows if row["task"] == task), key=lambda row: row["seed"])
            assert tuple(row["seed"] for row in sample) == SEEDS[batch][: len(sample)], (batch, task)
            assert len(sample) == len(SEEDS[batch]) or sum(not row["success"] for row in sample) >= 3, (
                batch,
                task,
            )
        assert rows, batch
    (evidence / "episodes.jsonl").write_bytes(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows).encode()
    )
    for task in TASKS:
        subset = [r for r in rows if r["task"] == task]
        print(task, sum(r["success"] for r in subset), "/", len(subset))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("batch", choices=SEEDS)
    p.add_argument("--seed", type=int)
    p.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    p.add_argument("--audit", action="store_true")
    p.add_argument(
        "--final",
        action="store_true",
        help="also verify the fixed panel or its three-failure stopping rule",
    )
    args = p.parse_args()
    if args.audit:
        audit(args.batch, args.final)
    elif args.seed not in SEEDS[args.batch] or args.seed in EVAL_SEEDS:
        p.error("seed outside the named cohort")
    else:
        run(args.batch, args.seed, args.tasks)
