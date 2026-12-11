"""Conditional behavior cloning over the frozen Phase 0 V2 source rows."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path, PurePosixPath

import numpy as np
import torch
from torch import nn

from mc_rl.macros import MACROS, MACRO_INDEX
from mc_rl.models import PovEncoder, _init, to_tensors
from mc_rl.phase0_v2_data import KEYS, canonical, digest, schema, validate_arrays

PACKAGE = "5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e"
PREFIX = PurePosixPath("runs/demo/phase0_v2")
QUOTAS = dict(navigation=2400, gathering=1600, crafting=960, recovery=960, shelter=640,
              food=640, survival=480, hunting=240, combat=80)
CONFIG = dict(seed=3303, epochs=10, batch_size=128, lr=0.0003, optimizer="Adam",
              loss="masked_cross_entropy", class_weight=1, vec_dim=67, pov_size=64,
              actions=33, condition_dim=32, training_game_decisions=0, training_game_episodes=0)
SAMPLING = dict(skill_targets=QUOTAS, stage_weight="sqrt(original_train_rows)",
                level_order=["skill", "phase", "world", "window", "row"],
                repeat_max=4, rare_stage_max_rows=5, rare_stage_repeat_max=2,
                coarse_probability=0.5, method="seeded choice per eligible draw",
                sequence_columns=["train_source_index", "condition_id"])

# These modes are shared by the offline loss and the runtime action selector.
def route_mask(condition, course_mask, routes):
    effective = course_mask.copy()
    # The learned controller can swing sparsely only in the two independently
    # gated routes. Sustained mining (chop) is a separate course macro.
    attack_allowed = (condition in ("goal:hunting", "hunting/strike")
                      and routes["hunt"]["attack"]) or (
                      condition == "combat/engage" and routes["combat"]["attack"])
    if not attack_allowed:
        effective[..., MACRO_INDEX["attack"]] = False
    return effective


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


@dataclass(frozen=True)
class SourceRow:
    path: str
    row: int
    world: str
    origin: str
    fine: str
    coarse: str
    action: int

    @property
    def skill(self):
        return self.fine.split("/")[0]


class FrozenData:
    def __init__(self, root):
        root = Path(root)
        manifest = read_json(root / "package_manifest.json")
        members = manifest["files"]
        if manifest["package_sha256"] != PACKAGE or digest(canonical(members)) != PACKAGE:
            raise ValueError("unexpected frozen package fingerprint")
        files = {entry["path"]: entry for entry in members}

        def read(name):
            entry = files[name]
            content = (root / PurePosixPath(name).relative_to(PREFIX)).read_bytes()
            if len(content) != entry["size_bytes"] or digest(content) != entry["sha256"]:
                raise ValueError("frozen file fingerprint mismatch: " + name)
            return content

        def index(name):
            return read(str(PREFIX / name)).decode("utf-8")

        def records(name):
            return list(map(json.loads, index(name).splitlines()))

        self.schema = json.loads(index("schema.json"))
        if self.schema != schema():
            raise ValueError("frozen schema differs from course schema")
        trajectories = {a["trajectory_id"]: a for a in records("trajectories.jsonl")}
        self.reserved_seeds = {a["seed"] for a in trajectories.values()}
        self.reserved_seeds.update(json.loads(index("exclusions.json"))["seeds"])
        window_records = records("windows.jsonl")
        windows = {a["path"]: a for a in window_records}
        annotations = defaultdict(dict)
        for row in records("annotations.jsonl"):
            by_row = annotations[row["path"]]
            if row["row"] in by_row:
                raise ValueError("duplicate (path,row)")
            by_row[row["row"]] = row
        if len(windows) != len(window_records) or set(windows) != set(annotations):
            raise ValueError("window and annotation keys differ")
        self.rows, self.arrays = {}, {}
        world_side = {}
        steps = defaultdict(dict)
        log_col = next(c["column"] for c in self.schema["columns"] if c["name"] == "inventory.log")
        for side, expected in (("train", 12832), ("validation", 5454)):
            paths = index(side + ".txt").splitlines()
            if len(paths) != len(set(paths)) or set(paths) != {
                    path for path, w in windows.items() if w["split"] == side}:
                raise ValueError("frozen split manifest mismatch")
            metadata, arrays = [], defaultdict(list)
            for path in paths:
                w = windows[path]
                tr = trajectories[w["trajectory_id"]]
                world = tr["world_id"]
                if tr["split"] != side or world_side.setdefault(world, side) != side:
                    raise ValueError("cross-side world or trajectory")
                if files[path]["sha256"] != w["sha256"]:
                    raise ValueError("window fingerprint differs from manifest")
                with np.load(BytesIO(read(path)), allow_pickle=False) as npz:
                    values = dict(npz)
                validate_arrays(values, tr["task"])
                size = len(values["labels"])
                if size != w["stop"] - w["start"] or set(annotations[path]) != set(range(size)):
                    raise ValueError("window and NPZ have different (path,row) keys")
                for i, action in enumerate(values["labels"]):
                    row = annotations[path][i]
                    if (row["trajectory_id"] != w["trajectory_id"] or row["world_id"] != world
                            or row["origin"] != w["origin"] or row["expert_action"] != action
                            or row["step"] != w["start"] + i):
                        raise ValueError("source action and annotation do not join")
                    skill, phase = row["skill_id"], row["phase_id"]
                    fine = skill + "/" + phase
                    coarse = {"navigation": "goal:navigation", "gathering": "goal:gathering",
                              "hunting": "goal:hunting", "shelter": "goal:shelter"}.get(skill, "")
                    step = row["step"]
                    if step in steps[side, w["trajectory_id"]]:
                        raise ValueError("duplicate source step")
                    steps[side, w["trajectory_id"]][step] = (len(metadata), float(values["vec"][i, log_col]))
                    if skill == "navigation" and tr["task"] == "wood":
                        coarse = "goal:gathering"
                    metadata.append(SourceRow(path, i, world, row["origin"], fine, coarse, int(action)))
                for key in KEYS:
                    arrays[key].append(values[key])
            if len(metadata) != expected:
                raise ValueError("frozen row total mismatch")
            self.rows[side] = metadata
            self.arrays[side] = {key: np.concatenate(arrays[key]) for key in KEYS}

        # Connect a contiguous navigation approach to a gathering segment only
        # when standard inventory in that segment confirms an actual log gain.
        for (side, _), by_step in steps.items():
            rows = self.rows[side]
            tail = None
            wood = False
            for step, (i, logs) in sorted(by_step.items(), reverse=True):
                row = rows[i]
                following = by_step.get(step + 1)
                if following is None:
                    wood = False
                elif row.skill == "gathering":
                    wood = (logs < following[1] or (tail == "gathering" and wood))
                elif row.skill == "navigation":
                    if wood:
                        rows[i] = SourceRow(row.path, row.row, row.world, row.origin,
                                            row.fine, "goal:gathering", row.action)
                else:
                    wood = False
                tail = row.skill

    def conditions(self, routes):
        names = list(dict.fromkeys(
            "/".join(pair) for pair in self.schema["skill_phase_pairs"]))
        names += ["goal:" + skill for skill in QUOTAS
                  if any(r.coarse == "goal:" + skill for r in self.rows["train"])]
        ids = {name: i for i, name in enumerate(names)}
        by_name = {name: {"id": i, "source_phases": set(), "train": Counter(),
                          "validation": Counter(), "worlds": defaultdict(set)}
                   for name, i in ids.items()}
        self.eligible = {}
        for side, rows in self.rows.items():
            masks = self.arrays[side]["mask"]
            allowed = {name: route_mask(name, masks, routes) for name in ids}
            choices = []
            for i, row in enumerate(rows):
                if row.fine not in ids:
                    raise ValueError("unknown source phase")
                actual = tuple(name for name in (row.fine, row.coarse)
                               if name and allowed[name][i, row.action])
                choices.append(actual)
                for name in actual:
                    entry = by_name[name]
                    entry["source_phases"].add(row.fine)
                    entry[side][row.origin] += 1
                    entry["worlds"][side].add(row.world)
            self.eligible[side] = choices
        for entry in by_name.values():
            entry["source_phases"] = sorted(entry["source_phases"])
            entry["worlds"] = {side: sorted(entry["worlds"][side]) for side in self.rows}
        return by_name

    def batch(self, side, seq, names, routes, device):
        indices, ids = seq.T
        input_arrays = self.arrays[side]
        obs = {key: input_arrays[key][indices] for key in ("pov", "vec", "mask")}
        for cid in np.unique(ids):
            group = ids == cid
            obs["mask"][group] = route_mask(names[int(cid)], obs["mask"][group], routes)
        return (to_tensors(obs, device), torch.as_tensor(ids, device=device),
                torch.as_tensor(input_arrays["labels"][indices], device=device))


class ConditionalBC(nn.Module):
    def __init__(self, conditions):
        super().__init__()
        self.pov = PovEncoder()
        self.vec = nn.Sequential(_init(nn.Linear(67, 128), 2 ** 0.5), nn.Tanh(),
                                 _init(nn.Linear(128, 128), 2 ** 0.5), nn.Tanh())
        self.condition = nn.Embedding(conditions, CONFIG["condition_dim"])
        self.trunk = nn.Sequential(_init(nn.Linear(416, 256), 2 ** 0.5), nn.ReLU(),
                                   _init(nn.Linear(256, len(MACROS)), 0.01))

    def forward(self, obs, condition):
        features = torch.cat((self.pov(obs["pov"]), self.vec(obs["vec"]),
                              self.condition(condition)), dim=-1)
        return self.trunk(features).masked_fill(~obs["mask"], -1e8)


def sample_epoch(rows, eligible, vocabulary, epoch):
    rng = np.random.default_rng(np.random.SeedSequence([CONFIG["seed"], epoch]))
    groups = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    stage_sizes = Counter(row.fine for row in rows)
    for i, row in enumerate(rows):
        if eligible[i]:
            groups[row.skill][row.fine][row.world][row.path].append(i)
    remaining = np.array([2 if stage_sizes[row.fine] <= 5 else 4 for row in rows])
    seq, counts, moved = [], Counter(), Counter()

    def pick(keys, weights=None):
        choices = sorted(keys)
        if weights is None:
            return choices[rng.integers(len(choices))]
        p = np.array([weights[key] for key in choices], dtype=float)
        return choices[rng.choice(len(choices), p=p / p.sum())]

    weights = {phase: size ** 0.5 for phase, size in stage_sizes.items()}
    for slot, quota in QUOTAS.items():
        for _ in range(quota):
            if not groups:
                moved[(slot, "shortfall")] += 1
                continue
            skill = slot if slot in groups else pick(groups, QUOTAS)
            if skill != slot:
                moved[(slot, skill)] += 1
            phases = groups[skill]
            phase = pick(phases, weights)
            worlds = phases[phase]
            world = pick(worlds)
            windows = worlds[world]
            path = pick(windows)
            candidates = windows[path]
            pos = rng.integers(len(candidates))
            row_id = candidates[pos]
            opts = eligible[row_id]
            condition = opts[rng.integers(len(opts))]
            seq.append((row_id, vocabulary[condition]["id"]))
            counts[row_id] += 1
            remaining[row_id] -= 1
            if remaining[row_id] == 0:
                candidates[pos] = candidates[-1]
                candidates.pop()
                if not candidates:
                    del windows[path]
                if not windows:
                    del worlds[world]
                if not worlds:
                    del phases[phase]
                if not phases:
                    del groups[skill]
    rng.shuffle(seq)
    seq = np.asarray(seq, dtype=np.int64).reshape(-1, 2)
    names = {entry["id"]: name for name, entry in vocabulary.items()}
    if any(n > (2 if stage_sizes[rows[i].fine] <= 5 else 4) for i, n in counts.items()):
        raise ValueError("physical row cap exceeded")
    report = dict(epoch=epoch, target=QUOTAS, target_rows=sum(QUOTAS.values()), rows=len(seq),
                  unique_rows=len(counts), max_row_repeats=max(counts.values(), default=0),
                  reallocation=[{"from": a, "to": b, "rows": n} for (a, b), n in moved.items()])
    for field in ("skill", "fine", "action", "world", "origin"):
        report[field] = Counter(getattr(rows[i], field) for i, _ in seq)
    report["condition"] = Counter(names[cid] for _, cid in seq)
    if sum(report["condition"].values()) != len(seq):
        raise ValueError("sampling count mismatch")
    return seq, report
