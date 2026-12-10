"""Read-only audit and verification tools for the Phase 0 V2 adaptation."""

import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mc_rl.features import vectorize
from mc_rl.phase0_v2_data import (LEGACY_COLUMNS, V1_SHA256, VERSION, canonical, digest,
                                  file_sha, legacy_candidate, schema, validate_arrays)
from mc_rl.survival_manager import PHASES
from mc_rl.tasks import TASK_INDEX
from survive_day.constants import EVAL_SEEDS


ROOT = Path(__file__).resolve().parents[1]


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def rows(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def paths(path):
    return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def repo_path(root, name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name:
        raise ValueError("invalid repository-relative name")
    candidate = root / name
    if Path(name).is_absolute() or ".." in Path(name).parts:
        raise ValueError("path leaves package")
    candidate.resolve().relative_to(root.resolve())
    return candidate


def manifest(path, root, expected=None):
    data = read_json(path)
    members = data["files"]
    names = [entry["path"] for entry in members]
    if names != sorted(set(names)) or path.resolve() in {repo_path(root, name).resolve() for name in names}:
        raise ValueError("unordered/duplicate manifest or self inclusion")
    package_sha = digest(canonical(members))
    if data["package_sha256"] != package_sha or (expected is not None and package_sha != expected):
        raise ValueError("package SHA-256 mismatch")
    for entry in members:
        path_i = repo_path(root, entry["path"])
        if path_i.stat().st_size != entry["size_bytes"] or file_sha(path_i) != entry["sha256"]:
            raise ValueError("file SHA-256 or size mismatch: " + entry["path"])
    return package_sha, set(names)


def legacy_layout(checkout):
    # Import the pinned old feature definitions on their original source path.
    expression = """
import json
from mc_rl.features import VECTOR_NAMES, HAND_ITEMS, EXTRA_NAMES, snapshot, vectorize
from mc_rl.macros import MACROS
from mc_rl.tasks import TASKS, EXTENSION_TASKS
from survive_day.constants import INVENTORY_ITEMS
prefix = [k for k, _ in VECTOR_NAMES] + ["yaw_sin", "yaw_cos"]
inventory = ["inventory." + k for k in INVENTORY_ITEMS]
hands = ["hand." + k for k in HAND_ITEMS]
tasks = [["task." + task.name for task in group] for group in (TASKS, EXTENSION_TASKS)]
state = snapshot({"inventory": {name: i + 1 for i, name in enumerate(INVENTORY_ITEMS)}})
state.update(life=12, food=15, air=200, pitch=-20, yaw=24, hand="cooked_beef", ticks=15000,
             dy=-3, dist=11, home_rel=120, xp=3, furnace_near=1, table_near=1)
vectors = [vectorize(state, index).tolist() for index in range(sum(map(len, tasks)))]
print(json.dumps([prefix + inventory + hands + tasks[0] + list(EXTRA_NAMES) + tasks[1],
                  list(MACROS), state, vectors]))
"""
    actual, actions, state, old_vectors = json.loads(subprocess.check_output(
        [sys.executable, "-B", "-c", expression], cwd=checkout, text=True,
    ))
    expected = schema()
    if tuple(actual) != LEGACY_COLUMNS or actions != expected["macros"]:
        raise ValueError("legacy named vector/macro layout differs")
    state.update({name: 0 for name in ("mutton", "chicken", "cooked_mutton", "cooked_chicken",
                                       "rabbit", "cooked_rabbit")})
    new_vectors = [vectorize(state, index)[:61] for index in TASK_INDEX.values()]
    if not np.array_equal(np.asarray(old_vectors, np.float32), new_vectors):
        raise ValueError("legacy vector transforms or task layout differ")
    return tuple(actual)


def audit_legacy(checkout):
    package = checkout / "runs/demo/phase0_v1"
    package_sha, _ = manifest(checkout / "evidence/agent2/phase0/package_manifest.json", checkout, V1_SHA256)
    columns = legacy_layout(checkout)
    trajectory = {r["trajectory_id"]: r for r in rows(package / "trajectories.jsonl")}
    windows = {r["path"]: r for r in rows(package / "windows.jsonl")}
    excluded = {int(seed) for seed in read_json(package / "summary.json")["excluded_worlds"]} | set(EVAL_SEEDS)
    allocation = {}
    totals = defaultdict(Counter)
    for split in ("train", "validation"):
        for filename in paths(package / (split + ".txt")):
            window = windows[filename]
            source = trajectory[window["trajectory_id"]]
            seed = source["seed"]
            if seed in excluded or allocation.setdefault(seed, split) != split or window["split"] != split:
                raise ValueError(f"leaked world {seed}")
            with np.load(repo_path(checkout, filename), allow_pickle=False) as bundle:
                _, reasons = legacy_candidate(dict(bundle), source["task"],
                                              columns=columns, verified_sha256=package_sha)
            totals[split].update(reasons)
    print("legacy", package_sha, "verified columns", len(columns), "worlds", len(allocation))
    for split, counts in sorted(totals.items()):
        print(split, sum(counts.values()), dict(sorted(counts.items())))
    return allocation, excluded


def verify_output(data):
    if read_json(data / "schema.json") != schema():
        raise ValueError("unknown frozen schema or reordered vector/macros")
    if not (data / "package_manifest.json").is_file():
        raise SystemExit("blocked: V2 training package has not been admitted")
    _, members = manifest(data / "package_manifest.json", ROOT)
    for name in ("schema.json", "trajectories.jsonl", "windows.jsonl", "annotations.jsonl",
                 "train.txt", "validation.txt"):
        if (data / name).resolve().relative_to(ROOT.resolve()).as_posix() not in members:
            raise ValueError("unhashed contract file: " + name)
    trajectories = {}
    allocation, source_intervals = {}, defaultdict(set)
    for tr in rows(data / "trajectories.jsonl"):
        tid, seed = tr["trajectory_id"], tr["seed"]
        if (tr["schema_version"] != VERSION or tid in trajectories or type(seed) is not int or seed < 0
                or seed in EVAL_SEEDS or tr["world_id"] != f"minerl:{seed}"
                or tid != f'{tr["world_id"]}/{tr["task"]}/{tr["source_sha256"]}'):
            raise ValueError("invalid trajectory identity")
        side = tr["split"]
        if side not in ("train", "validation", "diagnostic"):
            raise ValueError("invalid trajectory split")
        if side != "diagnostic" and allocation.setdefault(seed, side) != side:
            raise ValueError("cross-side world")
        trajectories[tid] = tr
    annotation = defaultdict(list)
    for row in rows(data / "annotations.jsonl"):
        annotation[row["path"]].append(row)
    windows = {}
    for window in rows(data / "windows.jsonl"):
        name = window["path"]
        tr = trajectories[window["trajectory_id"]]
        start, stop = window["start"], window["stop"]
        if (window["schema_version"] != VERSION or name not in members or name in windows
                or window["split"] != tr["split"] or not 0 <= start < stop <= tr["source_decisions"]):
            raise ValueError("invalid window")
        interval = set(range(start, stop))
        previous = source_intervals[tr["source_sha256"]]
        if previous & interval or any(interval.intersection(range(a, b)) for a, b in tr["setup_ranges"]):
            raise ValueError("duplicate source interval or setup leakage")
        previous.update(interval)
        path = repo_path(ROOT, name)
        if file_sha(path) != window["sha256"]:
            raise ValueError("window SHA-256 mismatch")
        with np.load(path, allow_pickle=False) as arrays:
            validate_arrays(dict(arrays), tr["task"])
            labels = arrays["labels"]
        if len(annotation[name]) != stop - start or len(labels) != stop - start:
            raise ValueError("row count mismatch")
        last_tick = None
        for i, (row, expected) in enumerate(zip(annotation[name], labels)):
            before, after = row["tick_before"], row["tick_after"]
            triad = [row[key] for key in ("progress", "success", "failure")]
            if (row["schema_version"] != VERSION or row["row"] != i or row["step"] != start + i
                    or row["trajectory_id"] != tr["trajectory_id"] or row["world_id"] != tr["world_id"]
                    or type(row["expert_action"]) is not int or row["expert_action"] != expected
                    or type(before) is not int or type(after) is not int or not 0 <= before < after
                    or (last_tick is not None and before != last_tick)
                    or row["phase_id"] not in PHASES.get(row["skill_id"], ())
                    or any(value is not None and type(value) is not bool for value in triad)
                    or (triad[1] is True and triad[2] is True)
                    or row.get("visibility") in ("teacher_only", "uncertain")
                    or not isinstance(row["evidence"], list)
                    or not all(isinstance(e, str) for e in row["evidence"])):
                raise ValueError("invalid action annotation")
            last_tick = after
        windows[name] = window["split"]
    if set(annotation) != set(windows):
        raise ValueError("orphan annotation")
    for split in ("train", "validation"):
        listed = paths(data / (split + ".txt"))
        expected = {name for name, side in windows.items() if side == split}
        if not listed or len(listed) != len(set(listed)) or set(listed) != expected:
            raise ValueError("split list mismatch")
        print(split, len(listed), sum(len(annotation[name]) for name in listed))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("schema")
    legacy = sub.add_parser("legacy")
    legacy.add_argument("--legacy", required=True, type=Path)
    audit = sub.add_parser("audit")
    audit.add_argument("--legacy", required=True, type=Path)
    audit.add_argument("--supplement", required=True, type=Path)
    verify = sub.add_parser("verify")
    verify.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "schema":
        print(json.dumps(schema(), indent=2, ensure_ascii=False))
    elif args.command == "verify":
        verify_output(args.data)
    else:
        audit_legacy(args.legacy.resolve())
        if args.command == "audit":
            if not (args.supplement / "package_manifest.json").is_file():
                parser.exit(1, "blocked: Agent 2 supplement manifest not present\n")
            pinned, members = manifest(args.supplement / "package_manifest.json", ROOT)
            print("supplement bytes verified", pinned, len(members), "manifest members")
            parser.exit(1, "blocked: pin Agent 2's published commit and cross-signoff before native review\n")


if __name__ == "__main__":
    main()
