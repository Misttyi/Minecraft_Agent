"""Build, audit and verify the frozen Phase 0 V2 BC package."""

import argparse
from collections import Counter, defaultdict
import csv
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

from mc_rl.features import MEAT_ITEMS, vectorize
from mc_rl.phase0_v2_data import (ANIMAL_MEAT, KEYS, LEGACY_COLUMNS, RECIPE_CHANGE, V1_SHA256, VERSION, canonical, digest,
                                  file_sha, legacy_candidate, schema, validate_arrays)
from mc_rl.survival_manager import CONFIG, PHASES
from mc_rl.skill_agent import CONTROL_ONLY, Dispatch
from mc_rl.macros import MACROS, action_mask
from mc_rl.tasks import TASK_INDEX
from survive_day.constants import EVAL_SEEDS


ROOT = Path(__file__).resolve().parents[1]
SUPPLEMENT_SHA = "6aac3f4ec334dce6ece5d22816ab2ca76ea4925d6b8d42c02c7fcbb74968e2fb"
SUPPLEMENT_COMMIT = "1f39de9b8449d0ad011ceedf4ce53141da6719c0"
SIDES = ("train", "validation")
DATA = ROOT / "runs/demo/phase0_v2"
REPORT = ROOT / "runs/bc/phase0_manager_v2"
PLAN = "2afa104"
LEGACY_COMMIT = "2f82e0ed8ff485ff19081d4973f09d4f7074b762"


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
    package_sha, members = manifest(data / "package_manifest.json", ROOT)
    check_binding = read_json(data / "package_manifest.json")
    routes = read_json(REPORT / "dispatch.json")
    if check_binding["dispatch_sha256"] != file_sha(REPORT / "dispatch.json"):
        raise ValueError("dispatch binding mismatch")
    Dispatch.load(REPORT / "dispatch.json")
    excluded = set(read_json(data / "exclusions.json")["seeds"])
    for name in ("schema.json", "trajectories.jsonl", "windows.jsonl", "annotations.jsonl",
                 "train.txt", "validation.txt"):
        if (data / name).resolve().relative_to(ROOT.resolve()).as_posix() not in members:
            raise ValueError("unhashed contract file: " + name)
    trajectories = {}
    allocation, source_intervals = {}, defaultdict(set)
    for tr in rows(data / "trajectories.jsonl"):
        tid, seed = tr["trajectory_id"], tr["seed"]
        if (tr["schema_version"] != VERSION or tid in trajectories or type(seed) is not int or seed < 0
                or seed in excluded or seed in EVAL_SEEDS or tr["world_id"] != f"minerl:{seed}"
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
    if routes["training_pairs"] != training_pairs(annotation, windows, trajectories):
        raise ValueError("training pairs do not match frozen annotations")
    for split in ("train", "validation"):
        listed = paths(data / (split + ".txt"))
        expected = {name for name, side in windows.items() if side == split}
        if not listed or len(listed) != len(set(listed)) or set(listed) != expected:
            raise ValueError("split list mismatch")
        print(split, len(listed), sum(len(annotation[name]) for name in listed))
    print("verified package", package_sha, "dispatch", check_binding["dispatch_sha256"])


def supplement_index(package, legacy, excluded):
    episodes = {}
    seeds = set()
    plan = {item["seed"]: item for item in rows(package / "collection_plan.jsonl")}
    for episode in rows(package / "episodes.jsonl"):
        seed, side = episode["seed"], episode["split"]
        if (type(seed) is not int or seed in seeds or seed in excluded or seed in legacy
                or episode["world_id"] != f"minerl:{seed}" or side not in SIDES
                or episode["episode_id"] in episodes
                or any(episode[k] != plan[seed][k] for k in ("world_id", "split", "task"))):
            raise ValueError(f"world identity or split collision: {seed}")
        seeds.add(seed)
        episodes[episode["episode_id"]] = episode
    if seeds != set(plan):
        raise ValueError("episode/plan census")
    used = defaultdict(set)
    windows = {}
    for w in rows(package / "windows.jsonl"):
        episode = episodes[w["episode_id"]]
        if any(w[k] != episode[k] for k in ("source", "replay", "source_sha256", "seed", "world_id", "split", "task")):
            raise ValueError("source/window identity")
        a, b = w["start"], w["stop"]
        if (w["path"] in windows or w["eligibility"] != "candidate" or w["setup"]
                or not 0 <= a < b <= episode["completed_actions"]):
            raise ValueError("window bounds or eligibility")
        selected = set(range(a, b))
        if used[w["source_sha256"]] & selected:
            raise ValueError("overlapping original actions")
        used[w["source_sha256"]].update(selected)
        windows[w["path"]] = w
    for side in SIDES:
        listed = paths(package / (side + ".txt"))
        relevant = [w for w in windows.values() if w["split"] == side]
        if len(listed) != len(relevant) or set(listed) != {w["path"] for w in relevant}:
            raise ValueError("candidate lists do not match windows")
        print(side, "candidate windows", len(relevant), "actions", sum(w["stop"]-w["start"] for w in relevant),
              "recorded worlds", sum(e["split"] == side for e in episodes.values()))
    return episodes, windows


def check_candidate_arrays(windows, root):
    checked = Counter()
    for name, w in windows.items():
        path = repo_path(root, name)
        if file_sha(path) != w["sha256"]:
            raise ValueError("published candidate SHA-256 mismatch: " + name)
        with np.load(path, allow_pickle=False) as arrays:
            validate_arrays(dict(arrays), w["task"])
            n = len(arrays["labels"])
        if n != w["stop"] - w["start"]:
            raise ValueError("candidate row count differs from original interval")
        checked[w["split"], "rows"] += n
        checked[w["split"], "windows"] += 1
    for side in SIDES:
        print("checked candidate arrays", side, checked[side, "windows"], checked[side, "rows"])


def joint_audit(package, legacy, excluded, *, metadata_only=False, report_dir=None, candidate_root=None):
    root = package.parents[2]
    evidence = root / "evidence/agent2/phase0_v2_supplement"
    episodes, windows = supplement_index(package, legacy, excluded)
    review_text = (evidence / "manager_review.md").read_text(encoding="utf-8")
    if "ae1911ddc8b14e4c5551777c4812644acf266bb7" not in review_text or "已审阅" not in review_text:
        raise ValueError("missing exact Manager cross-signoff")
    reviews = rows(evidence / "manual_chain_reviews.jsonl")
    confirmed = defaultdict(set)
    cut_off = Counter()
    by_episode = defaultdict(list)
    for w in windows.values():
        by_episode[w["episode_id"]].append((w["start"], w["stop"]))
    review_rows = []
    for review in reviews:
        ep = episodes[review["episode_id"]]
        if review["complete_chain_confirmed"] is not True:
            continue
        trigger = review["trigger"]
        a, b = review["start"], review["stop"]
        if (ep["task"] != "survive_day" or not 0 <= a < b <= ep["completed_actions"]
                or not 0 <= trigger["food"] <= 15 or trigger["all_ten_meats"] != 0):
            raise ValueError("chain outside the required running conditions")
        confirmed[ep["split"]].add(ep["seed"])
        if trigger["tick"] >= 9000:
            cut_off[ep["split"]] += 1
        ranges = by_episode[ep["episode_id"]]
        phase_rows = {name: sum(any(lo <= step < hi for lo, hi in ranges) for step in set(steps))
                      for name, steps in review["phase_evidence"].items()}
        retained = sum(max(0, min(hi, b) - max(lo, a)) for lo, hi in ranges)
        review_rows.append((ep["episode_id"], ep["split"], review["species"], trigger["tick"],
                            b - a, retained, phase_rows))
    print("published strict chain worlds", {s: sorted(confirmed[s]) for s in SIDES})
    print("strict reviewed chains beyond historical cutoff", dict(cut_off))
    for entry in review_rows:
        print("strict chain / candidate overlap", *entry)
    if candidate_root is not None:
        check_candidate_arrays(windows, candidate_root.resolve())
    if report_dir:
        report_dir.mkdir(parents=True, exist_ok=True)
        with (report_dir / "world_registry.csv").open("w", encoding="utf-8", newline="") as out:
            writer = csv.writer(out, lineterminator="\n")
            writer.writerow(("world_id", "split", "source"))
            writer.writerows((f"minerl:{seed}", side, "v1") for seed, side in sorted(legacy.items()))
            writer.writerows((f"minerl:{seed}", "excluded", "v1_registry_or_official") for seed in sorted(excluded))
            writer.writerows((e["world_id"], e["split"], "v2") for e in episodes.values())
    if not metadata_only:
        # The original verifier rechecks frame bytes, all N+1 pre/post boundaries,
        # the vector and mask of every standard state, and the canonical payload.
        package_manifest = read_json(package / "package_manifest.json")
        pinned = package_manifest["package_sha256"]
        if pinned != SUPPLEMENT_SHA or digest(canonical(package_manifest["files"])) != pinned:
            raise ValueError("supplement receipt mismatch")
        subprocess.run([sys.executable, "-B", "-m", "evidence.agent2.phase0_v2_supplement.verify",
                        "--root", package.relative_to(root).as_posix()], cwd=root, check=True)
        print("verified supplement", SUPPLEMENT_COMMIT, pinned)
        for review in reviews:
            ep = episodes[review["episode_id"]]
            path = repo_path(root, ep["replay"])
            trace = read_json(path)["trace"]
            for entry in review["boundary_hashes"]:
                filename = path.parent / "boundaries" / f'{entry["step"]:06d}'
                if (file_sha(filename.with_suffix(".json")) != entry["json_sha256"]
                        or file_sha(filename.with_suffix(".npz")) != entry["pov_npz_sha256"]):
                    raise ValueError("manual review bound to the wrong original frame")
            if review["complete_chain_confirmed"] is True:
                start, stop, item = review["start"], review["stop"], ANIMAL_MEAT[review["species"]]
                state = trace[start]["state"]
                if (trace[start]["ticks"] != review["trigger"]["tick"] or state["food"] != review["trigger"]["food"]
                        or state["meat"] != 0 or trace[stop]["state"][item] <= state[item]):
                    raise ValueError("strict chain start or inventory evidence changed")
            print("replay receipt", review["episode_id"], len(review["boundary_hashes"]),
                  "frame pairs", review["complete_chain_confirmed"])
        for review in rows(evidence / "manual_meal_reviews.jsonl"):
            if review["actual_meal_confirmed"] is not True:
                continue
            ep = episodes[review["episode_id"]]
            trace = read_json(repo_path(root, ep["replay"]))["trace"]
            step, item = review["eat_step"], review["meat"]
            pre, post = (boundary["state"] for boundary in trace[step:step + 2])
            if (trace[step + 1]["macro"] != "eat" or pre["hand"] != item
                    or not (post[item] < pre[item] and post["food"] > pre["food"])):
                raise ValueError("meal receipt disagrees with measured boundaries")
            print("measured meal", review["episode_id"], item, step, pre["food"], post["food"])
        support = Counter()
        previous_source, trace = None, None
        for w in windows.values():
            if previous_source != w["source"]:
                trace = read_json(repo_path(root, w["replay"]))
                previous_source = w["source"]
            a, b = w["start"], w["stop"]
            with np.load(repo_path(root, w["path"]), allow_pickle=False) as npz:
                validate_arrays(dict(npz), w["task"])
                if list(npz["labels"]) != [x["action"] for x in trace["actions"][a:b]]:
                    raise ValueError("candidate action alignment")
            for record in trace["actions"][a:b]:
                pair = record["skill_id"], record["phase_id"]
                if record["eligibility"] != "candidate" or record["setup"]:
                    raise ValueError("private or setup row")
                support[w["split"], pair] += 1
        if report_dir:
            with (report_dir / "support.csv").open("w", encoding="utf-8", newline="") as out:
                writer = csv.writer(out, lineterminator="\n")
                writer.writerow(("skill_id", "phase_id", "train_rows", "validation_rows", "dispatch", "verification"))
                for skill, phases in PHASES.items():
                    for phase in phases:
                        pair = skill, phase
                        writer.writerow((*pair, *(support[s, pair] for s in SIDES),
                                         "controller_only" if pair in CONTROL_ONLY else "closed",
                                         "verified_candidate_rows_not_admitted"))
    print("coverage diagnostic; release admission is checked by build and verify")


def write_json(path, data):
    path.write_bytes(canonical(data) + b"\n")


def write_lines(path, records):
    with path.open("wb") as out:
        for rec in records:
            out.write(canonical(rec) + b"\n")


def input_files(root, manifest_path, expected):
    m = read_json(manifest_path)
    if m["package_sha256"] != expected or digest(canonical(m["files"])) != expected:
        raise ValueError("wrong source manifest")
    index = {r["path"]: r for r in m["files"]}
    checked = {}

    def require(name, sha=None):
        path = repo_path(root, name)
        if name not in checked:
            entry = index[name]
            if path.stat().st_size != entry["size_bytes"] or file_sha(path) != entry["sha256"]:
                raise ValueError("source bytes changed: " + name)
            checked[name] = entry["sha256"]
        if sha is not None and checked[name] != sha:
            raise ValueError("source SHA does not match index: " + name)
        return path
    return require


def arrays_at(path):
    with np.load(path, allow_pickle=False) as npz:
        return {key: npz[key] for key in KEYS}


def legacy_replay(path):
    with np.load(path, allow_pickle=False) as npz:
        if "meta" in npz:
            return json.loads(str(npz["meta"]))["trace"], npz["frames"]
        return json.loads(str(npz["trace"])), np.concatenate([npz["pov"], npz["final_pov"][None]])


def runs_of(items):
    group = []
    for item in items:
        if group and item != group[-1] + 1:
            yield group
            group = []
        group.append(item)
    if group:
        yield group


def check_aligned(tr, data, frame_pov, trace):
    n = len(data["labels"])
    if len(trace) != n + 1 or not np.array_equal(data["pov"], frame_pov[:-1]):
        raise ValueError("pre/post frame alignment")
    if len(frame_pov) != n + 1 or trace[0]["macro"] != "reset":
        raise ValueError("invalid reset/final boundary")
    for i, label in enumerate(data["labels"]):
        if (MACROS[int(label)] != trace[i+1]["macro"]
                or int(trace[i+1]["ticks"]) <= int(trace[i]["ticks"])):
            raise ValueError(f"unaligned action {tr['trajectory_id']}:{i}")


def training_pairs(annotations, sides, trajectories):
    tally = defaultdict(lambda: {side: [0, set()] for side in SIDES})
    for path, entries in annotations.items():
        side = sides[path]
        for row in entries:
            counter = tally[row["skill_id"], row["phase_id"]][side]
            counter[0] += 1
            counter[1].add(trajectories[row["trajectory_id"]]["seed"])
    return [dict(skill_id=skill, phase_id=phase,
                 **{side+"_rows": sides_i[side][0] for side in SIDES},
                 **{side+"_worlds": len(sides_i[side][1]) for side in SIDES})
            for (skill, phase), sides_i in sorted(tally.items())]


def import_review(path):
    decisions = {}
    for review in rows(path):
        key = (review["source"], review["start"])
        if (key in decisions or review["stop"] != review["start"]+1
                or review["decision"] not in ("admit", "uncertain", "diagnostic")):
            raise ValueError("invalid manual review")
        decisions[key] = review
    return decisions


def reviewed(review, pov, label, original):
    if review is None:
        return False
    if (review["original_tag"] != original or review["macro"] != MACROS[int(label)]
            or review["pov_sha256"] != digest(pov.tobytes())):
        raise ValueError("review does not match original observation/action")
    return review["decision"] == "admit"


def build(legacy, supplement, data=DATA, report=REPORT):
    legacy = legacy.resolve()
    supplement = supplement.resolve()
    new_root = supplement.parents[2]
    evidence = new_root / "evidence/agent2/phase0_v2_supplement"
    old = legacy / "runs/demo/phase0_v1"
    old_check = input_files(legacy, legacy/"evidence/agent2/phase0/package_manifest.json", V1_SHA256)
    new_check = input_files(new_root, supplement/"package_manifest.json", SUPPLEMENT_SHA)
    for check, root, folder, files in (
        (old_check, legacy, old, ("trajectories.jsonl", "windows.jsonl", "annotations.jsonl", "summary.json", "train.txt", "validation.txt")),
        (new_check, new_root, supplement, ("episodes.jsonl", "collection_plan.jsonl", "windows.jsonl", "train.txt", "validation.txt")),
        (new_check, new_root, evidence, ("manager_review.md", "hunt_attempts.jsonl", "events.jsonl",
                                       "hunt_coverage.csv", "meal_coverage.csv", "manual_chain_reviews.jsonl",
                                       "world_registry.json")),
    ):
        for name in files:
            check((folder/name).relative_to(root).as_posix())
    old_tr = {t["trajectory_id"]: t for t in rows(old/"trajectories.jsonl")}
    old_windows = defaultdict(list)
    old_labels = defaultdict(list)
    for w in rows(old/"windows.jsonl"):
        old_windows[w["trajectory_id"]].append(w)
    for a in rows(old/"annotations.jsonl"):
        old_labels[a["path"]].append(a)
    excluded = set(EVAL_SEEDS) | {int(k) for k in read_json(old/"summary.json")["excluded_worlds"]}
    allocation = {}
    for tid in old_windows:
        t = old_tr[tid]
        if t["seed"] in excluded or allocation.setdefault(t["seed"], t["split"]) != t["split"]:
            raise ValueError("legacy world leakage")
    new_episodes, new_windows = supplement_index(
        supplement, allocation, excluded | {int(k) for k in read_json(evidence/"world_registry.json")["reserved"]})
    columns = legacy_layout(legacy)
    overrides = import_review(report/"relabel_reviews.jsonl")
    checked_reviews = set()
    slices = data/"slices"
    slices.mkdir(exist_ok=True, parents=True)
    trajectories, annotations, windows, rejected = {}, {}, [], []
    meals = Counter()
    selections = defaultdict(list)
    counts = Counter()

    def record(tr, original, normalized, trace, actions, chosen, origin, proof):
        if not chosen:
            return
        tid = tr["trajectory_id"]
        trajectories[tid] = tr
        for group in runs_of(sorted(chosen)):
            start, stop = group[0], group[-1]+1
            target = slices / f"{tr['seed']}_{tr['source_sha256'][:12]}_{start}_{stop}.npz"
            path = target.relative_to(ROOT).as_posix()
            block = {key: normalized[key][start:stop] for key in KEYS}
            validate_arrays(block, tr["task"])
            np.savez_compressed(target, **block)
            windows.append(dict(path=path, sha256=file_sha(target), start=start, stop=stop,
                                trajectory_id=tid, split=tr["split"], schema_version=VERSION,
                                origin=origin, source_path=tr["source_path"],
                                source_package_sha256=tr["source_package_sha256"],
                                source_mask_sha256=digest(original["mask"][start:stop].tobytes()),
                                mask_method=proof))
            selections[tr["split"]].append(path)
            recs = []
            for row, i in enumerate(group):
                a = actions[i]
                pre, post = trace[i].get("state",trace[i]), trace[i+1].get("state",trace[i+1])
                macro = MACROS[block["labels"][row]]
                if a["skill_id"] == "food" and macro in ("equip_meat","eat"):
                    item = post.get("hand") if macro == "equip_meat" else pre.get("hand")
                    if item in MEAT_ITEMS:
                        meals[tr["split"],item,macro,"actions"] += 1
                        if (macro == "eat" and item in pre and item in post and
                                post[item] < pre[item] and post["food"] > pre["food"]):
                            meals[tr["split"],item,macro,"confirmed"] += 1
                recs.append(dict(schema_version=VERSION, path=path, row=row, step=i,
                                 world_id=tr["world_id"], trajectory_id=tid,
                                 tick_before=int(trace[i]["ticks"]), tick_after=int(trace[i+1]["ticks"]),
                                 expert_action=int(block["labels"][row]), skill_id=a["skill_id"],
                                 phase_id=a["phase_id"], progress=a.get("progress"), success=a.get("success"),
                                 failure=a.get("failure"), origin=origin, original_tag=a["original_tag"],
                                 evidence=[f"standard_before:{i}", f"measured_after:{i+1}"]))
            annotations[path] = recs
            counts[origin,tr["split"]] += len(group)

    def review_override(tr, i, raw, original):
        key = (tr["source_path"], i)
        if key in overrides:
            checked_reviews.add(key)
        return reviewed(overrides.get(key), raw["pov"][i], raw["labels"][i], original)

    for tid, group in old_windows.items():
        t = old_tr[tid]
        tr = dict(t, schema_version=VERSION, source_package_sha256=V1_SHA256,
                  source_commit=LEGACY_COMMIT, official_layout="phase0.v1")
        raw = arrays_at(old_check(t["source_path"], t["source_sha256"]))
        trace, frames = legacy_replay(old_check(t["replay_path"], t["replay_sha256"]))
        validate_arrays(raw, t["task"], columns)
        check_aligned(tr, raw, frames, trace)
        migrated, reasons = legacy_candidate(raw, t["task"], columns=columns,
                                             verified_sha256=V1_SHA256, front_states=trace[:-1])
        chosen, annotations_i, all_steps = set(), {}, set()
        for w in group:
            start, stop = w["start"], w["stop"]
            original = arrays_at(old_check(w["path"], w["sha256"]))
            if (w["split"] != t["split"] or all_steps.intersection(range(start, stop))
                    or not all(np.array_equal(original[k], raw[k][start:stop]) for k in KEYS)):
                raise ValueError("legacy slice differs from source")
            all_steps.update(range(start, stop))
            aa = old_labels[w["path"]]
            if len(aa) != stop-start:
                raise ValueError("legacy sidecar length")
            for i, a in enumerate(aa, start):
                if (a["step"] != i or a["row"] != i-start or a["world_id"] != t["world_id"]
                        or a["trajectory_id"] != tid or a["expert_action"] != raw["labels"][i]
                        or (a["tick_before"], a["tick_after"]) != (trace[i]["ticks"], trace[i+1]["ticks"])
                        or any(lo <= i < hi for lo, hi in t["setup_ranges"])):
                    raise ValueError("legacy row/index mismatch")
                reason = reasons[i]
                original_tag = "v1_admitted"
                manual = review_override(tr, i, raw, original_tag)
                macro = MACROS[raw["labels"][i]]
                if not reason.startswith("legacy_"):
                    pass
                elif a["skill_id"] == "hunting" and not manual:
                    reason = "hunting_needs_individual_pre_pov_review"
                elif macro in RECIPE_CHANGE and (a["skill_id"], a["phase_id"]) != (
                        "shelter", "dig" if macro == "dig_down" else "seal"):
                    reason = "legacy_macro_intent_unproven"
                else:
                    chosen.add(i)
                    annotations_i[i] = dict(a, original_tag=original_tag)
                if i not in chosen:
                    rejected.append(dict(source=t["source_path"], step=i, split=t["split"], reason=reason))
        record(tr, raw, migrated, trace, annotations_i, chosen, "v1_migrated",
               "original_and_compatible_v2_intersection")

    native_windows = defaultdict(list)
    for w in new_windows.values():
        native_windows[w["episode_id"]].append(w)
    for eid, e in new_episodes.items():
        source, replay = e["source"], e["replay"]
        if not source:
            continue
        p = new_check(replay)
        meta = read_json(p)
        trace, actions = meta["trace"], meta["actions"]
        raw = arrays_at(new_check(source, e["source_sha256"]))
        boundary_name = (p.parent/"boundaries.npz").relative_to(new_root).as_posix()
        boundary_path = new_check(boundary_name)
        with np.load(boundary_path, allow_pickle=False) as npz:
            boundaries = {key: npz[key] for key in ("pov", "vec", "mask")}
        tid = f'{e["world_id"]}/{e["task"]}/{e["source_sha256"]}'
        tr = dict(schema_version=VERSION, trajectory_id=tid, world_id=e["world_id"],
                  seed=e["seed"], task=e["task"], split=e["split"], source_path=source,
                  source_sha256=e["source_sha256"], replay_path=replay, replay_sha256=file_sha(p),
                  source_decisions=len(actions), setup_ranges=[[i,i+1] for i,a in enumerate(actions) if a["setup"]],
                  source_package_sha256=SUPPLEMENT_SHA, source_commit=SUPPLEMENT_COMMIT,
                  boundary_source=boundary_name, boundary_sha256=file_sha(boundary_path),
                  collector_revision=e["recorder_commit"], teacher_sha256=e["teacher_source_sha256"],
                  official_layout="phase0.v2")
        validate_arrays(raw, e["task"])
        check_aligned(tr, raw, boundaries["pov"], trace)
        if (len(actions) != len(raw["labels"]) or len(actions) != e["completed_actions"]
                or meta["world_id"] != e["world_id"]
                or any(not np.array_equal(raw[k], boundaries[k][:-1]) for k in ("vec", "mask"))):
            raise ValueError("native trace length or front boundary mismatch")
        native = set()
        for w in native_windows[eid]:
            a,b = w["start"], w["stop"]
            exact = arrays_at(new_check(w["path"], w["sha256"]))
            if not all(np.array_equal(exact[k], raw[k][a:b]) for k in KEYS):
                raise ValueError("native candidate slice mismatches original")
            native.update(range(a,b))
        chosen, annotations_i = set(), {}
        for i, a in enumerate(actions):
            override = review_override(tr, i, raw, a["eligibility"])
            if (a["step"] != i or a["action"] != raw["labels"][i]
                    or (a["tick_before"], a["tick_after"]) != (trace[i]["ticks"], trace[i+1]["ticks"])):
                raise ValueError("native row/index alignment")
            if ((i in native and a["eligibility"] == "candidate") or override) and not a["setup"]:
                st = trace[i]["state"]
                if (not np.array_equal(action_mask(st), raw["mask"][i])
                        or not np.array_equal(vectorize(st,TASK_INDEX[e["task"]]),raw["vec"][i])):
                    raise ValueError("native mask or feature recomputation mismatch")
                chosen.add(i)
                annotations_i[i] = dict(a, original_tag=a["eligibility"])
            else:
                review = overrides.get((source,i))
                rejected.append(dict(source=source, step=i, split=e["split"],
                                     original_tag=a["eligibility"],
                                     reason=review["reason"] if review else a["eligibility"],
                                     decision=review["decision"] if review else "not_admitted"))
        record(tr, raw, raw, trace, annotations_i, chosen, "v2_native", "official_front_mask")
    if checked_reviews != set(overrides):
        raise ValueError(f"review fell outside checked source: {set(overrides)-checked_reviews}")
    for side in SIDES:
        if not selections[side]:
            raise ValueError("empty qualifying split: " + side)
        (data/(side+".txt")).write_bytes(("".join(p+"\n" for p in selections[side])).encode())
        print(side, len(selections[side]), sum(len(annotations[p]) for p in selections[side]),
              len({trajectories[w["trajectory_id"]]["seed"] for w in windows if w["split"]==side}))
    write_json(data/"schema.json", schema())
    write_json(data/"exclusions.json", {"seeds":sorted(excluded)})
    write_json(data/"source_receipt.json", dict(
        schema_version=VERSION, status="ready_with_gaps", task_plan_commit=PLAN,
        sources=[dict(commit=LEGACY_COMMIT, package_sha256=V1_SHA256),
                 dict(commit=SUPPLEMENT_COMMIT, payload_commit="5c4c88e389e727dff3a599258a6d3ed7d6f6c539",
                      package_sha256=SUPPLEMENT_SHA)],
        reverse_review="agent2 reviewed ae1911d; old hunting clock and meat compatibility objections recorded",
        online_hunting=False, training_updates=0, real_starts=0))
    write_lines(data/"trajectories.jsonl", trajectories.values())
    write_lines(data/"windows.jsonl", windows)
    write_lines(data/"annotations.jsonl", (a for group in annotations.values() for a in group))
    write_lines(data/"exclusions_rows.jsonl", rejected)
    write_lines(data/"relabels.jsonl", overrides.values())
    pairs = training_pairs(annotations, {w["path"]:w["split"] for w in windows}, trajectories)
    routes = dict(schema_version=VERSION, status="ready_with_gaps", training_pairs=pairs,
                  bc_pairs=[], hunt_windows=[],
                  reason="Frozen offline rows; no online route has production validation at this gate.")
    write_json(report/"dispatch.json", routes)
    with (evidence/"meal_coverage.csv").open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        csv_rows(report/"meal_coverage.csv", (*reader.fieldnames,"admitted_equip","admitted_eat","verified_admitted_meal"),
                 ((*r.values(),meals[r["split"],r["meat"],"equip_meat","actions"],
                    meals[r["split"],r["meat"],"eat","actions"],
                    meals[r["split"],r["meat"],"eat","confirmed"]) for r in reader))
    # Original fact-chain table and new, separately scoped local-action table.
    (report/"hunt_coverage.csv").write_bytes((evidence/"hunt_coverage.csv").read_bytes().replace(b"\r\n",b"\n"))
    write_coverage(report, evidence, supplement, new_episodes, annotations, trajectories, pairs)
    members = [data/name for name in ("schema.json","exclusions.json","source_receipt.json","trajectories.jsonl","windows.jsonl",
                                      "annotations.jsonl","train.txt","validation.txt","exclusions_rows.jsonl","relabels.jsonl")]
    members.extend(ROOT/w["path"] for w in windows)
    members.extend(report/name for name in ("dispatch.json","config.json","support.csv","hunt_coverage.csv",
                                            "meal_coverage.csv","hunt_ticks.csv","local_coverage.csv","relabel_reviews.jsonl"))
    items = sorted((dict(path=p.relative_to(ROOT).as_posix(), size_bytes=p.stat().st_size,
                         sha256=file_sha(p)) for p in members), key=lambda item:item["path"])
    package = dict(schema_version=VERSION, status="ready_with_gaps", task_plan_commit=PLAN,
                   package_sha256=digest(canonical(items)), files=items,
                   dispatch_sha256=file_sha(report/"dispatch.json"),
                   source_sha256=[V1_SHA256,SUPPLEMENT_SHA])
    write_json(data/"package_manifest.json", package)
    print("source rows", dict(counts))
    print("package",package["package_sha256"],"dispatch",package["dispatch_sha256"])


def csv_rows(path, header, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(records)


def hunt_bin(tick, state, config=CONFIG):
    cycle = tick % config["day_ticks"]
    early_dark = (cycle >= config["dusk"]-config["dusk_light_lead"]
                  and state.get("sun", 1) <= config["sun_dusk"]
                  and state.get("sky", 0) > .5
                  and state.get("light", 15) < config["light_exposed"])
    if cycle >= config["night"]:
        return "night"
    if early_dark or cycle >= config["dusk"]:
        return "dusk"
    return "before_9000" if cycle < config["hunt_until"] else "cutoff_before_dusk"


def write_coverage(report, evidence, supplement, episodes, annotations, trajectories, pairs):
    lookup = {(r["skill_id"],r["phase_id"]):r for r in pairs}
    csv_rows(report/"support.csv",
             ("skill_id","phase_id","train_rows","validation_rows","train_worlds","validation_worlds","dispatch"),
             ((skill, phase, *(lookup.get((skill,phase),{}).get(side+suffix,0)
                               for suffix in ("_rows","_worlds") for side in SIDES),
               "controller_only" if (skill,phase) in CONTROL_ONLY else "closed")
              for skill, stages in PHASES.items() for phase in stages))
    events = defaultdict(list)
    for event in rows(evidence/"events.jsonl"):
        if event["event"] in ("confirmed_hit", "pickup", "actual_meal"):
            events[event["episode_id"]].append(event)
    report_counts = defaultdict(lambda:[0,set()])
    attempts = defaultdict(list)
    for a in rows(evidence/"hunt_attempts.jsonl"):
        attempts[a["episode_id"]].append(a)
    covered = defaultdict(lambda:[0,0,set()])
    chains = defaultdict(lambda:[0,0,set()])
    for a in rows(evidence/"manual_chain_reviews.jsonl"):
        e = episodes[a["episode_id"]]
        recovered = (a["episode_id"] in ("005_720104", "008_720107")
                     and a.get("interruption") is not None)
        key = (e["split"],e["task"],"low_food_survive_day",
               "interrupted_recovery_fact" if recovered else "reviewed_uninterrupted")
        result = chains[key]
        result[0] += 1
        if recovered or a["complete_chain_confirmed"]:
            result[1] += 1
            result[2].add(e["seed"])
    for eid, attempts_i in attempts.items():
        e = episodes[eid]
        meta = read_json(repo_path(supplement.parents[2],e["replay"]))
        trace = meta["trace"]
        for a in attempts_i:
            context = "low_food_survive_day" if a["low_food_survive_day"] else "other"
            state = trace[a["start"]]["state"]
            if trace[a["start"]]["ticks"] != a["trigger_tick"]:
                raise ValueError("hunt trigger is not the original pre-state")
            fact = [x for x in events[eid] if a["start"]<=x["step"]<a["stop"]]
            names = [("trigger",a["trigger_tick"],a["start"])]
            phase_starts = {}
            for i in range(a["start"],a["stop"]):
                action = meta["actions"][i]
                if action["skill_id"] == "hunting":
                    phase_starts.setdefault(action["phase_id"],i)
            names.extend(("phase_start_"+phase,trace[i]["ticks"],i) for phase,i in phase_starts.items())
            names.extend((x["event"],x["tick_before"],x["step"]) for x in fact
                         if x["event"] in ("confirmed_hit","pickup"))
            for kind,tick,step in names:
                k = (e["split"],context,kind,hunt_bin(tick,trace[step]["state"]))
                counter=report_counts[k]
                counter[0]+=1
                counter[1].add(e["seed"])
    for a_group in annotations.values():
        for a in a_group:
            if a["skill_id"] != "hunting":
                continue
            tr=trajectories[a["trajectory_id"]]
            eid=Path(tr["source_path"]).parent.name
            step=a["step"]
            eligible = any(r["low_food_survive_day"] and r["start"]<=step<r["stop"]
                           for r in attempts[eid])
            context = "low_food_survive_day" if eligible else "other_or_v1"
            hits = {"strike":"confirmed_hit","pickup":"pickup"}.get(a["phase_id"])
            counter=covered[tr["split"],tr["task"],context,a["phase_id"]]
            counter[0]+=1
            counter[1]+=bool(hits and any(e["step"]==step and e["event"]==hits for e in events[eid]))
            counter[2].add(tr["seed"])
    csv_rows(report/"hunt_ticks.csv",("split","context","event","bin","count","worlds"),
             ((*k,n,len(worlds)) for k,(n,worlds) in sorted(report_counts.items())))
    csv_rows(report/"local_coverage.csv",
             ("split","task","context","phase_or_chain","opportunities","confirmed_successes","worlds"),
             ((*k,n,h,len(worlds)) for k,(n,h,worlds) in sorted({**covered,**chains}.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("schema")
    legacy = sub.add_parser("legacy")
    legacy.add_argument("--legacy", required=True, type=Path)
    audit = sub.add_parser("audit")
    audit.add_argument("--legacy", required=True, type=Path)
    audit.add_argument("--supplement", required=True, type=Path)
    audit.add_argument("--metadata-only", action="store_true")
    audit.add_argument("--report-dir", type=Path)
    audit.add_argument("--candidate-root", type=Path)
    builder = sub.add_parser("build")
    builder.add_argument("--legacy", required=True, type=Path)
    builder.add_argument("--supplement", required=True, type=Path)
    verify = sub.add_parser("verify")
    verify.add_argument("--data", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "schema":
        print(json.dumps(schema(), indent=2, ensure_ascii=False))
    elif args.command == "verify":
        verify_output(args.data)
    elif args.command == "build":
        build(args.legacy, args.supplement)
    else:
        allocation, excluded = audit_legacy(args.legacy.resolve())
        if args.command == "audit":
            package = args.supplement.resolve()
            if not (package / "episodes.jsonl").is_file():
                parser.exit(1, "blocked: Agent 2 supplement manifest not present\n")
            joint_audit(package, allocation, excluded, metadata_only=args.metadata_only,
                        report_dir=args.report_dir, candidate_root=args.candidate_root)


if __name__ == "__main__":
    main()
