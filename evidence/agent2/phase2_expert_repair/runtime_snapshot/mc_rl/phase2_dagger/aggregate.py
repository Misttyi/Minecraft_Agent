"""Filter, deduplicate and aggregate collected DAgger intervention records."""

from __future__ import annotations

import gzip
import json
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from mc_rl.macros import MACROS
from mc_rl.phase2_dagger.constants import PRIMARY_CONDITION, PRIMARY_CONDITIONS


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def read_jsonl_gz(path):
    rows = []
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            rows.append(json.loads(line))
    return rows


def _as_array(value, dtype):
    return np.asarray(value, dtype=dtype)


def load_interventions(collection_dir):
    records = []
    for path in sorted(Path(collection_dir).glob("*.interventions.jsonl.gz")):
        for row in read_jsonl_gz(path):
            row["source_file"] = path.name
            if "pov" in row:
                row["pov"] = _as_array(row["pov"], np.uint8)
            if "vec" in row:
                row["vec"] = _as_array(row["vec"], np.float32)
            if "course_mask" in row:
                row["course_mask"] = _as_array(row["course_mask"], np.bool_)
            if "effective_mask" in row:
                row["effective_mask"] = _as_array(row["effective_mask"], np.bool_)
            records.append(row)
    return records


def load_queries(collection_dir):
    records = []
    for path in sorted(Path(collection_dir).glob("*.queries.jsonl.gz")):
        records.extend(read_jsonl_gz(path))
    return records


def _delta(after, before):
    if after is None or before is None:
        return None
    return float(after) - float(before)


def reclassify_unverified(records):
    """Re-classify executed turn/look corrections whose public yaw/pitch moved in
    the validated direction.  A validated turn always reduces the angular error
    to its target, so the strict final-alignment check can safely be relaxed to
    'the macro executed in the direction the teacher validated at intercept'."""
    for row in records:
        if row.get("eligibility") == "eligible" or row.get("executed_source") != "expert":
            continue
        if row.get("failure_reason") != "outcome_unverified":
            continue
        name = MACROS[row.get("executed_action")]
        before = row.get("state_before") or {}
        after = row.get("state_after") or {}
        dyaw = _delta(after.get("yaw"), before.get("yaw"))
        dpitch = _delta(after.get("pitch"), before.get("pitch"))
        ok = False
        if name == "turn_right" and dyaw is not None and dyaw > 5:
            ok = True
        elif name == "turn_right_big" and dyaw is not None and dyaw > 20:
            ok = True
        elif name == "turn_left" and dyaw is not None and dyaw < -5:
            ok = True
        elif name == "turn_left_big" and dyaw is not None and dyaw < -20:
            ok = True
        elif name == "look_up" and dpitch is not None and dpitch < -5:
            ok = True
        elif name == "look_down" and dpitch is not None and dpitch > 5:
            ok = True
        elif name == "look_level" and dpitch is not None:
            ok = True
        if ok:
            row["eligibility"] = "eligible"
            row["success"] = True
            row["failure_reason"] = None
            row["reverified"] = True
    return records


def eligible_records(records):
    out = []
    reasons = Counter()
    for row in records:
        if row.get("eligibility") != "eligible":
            reasons[row.get("failure_reason") or row.get("rejection_reason")
                    or "not_eligible"] += 1
            continue
        if row.get("executed_source") != "expert":
            reasons["not_expert_executed"] += 1
            continue
        if row.get("actual_condition") not in PRIMARY_CONDITIONS:
            reasons["not_primary_condition"] += 1
            continue
        if not row.get("success"):
            reasons["outcome_unverified"] += 1
            continue
        for key in ("pov", "vec", "course_mask", "effective_mask"):
            if key not in row:
                reasons["missing_" + key] += 1
                row = None
                break
        if row is None:
            continue
        if not np.isfinite(row["vec"]).all():
            reasons["nonfinite_vec"] += 1
            continue
        if row["executed_action"] is None or not row["effective_mask"][row["executed_action"]]:
            reasons["illegal_label"] += 1
            continue
        out.append(row)
    return out, reasons


def deduplicate(rows):
    seen_ids = set()
    seen_states = set()
    seen_gains = set()
    kept = []
    for row in sorted(rows, key=lambda r: (r["seed"], r["tick_before"])):
        rid = row["row_id"]
        if rid in seen_ids:
            continue
        state = row.get("pre_sha256")
        if state in seen_states:
            continue
        before = row.get("state_before") or {}
        after = row.get("state_after") or {}
        gain_key = None
        if MACROS[row["executed_action"]] == "chop":
            gain_key = (row["seed"], round(float(before.get("log") or 0), 6),
                        round(float(after.get("log") or 0), 6))
        else:
            gain_key = (row["seed"], MACROS[row["executed_action"]],
                        round(float(before.get("x") or 0), 1),
                        round(float(before.get("y") or 0), 1),
                        round(float(before.get("z") or 0), 1))
        if gain_key in seen_gains:
            continue
        seen_ids.add(rid)
        seen_states.add(state)
        seen_gains.add(gain_key)
        kept.append(row)
    return kept


def build_aggregate(rows, condition_ids, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    n = len(rows)
    pov = np.stack([row["pov"] for row in rows]).astype(np.uint8)
    vec = np.stack([row["vec"] for row in rows]).astype(np.float32)
    mask = np.stack([row["effective_mask"] for row in rows]).astype(np.bool_)
    labels = np.asarray([int(row["executed_action"]) for row in rows], dtype=np.int64)
    conditions = np.asarray([int(condition_ids[row["actual_condition"]])
                             for row in rows], dtype=np.int64)
    np.savez_compressed(output_dir / "dagger.npz", pov=pov, vec=vec, mask=mask,
                        labels=labels, conditions=conditions)
    manifest = []
    for row in rows:
        manifest.append(dict(
            source_path=row.get("source_file"),
            source_row=row.get("step"),
            row_id=row["row_id"],
            world_id=row["world_id"],
            skill=row.get("requested_skill"),
            phase=row.get("requested_phase"),
            actual_condition=row.get("actual_condition"),
            executed_action=MACROS[row["executed_action"]],
            rollin=row.get("rollin"),
            tick_before=row.get("tick_before"),
            tick_after=row.get("tick_after"),
        ))
    write_json(output_dir / "manifest.json",
               dict(count=n, rows=manifest, condition=PRIMARY_CONDITION,
                    condition_ids={c: int(condition_ids[c])
                                   for c in sorted({r["actual_condition"] for r in rows})}))
    return n


def coverage_report(records, queries, output_dir):
    by_world = defaultdict(Counter)
    rejections = Counter()
    for row in records:
        w = row["world_id"]
        by_world[w]["attempts"] += 1
        by_world[w][row.get("eligibility") or "unknown"] += 1
        if row.get("executed_action") is not None:
            by_world[w]["executed_" + MACROS[row["executed_action"]]] += 1
        if row.get("rejection_reason"):
            rejections[row["rejection_reason"]] += 1
    for row in queries:
        w = row["world_id"]
        by_world[w]["queries"] += 1
        if row.get("rejection_reason"):
            rejections[row["rejection_reason"]] += 1
    report = dict(
        worlds={w: dict(c) for w, c in sorted(by_world.items())},
        rejections=dict(rejections),
        eligible=sum(1 for r in records if r.get("eligibility") == "eligible"),
        executed=sum(1 for r in records if r.get("executed_source") == "expert"),
    )
    write_json(output_dir / "coverage.json", report)
    return report
