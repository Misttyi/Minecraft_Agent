"""Filter, deduplicate and aggregate collected DAgger intervention records."""

from __future__ import annotations

import gzip
import hashlib
import json
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from mc_rl.macros import MACROS, MACRO_INDEX
from mc_rl.phase2_dagger.conditions import EXECUTED_NO_PROGRESS, verify_progress
from mc_rl.phase2_dagger.constants import AGENT2_DIR, PRIMARY_CONDITION, ROOT, TRAIN_CONDITIONS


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


def reclassify_unverified(records, now=None):
    """Re-apply the improved progress verifier to legacy executed rows.

    The original judgment, the reason it was re-checked and a timestamp are all
    kept on the record so no sample's eligibility silently changes.
    """
    now = now or datetime.now(timezone.utc).isoformat()
    for row in records:
        if row.get("executed_source") != "expert" or row.get("origin") == "student_rollin":
            continue
        if row.get("failure_reason") not in (EXECUTED_NO_PROGRESS, "outcome_unverified"):
            continue
        if "state_after" not in row:
            continue
        if row.get("nearest_log_before") is not None and row.get("priv_after"):
            success, _ = verify_progress(row.get("actual_condition"), row,
                                         row["state_after"], row["priv_after"])
        else:
            # Legacy worlds collected before nearest_log_before was persisted:
            # only turn/look corrections with a yaw/pitch move in the validated
            # direction are re-checked; movement stays unverified.
            success = _legacy_direction_ok(row)
        if success:
            row["first_pass_eligibility"] = row.get(
                "first_pass_eligibility", row.get("eligibility"))
            row["reclassified_from"] = row.get("eligibility")
            row["reclassify_reason"] = row.get("failure_reason")
            row["reclassified_at"] = now
            row["eligibility"] = "eligible"
            row["success"] = True
            row["failure_reason"] = None
    return records


def _legacy_direction_ok(row):
    name = row.get("executed_action_name") or MACROS[int(row["executed_action"])]
    before = row.get("state_before") or {}
    after = row.get("state_after") or {}
    dyaw = (after.get("yaw") - before.get("yaw")
            if after.get("yaw") is not None and before.get("yaw") is not None
            else None)
    dpitch = (after.get("pitch") - before.get("pitch")
              if after.get("pitch") is not None and before.get("pitch") is not None
              else None)
    if name == "turn_right" and dyaw is not None and dyaw > 5:
        return True
    if name == "turn_right_big" and dyaw is not None and dyaw > 20:
        return True
    if name == "turn_left" and dyaw is not None and dyaw < -5:
        return True
    if name == "turn_left_big" and dyaw is not None and dyaw < -20:
        return True
    if name == "look_up" and dpitch is not None and dpitch < -5:
        return True
    if name == "look_down" and dpitch is not None and dpitch > 5:
        return True
    if name == "look_level" and dpitch is not None:
        return True
    return False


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
        if row.get("actual_condition") not in TRAIN_CONDITIONS:
            reasons["condition_out_of_scope"] += 1
            continue
        if not row.get("success"):
            reasons[EXECUTED_NO_PROGRESS] += 1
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
        label = row.get("executed_action")
        if (label is None or not 0 <= label < len(MACROS) or label == row.get("student_action")
                or not row["course_mask"][label] or not row["effective_mask"][label]):
            reasons["illegal_label"] += 1
            continue
        out.append(row)
    return out, reasons


def apply_pov_review(records, review):
    """Admit individually reviewed original inputs and the exact executed label."""
    for row in records:
        if row.get("eligibility") != "pending_pov_review":
            continue
        check = review.get(row["row_id"], {})
        if check.get("accepted") is not True or not check.get("reason", "").strip():
            continue
        pre = hashlib.sha256(row["pov"].tobytes() + row["vec"].tobytes()).hexdigest()
        if (check.get("pre_sha256") == pre == row["pre_sha256"]
                and check.get("action") == row["executed_action_name"]):
            row.update(eligibility="eligible", pov_review=check)


def review_agent2_rows(condition_ids):
    """Validate the four published archives and admit the reviewed natural row only."""
    followup = AGENT2_DIR / "phase2_expert_followup/targeted_data"
    controlled = AGENT2_DIR / "phase2_completion/targeted_data"
    natural = json.loads((followup / "manifest.json").read_text(encoding="utf-8"))
    fixtures = json.loads((controlled / "manifest.json").read_text(encoding="utf-8"))
    jobs = [(natural["eligible_rows"][0], followup / natural["dataset_file"],
             natural["dataset_sha256"], "agent2_natural",
             "Reviewed visible trunk and same-target yaw improvement.")]
    for item in fixtures["rows"]:
        reason = ("First side turn lacks independent single-action pickup validation."
                  if item["capability"] == "pickup" else "First-action escape route is uncertified.")
        jobs.append((item, controlled / item["dataset"], item["dataset_sha256"],
                     "agent2_controlled", reason))
    reports, admitted = [], []
    for item, path, expected_sha, origin, reason in jobs:
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected_sha:
            raise ValueError("Agent 2 dataset hash mismatch: " + str(path))
        with np.load(path, allow_pickle=False) as arrays:
            pov, vec, mask = (arrays[key][0] for key in ("pov", "vec", "mask"))
            label, cid, student = (int(arrays[key][0]) for key in ("action", "condition_id",
                                                                 "student_action"))
        source = path.relative_to(ROOT).as_posix()
        pre = hashlib.sha256(pov.tobytes() + vec.tobytes()).hexdigest()
        if (pov.shape != (64, 64, 3) or pov.dtype != np.uint8
                or vec.shape != (67,) or vec.dtype != np.float32 or not np.isfinite(vec).all()
                or mask.shape != (33,) or mask.dtype != bool or pre != item["pre_sha256"]
                or cid != item["condition_id"] or cid != condition_ids[item["condition"]]
                or label != MACRO_INDEX[item["action"]]
                or student != MACRO_INDEX[item["original_student_action"]]
                or student == label or not mask[label]):
            raise ValueError("Agent 2 student boundary mismatch: " + item["id"])
        accept = origin == "agent2_natural"
        reports.append(dict(row_id=item["id"], origin=origin, accepted=accept,
                            reason=reason, source=source, pre_sha256=pre))
        if accept:
            progress = item["progress"]
            admitted.append(dict(row_id=item["id"], origin=origin, rollin="agent2_natural",
                                 seed=item["seed"], world_id=str(item["seed"]),
                                 tick_before=item["tick"], tick_after=item["tick"] + progress["macro_ticks"],
                                 actual_condition=item["condition"], correction_kind="log_block",
                                 student_action=student, executed_action=label, executed_source="expert",
                                 source_file=source, pre_sha256=pre, eligibility="eligible", success=True,
                                 pov=pov, vec=vec, course_mask=mask, effective_mask=mask,
                                 pov_review=dict(reason=item["visual_review"], accepted=True)))
    return admitted, reports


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
            origin=row.get("origin"), correction_kind=row.get("correction_kind"),
            pov_review=row.get("pov_review"),
            source_row=row.get("step"),
            row_id=row["row_id"],
            world_id=row["world_id"],
            skill=row.get("requested_skill"),
            phase=row.get("requested_phase"),
            actual_condition=row.get("actual_condition"),
            executed_action=MACROS[row["executed_action"]],
            rollin=row.get("rollin"),
            first_pass_eligibility=row.get("first_pass_eligibility",
                                          row.get("eligibility")),
            reclassified_from=row.get("reclassified_from"),
            reclassify_reason=row.get("reclassify_reason"),
            reclassified_at=row.get("reclassified_at"),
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
