"""Per-condition expert validation and training-condition partitioning.

The first DAgger run collapsed every non-primary rejection into
``expert_unsupported``, which mixed four genuinely different situations:

* the expert cannot act on this state/condition (true ``expert_unsupported``);
* the student already chose the same macro (``no_disagreement``);
* the expert action is illegal under the effective mask (``mask_illegal``);
* the expert action is legal but inconsistent with the condition's goal or
  the visible target direction (``condition_mismatch``);
* the condition is not part of this collection round (``condition_out_of_scope``);
* no privileged observation is available to verify anything
  (``public_evidence_missing``).

Executed-but-unverified corrections use ``executed_no_progress`` and are never
eligible, keeping the verification bar unchanged.

The second half of this module defines the *training condition partition* so
that ``goal:gathering`` locate/approach corrections are no longer mixed into
the same frozen condition bucket as ``chop`` harvesting.
"""

from __future__ import annotations

import math

from mc_rl.macros import MACROS, MACRO_INDEX

# ---------------------------------------------------------------- taxonomy
NO_DISAGREEMENT = "no_disagreement"
MASK_ILLEGAL = "mask_illegal"
EXPERT_UNSUPPORTED = "expert_unsupported"
CONDITION_MISMATCH = "condition_mismatch"
PUBLIC_EVIDENCE_MISSING = "public_evidence_missing"
CONDITION_OUT_OF_SCOPE = "condition_out_of_scope"
EXECUTED_NO_PROGRESS = "executed_no_progress"

GATHERING_ACTIONS = frozenset({
    "forward", "forward_jump", "turn_left", "turn_right", "turn_left_big",
    "turn_right_big", "look_up", "look_down", "look_level", "chop",
})
NAVIGATION_ACTIONS = frozenset({
    "forward", "forward_jump", "sprint_jump", "turn_left", "turn_right",
    "turn_left_big", "turn_right_big", "look_up", "look_down", "look_level",
})
SHELTER_ACTIONS = frozenset({
    "look_down", "forward", "forward_jump", "turn_left", "turn_right",
    "turn_left_big", "turn_right_big", "look_level", "dig_down", "seal_above",
})
RECOVERY_ACTIONS = frozenset({
    "forward_jump", "forward", "turn_left", "turn_right", "turn_left_big",
    "turn_right_big", "look_level",
})

# Conditions the collector will query and validate this round.
SUPPORTED_CONDITIONS = frozenset({
    "goal:gathering", "gathering/harvest", "gathering/pickup",
    "goal:navigation", "goal:shelter", "recovery/restore_air", "recovery/unstick",
})

# combat/retreat is kept out of scope until Agent 2 confirms whether its hidden
# hostile-position signals are learnable from the student's POV/vec.
OUT_OF_SCOPE_CONDITIONS = frozenset({"combat/retreat"})

EYE = 1.62


def _wrap(angle):
    return (angle + 180.0) % 360.0 - 180.0


def _target_angles(state, point):
    # point is relative to the player (as produced by privileged.extract).
    dx, dy, dz = point
    yaw = math.degrees(math.atan2(-dx, dz))
    horiz = math.hypot(dx, dz)
    pitch = math.degrees(math.atan2(EYE - dy, max(horiz, 1e-3)))
    return yaw, pitch, horiz


def nearest_log(state, priv):
    if not priv:
        return None
    points = priv.get("logs") or []
    reachable = [p for p in points if -0.5 <= p[1] <= 3.6]
    if not reachable:
        return None
    return min(reachable, key=lambda p: math.hypot(p[0], p[2])
               + 0.6 * abs(p[1] - 1.0))


def _ray_on_block(priv, kinds=("log", "leaves"), reach=4.0):
    ray = (priv or {}).get("ray") or {}
    return (ray.get("hit") == "block" and ray.get("type") in kinds
            and ray.get("distance", 1e9) <= reach)


# ---------------------------------------------------------------- validation
def validate_expert(condition, state, priv, expert_name, intent, requested_phase,
                    student_idx, course_mask, effective_mask):
    """Return (ok, reason) for an expert correction candidate.

    The mask and no-disagreement checks run first because they do not depend on
    privileged observations and were previously indistinguishable from a real
    unsupported condition.
    """
    if expert_name not in MACRO_INDEX:
        return False, EXPERT_UNSUPPORTED
    expert_idx = MACRO_INDEX[expert_name]
    if not course_mask[expert_idx] or not effective_mask[expert_idx]:
        return False, MASK_ILLEGAL
    if student_idx == expert_idx:
        return False, NO_DISAGREEMENT
    if condition in OUT_OF_SCOPE_CONDITIONS:
        return False, CONDITION_OUT_OF_SCOPE
    if priv is None:
        return False, PUBLIC_EVIDENCE_MISSING
    if condition not in SUPPORTED_CONDITIONS:
        return False, CONDITION_OUT_OF_SCOPE

    if condition in ("goal:gathering", "gathering/harvest", "gathering/pickup"):
        return _validate_gathering_family(condition, state, priv, expert_name)
    if condition == "goal:navigation":
        return _validate_navigation(state, priv, expert_name)
    if condition == "goal:shelter":
        return _validate_shelter(state, priv, expert_name)
    if condition in ("recovery/restore_air", "recovery/unstick"):
        return _validate_recovery(condition, state, priv, expert_name)
    return False, CONDITION_OUT_OF_SCOPE


def _validate_gathering_family(condition, state, priv, expert_name):
    if condition == "gathering/harvest":
        if expert_name != "chop":
            return False, CONDITION_MISMATCH
        if _ray_on_block(priv) or nearest_log(state, priv) is not None:
            return True, None
        return False, EXPERT_UNSUPPORTED
    if condition == "gathering/pickup":
        # Wood drops are not exposed by privileged.summarize_privileged
        # (nearest_drop only covers meat). The expert therefore cannot reliably
        # target a dropped log from the current observation.
        return False, EXPERT_UNSUPPORTED
    # goal:gathering locate/approach
    if expert_name not in GATHERING_ACTIONS:
        return False, CONDITION_MISMATCH
    nearest = nearest_log(state, priv)
    if nearest is None:
        return False, EXPERT_UNSUPPORTED
    yaw, pitch, horiz = _target_angles(state, nearest)
    dyaw = _wrap(yaw - state["yaw"])
    dpitch = pitch - state["pitch"]
    if expert_name == "chop":
        return (_ray_on_block(priv) or horiz <= 2.4), CONDITION_MISMATCH
    if expert_name in ("turn_left", "turn_left_big"):
        return dyaw < -5, CONDITION_MISMATCH
    if expert_name in ("turn_right", "turn_right_big"):
        return dyaw > 5, CONDITION_MISMATCH
    if expert_name == "look_up":
        return dpitch > 5, CONDITION_MISMATCH
    if expert_name == "look_down":
        return dpitch < -5, CONDITION_MISMATCH
    if expert_name == "look_level":
        return abs(state["pitch"]) > 25, CONDITION_MISMATCH
    if expert_name in ("forward", "forward_jump"):
        return horiz > 2.4 and abs(dyaw) < 45, CONDITION_MISMATCH
    return False, CONDITION_MISMATCH


def _validate_navigation(state, priv, expert_name):
    if expert_name not in NAVIGATION_ACTIONS:
        return False, CONDITION_MISMATCH
    # A verifiable navigation correction needs either a visible wood target
    # (approach) or a public stuck signal (unstick).  Anything else has no
    # target the student can see and is rejected as unsupported, not silently
    # accepted.
    nearest = nearest_log(state, priv)
    if nearest is not None:
        yaw, _, horiz = _target_angles(state, nearest)
        dyaw = _wrap(yaw - state["yaw"])
        if expert_name in ("turn_left", "turn_left_big"):
            return dyaw < -5, CONDITION_MISMATCH
        if expert_name in ("turn_right", "turn_right_big"):
            return dyaw > 5, CONDITION_MISMATCH
        if expert_name in ("forward", "forward_jump"):
            return horiz > 2.4 and abs(dyaw) < 45, CONDITION_MISMATCH
    if state.get("stuck", 0) >= 2:
        if expert_name in ("forward_jump", "turn_left_big", "turn_right_big",
                           "turn_left", "turn_right"):
            return True, None
    return False, PUBLIC_EVIDENCE_MISSING


def _validate_shelter(state, priv, expert_name):
    if expert_name not in SHELTER_ACTIONS:
        return False, CONDITION_MISMATCH
    # Site selection is only verifiable from public evidence at dusk; dig/seal
    # stay Manager rules and never reach this validator.
    if state.get("sun", 1.0) >= 0.5:
        return False, PUBLIC_EVIDENCE_MISSING
    if expert_name == "look_down":
        return True, None
    if expert_name in ("forward", "forward_jump", "turn_left", "turn_right",
                       "turn_left_big", "turn_right_big"):
        return state.get("stuck", 0) >= 2, CONDITION_MISMATCH
    return False, CONDITION_MISMATCH


def _validate_recovery(condition, state, priv, expert_name):
    if expert_name not in RECOVERY_ACTIONS:
        return False, CONDITION_MISMATCH
    if condition == "recovery/restore_air":
        if state.get("air", 300.0) >= 290:
            return False, PUBLIC_EVIDENCE_MISSING
    else:  # recovery/unstick
        if state.get("stuck", 0) < 2:
            return False, PUBLIC_EVIDENCE_MISSING
    return True, None


# ---------------------------------------------------------------- post progress
def verify_progress(condition, row, state_after, priv_after):
    """Return (success, failure_reason) for an actually executed expert macro."""
    name = row["executed_action_name"] if "executed_action_name" in row \
        else row.get("_executed_action_name")
    if name is None and isinstance(row.get("executed_action"), (int,)):
        name = MACROS[int(row["executed_action"])]
    if name is None:
        return False, EXECUTED_NO_PROGRESS
    before = row.get("state_before") or {}
    if condition in ("goal:gathering", "gathering/harvest", "gathering/pickup"):
        if name == "chop":
            gain = state_after.get("log", 0) - before.get("log", 0)
            return (gain > 0), (None if gain > 0 else EXECUTED_NO_PROGRESS)
        nearest_before = row.get("nearest_log_before")
        if nearest_before is None:
            return False, EXECUTED_NO_PROGRESS
        # The target is the log that was validated at intercept; measure whether
        # the post-state yaw/pitch moved closer to *that fixed target*, not to a
        # possibly different nearest log after a large turn.
        yaw_t, pitch_t, _ = _target_angles(state_after, nearest_before)
        if name in ("turn_left", "turn_left_big", "turn_right", "turn_right_big"):
            d_b = abs(_wrap(yaw_t - before.get("yaw", 0)))
            d_a = abs(_wrap(yaw_t - state_after.get("yaw", 0)))
            ok = d_a < d_b - 1 or d_a < 8
            return ok, (None if ok else EXECUTED_NO_PROGRESS)
        if name in ("look_up", "look_down", "look_level"):
            d_b = abs(pitch_t - before.get("pitch", 0))
            d_a = abs(pitch_t - state_after.get("pitch", 0))
            ok = d_a < d_b - 1 or d_a < 10
            return ok, (None if ok else EXECUTED_NO_PROGRESS)
        if name in ("forward", "forward_jump"):
            dx = state_after.get("x", 0) - before.get("x", 0)
            dz = state_after.get("z", 0) - before.get("z", 0)
            ok = math.hypot(dx, dz) > 0.1
            return ok, (None if ok else EXECUTED_NO_PROGRESS)
        return False, EXECUTED_NO_PROGRESS
    if condition == "goal:navigation":
        return _movement_progress(before, state_after, name)
    if condition == "goal:shelter":
        # site selection progress is a horizontal reposition; keep it strict.
        return _movement_progress(before, state_after, name)
    if condition in ("recovery/restore_air", "recovery/unstick"):
        air_ok = condition == "recovery/restore_air" and \
            state_after.get("air", 0) > before.get("air", 0) + 1
        moved = _movement_progress(before, state_after, name)[0]
        ok = air_ok or moved
        return ok, (None if ok else EXECUTED_NO_PROGRESS)
    return False, CONDITION_OUT_OF_SCOPE


def _movement_progress(before, state_after, name):
    dx = state_after.get("x", 0) - before.get("x", 0)
    dz = state_after.get("z", 0) - before.get("z", 0)
    moved = math.hypot(dx, dz) > 0.1
    unstuck = (state_after.get("stuck", 0) or 0) < (before.get("stuck", 0) or 0)
    ok = moved or unstuck
    return ok, (None if ok else EXECUTED_NO_PROGRESS)


def validate_current_proposal(condition, proposal, priv, row):
    """Validate an Agent 2 first action at the actual frozen policy boundary."""
    from mc_rl.phase2_dagger.constants import TRAIN_CONDITIONS

    idx = MACRO_INDEX.get(proposal.get("action"))
    if proposal.get("diagnostic_only"):
        return False, proposal.get("reason") or CONDITION_OUT_OF_SCOPE
    if idx is None:
        return False, proposal.get("reason") or EXPERT_UNSUPPORTED
    if not row["course_mask"][idx] or not row["effective_mask"][idx]:
        return False, MASK_ILLEGAL
    if idx == row["student_action"]:
        return False, NO_DISAGREEMENT
    if condition not in TRAIN_CONDITIONS:
        return False, CONDITION_OUT_OF_SCOPE
    kind = proposal.get("kind")
    action = proposal["action"]
    if kind == "restore_air":
        return (True, None) if condition == "recovery/restore_air" else (False, CONDITION_MISMATCH)
    if not proposal.get("pixel_evidence") and not proposal.get("roi"):
        return False, PUBLIC_EVIDENCE_MISSING
    if condition == "gathering/harvest" and action != "chop":
        return False, CONDITION_MISMATCH
    if (condition == "gathering/pickup") != (kind == "pickup") and condition != "goal:gathering":
        return False, CONDITION_MISMATCH
    if action == "chop":
        # Require the ray to hit the same foreground trunk selected by the expert.
        if not _ray_on_block(priv, kinds=("log",)):
            return False, CONDITION_MISMATCH
        before = row["state_before"]
        yaw = math.radians(before["yaw"])
        pitch = math.radians(before["pitch"])
        reach = priv["ray"]["distance"] + 0.001
        hit = tuple(math.floor(x) for x in (
            before["x"] - math.sin(yaw) * math.cos(pitch) * reach,
            before["y"] + EYE - math.sin(pitch) * reach,
            before["z"] + math.cos(yaw) * math.cos(pitch) * reach,
        ))
        if list(hit) != proposal["pixel_evidence"]["cell"]:
            return False, CONDITION_MISMATCH
    return True, None


def verify_current_progress(row, after, priv):
    """Measure the executed first action against its original target."""
    before = row["state_before"]
    name = row["executed_action_name"]
    q = row["query"]["proposal"]
    if after["life"] < before["life"] or row["tick_after"] <= row["tick_before"]:
        return False
    if q["kind"] == "restore_air":
        return after["air"] > before["air"] + 1
    if q["kind"] == "pickup" and after["log"] > before["log"]:
        return True
    if name == "chop":
        if after["log"] > before["log"]:
            return True
        if not priv or priv.get("grid") is None:
            return False
        from evidence.agent2.phase0_v2_supplement.controller import block_at
        import numpy as np

        grid = np.asarray(priv["grid"]).reshape(9, 21, 21)
        return block_at(grid, after, q["pixel_evidence"]["cell"]) == 1
    point = q["target"]
    moved = tuple(after[k] - before[k] for k in ("x", "y", "z"))
    now = tuple(v - delta for v, delta in zip(point, moved))
    yaw, pitch, distance = _target_angles(before, point)
    yaw_after, pitch_after, distance_after = _target_angles(after, now)
    if name.startswith("turn_"):
        if q["kind"] == "pickup":
            yaw = yaw_after = q["route"]["heading"]
        return abs(_wrap(yaw_after - after["yaw"])) < abs(_wrap(yaw - before["yaw"])) - 1
    if name.startswith("look_"):
        return abs(pitch_after - after["pitch"]) < abs(pitch - before["pitch"]) - 1
    return distance_after < distance - 0.1


# ---------------------------------------------------------------- training partition
# At training time, the frozen ``goal:gathering`` coarse bucket conflates
# locate/approach (turn/forward) with harvest (chop).  DAgger locate/approach
# corrections must only be mixed with the locate/approach slice, never with the
# harvest slice.  The slice is derived from the frozen source row's fine stage.
LOCATE_APPROACH_FINES = frozenset({
    "gathering/locate", "navigation/approach", "navigation/search",
})
HARVEST_FINES = frozenset({"gathering/harvest"})
PICKUP_FINES = frozenset({"gathering/pickup"})


def training_slice_for(condition, action, correction_kind=None):
    """Return the old-data sub-slice a DAgger row belongs to.

    The returned string is only used to partition the *old* frozen data during
    mixing; the condition ID itself stays frozen and CBC1.1-compatible.
    """
    if condition == "goal:gathering":
        if correction_kind == "pickup":
            return "goal:gathering/pickup"
        if action == "chop":
            return "goal:gathering/harvest"
        return "goal:gathering/approach"
    return condition


def old_row_slice(row):
    """Classify a frozen SourceRow into the same partition used above."""
    if row.coarse == "goal:gathering":
        if row.fine in HARVEST_FINES:
            return "goal:gathering/harvest"
        if row.fine in PICKUP_FINES:
            return "goal:gathering/pickup"
        return "goal:gathering/approach"
    return row.coarse or row.fine
