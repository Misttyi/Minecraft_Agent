"""Regression tests for the Phase 2.1 DAgger link fixes."""

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))

import numpy as np

from mc_rl.phase2_dagger.conditions import (
    CONDITION_MISMATCH,
    CONDITION_OUT_OF_SCOPE,
    EXPERT_UNSUPPORTED,
    MASK_ILLEGAL,
    NO_DISAGREEMENT,
    PUBLIC_EVIDENCE_MISSING,
    old_row_slice,
    training_slice_for,
    validate_expert,
)
from mc_rl.phase2_dagger.constants import PRIMARY_CONDITION
from mc_rl.skill_bc import SourceRow


def _state(**kw):
    s = dict(x=0.0, y=64.0, z=0.0, yaw=0.0, pitch=0.0, sun=1.0, air=300.0,
             stuck=0.0, log=0.0)
    s.update(kw)
    return s


def _priv(logs=(), ray=None, entities=None):
    return {"logs": [list(p) for p in logs],
            "ray": ray or {"hit": "none"},
            "entities": entities or [],
            "nearest_log": None}


def _mask(off=()):
    m = np.ones(33, dtype=bool)
    for i in off:
        m[i] = False
    return m


class ValidationTaxonomyTests(unittest.TestCase):
    def test_navigation_with_visible_log_accepted(self):
        state = _state(yaw=-40.0)
        priv = _priv(logs=[(0.0, 0.5, 4.0)])
        ok, reason = validate_expert(
            "goal:navigation", state, priv, "turn_right", {}, "approach",
            1, _mask(), _mask())
        self.assertTrue(ok)

    def test_navigation_without_target_is_public_evidence_missing(self):
        state = _state()
        priv = _priv(logs=[])
        ok, reason = validate_expert(
            "goal:navigation", state, priv, "turn_right", {}, "search",
            1, _mask(), _mask())
        self.assertFalse(ok)
        self.assertEqual(reason, PUBLIC_EVIDENCE_MISSING)

    def test_shelter_at_dusk_look_down_accepted(self):
        state = _state(sun=0.2)
        ok, reason = validate_expert(
            "goal:shelter", state, _priv(), "look_down", {}, "site",
            0, _mask(), _mask())
        self.assertTrue(ok)

    def test_shelter_at_noon_is_public_evidence_missing(self):
        ok, reason = validate_expert(
            "goal:shelter", _state(sun=1.0), _priv(), "look_down", {}, "site",
            0, _mask(), _mask())
        self.assertFalse(ok)
        self.assertEqual(reason, PUBLIC_EVIDENCE_MISSING)

    def test_restore_air_with_low_air_accepted(self):
        ok, reason = validate_expert(
            "recovery/restore_air", _state(air=250.0), _priv(), "forward_jump",
            {}, "restore_air", 0, _mask(), _mask())
        self.assertTrue(ok)

    def test_restore_air_without_trigger_is_public_evidence_missing(self):
        ok, reason = validate_expert(
            "recovery/restore_air", _state(air=300.0), _priv(), "forward_jump",
            {}, "restore_air", 0, _mask(), _mask())
        self.assertFalse(ok)
        self.assertEqual(reason, PUBLIC_EVIDENCE_MISSING)

    def test_combat_retreat_is_out_of_scope(self):
        ok, reason = validate_expert(
            "combat/retreat", _state(), _priv(), "back", {}, "retreat",
            0, _mask(), _mask())
        self.assertFalse(ok)
        self.assertEqual(reason, CONDITION_OUT_OF_SCOPE)

    def test_pickup_is_expert_unsupported_not_mismatch(self):
        ok, reason = validate_expert(
            "gathering/pickup", _state(), _priv(), "forward", {}, "pickup",
            0, _mask(), _mask())
        self.assertFalse(ok)
        self.assertEqual(reason, EXPERT_UNSUPPORTED)

    def test_mask_illegal_is_distinct(self):
        state = _state(yaw=-40.0)
        priv = _priv(logs=[(0.0, 0.5, 4.0)])
        ok, reason = validate_expert(
            "goal:gathering", state, priv, "turn_right", {}, "locate",
            1, _mask(), _mask(off=[5]))
        self.assertFalse(ok)
        self.assertEqual(reason, MASK_ILLEGAL)

    def test_no_disagreement_is_distinct(self):
        state = _state(yaw=-40.0)
        priv = _priv(logs=[(0.0, 0.5, 4.0)])
        ok, reason = validate_expert(
            "goal:gathering", state, priv, "turn_right", {}, "locate",
            5, _mask(), _mask())  # student already chose turn_right (idx 5)
        self.assertFalse(ok)
        self.assertEqual(reason, NO_DISAGREEMENT)


class ConditionPartitionTests(unittest.TestCase):
    def test_approach_slice(self):
        self.assertEqual(training_slice_for("goal:gathering", "turn_right"),
                         "goal:gathering/approach")

    def test_harvest_slice(self):
        self.assertEqual(training_slice_for("goal:gathering", "chop"),
                         "goal:gathering/harvest")

    def test_old_row_harvest_slice(self):
        row = SourceRow("p", 0, "w", "o", "gathering/harvest", "goal:gathering", 12)
        self.assertEqual(old_row_slice(row), "goal:gathering/harvest")

    def test_old_row_approach_slice(self):
        row = SourceRow("p", 0, "w", "o", "navigation/approach", "goal:gathering", 1)
        self.assertEqual(old_row_slice(row), "goal:gathering/approach")


class SelectionTests(unittest.TestCase):
    def test_candidate_below_baseline_is_kept(self):
        from mc_rl.phase2_dagger.train import choose_candidate

        history = [dict(epoch=1, retained=True, primary_score=0.062,
                        updates=32)]
        self.assertIsNone(choose_candidate(history, baseline_primary=0.073))

    def test_candidate_above_baseline_is_chosen(self):
        from mc_rl.phase2_dagger.train import choose_candidate

        history = [dict(epoch=1, retained=True, primary_score=0.097,
                        updates=64)]
        self.assertEqual(choose_candidate(history, 0.073)["epoch"], 1)

    def test_retention_failure_blocks_promotion(self):
        from mc_rl.phase2_dagger.train import choose_candidate

        history = [dict(epoch=1, retained=False, primary_score=0.12,
                        updates=64)]
        self.assertIsNone(choose_candidate(history, 0.073))


if __name__ == "__main__":
    unittest.main()
