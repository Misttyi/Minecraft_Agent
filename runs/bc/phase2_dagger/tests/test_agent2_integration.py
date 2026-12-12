"""DAgger1.1 training-only expert dispatch and budget gates."""

import json
from hashlib import sha256
from unittest.mock import patch

import numpy as np
import pytest

from mc_rl.macros import MACRO_INDEX
from mc_rl.phase2_dagger.aggregate import apply_pov_review, review_agent2_rows
from mc_rl.phase2_dagger.conditions import training_slice_for, verify_current_progress
from mc_rl.phase2_dagger.teacher import TeacherSidecar
from scripts.phase1_2_manager import material
from scripts.phase2_dagger import require_shared_budget


def test_effective_lineage_controls_launches(tmp_path):
    locks = tmp_path / "locks"
    locks.mkdir()
    (locks / "shared_training_budget.json").write_text('{"status":"exhausted"}')
    active = locks / "training_route_budget.json"
    with pytest.raises(ValueError, match="missing active route"):
        require_shared_budget(tmp_path)
    budget = dict(status="available", inherited_training={"decisions": 0, "episodes": 0})
    active.write_text(json.dumps(budget))
    assert require_shared_budget(tmp_path) == {"decisions": 100000, "episodes": 100}
    budget["inherited_training"]["episodes"] = 100
    active.write_text(json.dumps(budget))
    with pytest.raises(ValueError, match="real interaction blocked"):
        require_shared_budget(tmp_path)


def test_agent2_archives_preserve_sources():
    dispatch, _ = material()
    ids = {k: v["id"] for k, v in dispatch.conditions.items()}
    admitted, report = review_agent2_rows(ids)
    assert [r["origin"] for r in admitted] == ["agent2_natural"]
    assert [r["accepted"] for r in report] == [True, False, False, False]
    assert all(r["origin"] == "agent2_controlled" for r in report[1:])


def test_sidecar_calls_agent2_current_pickup():
    sidecar = TeacherSidecar()
    raw = {"privileged": {"grid": np.ones(3969, dtype=np.uint8), "ray": None}}
    obs = {"pov": np.zeros((64, 64, 3), dtype=np.uint8)}
    proposal = dict(action="forward", kind="pickup", reason="current_drop_candidate")
    with patch("evidence.agent2.phase2_completion.expert.pickup", return_value=proposal) as pickup:
        _, result = sidecar.query(raw, obs, {}, "goal:gathering", np.ones(33, bool), "chop")
    pickup.assert_called_once_with({}, raw["privileged"], obs["pov"], pickup.call_args[0][3],
                                   "goal:gathering")
    assert result["method"] == "phase2_completion.expert.pickup"
    assert training_slice_for("goal:gathering", result["action"], result["kind"]) == "goal:gathering/pickup"


def test_pickup_progress_requires_gain_or_approach_and_human_review():
    before = dict(x=0., y=64., z=0., log=0, life=20, yaw=0., pitch=0.)
    row = dict(row_id="sample", query={"proposal": {"kind": "pickup", "target": [0., 0., 2.]}},
               executed_action_name="forward", executed_action=MACRO_INDEX["forward"],
               eligibility="pending_pov_review", tick_before=0, tick_after=8, state_before=before)
    assert not verify_current_progress(row, dict(before, z=-1.), {})
    assert verify_current_progress(row, dict(before, z=1.), {})
    apply_pov_review([row], {})
    assert row["eligibility"] == "pending_pov_review"
    pov, vec = np.zeros((64, 64, 3), np.uint8), np.zeros(67, np.float32)
    pre = sha256(pov.tobytes() + vec.tobytes()).hexdigest()
    row.update(pov=pov, vec=vec, pre_sha256=pre)
    review = dict(accepted=True, pre_sha256=pre, action="turn_left", reason="Reviewed target")
    apply_pov_review([row], {"sample": review})
    assert row["eligibility"] == "pending_pov_review"
    apply_pov_review([row], {"sample": dict(review, action="forward")})
    assert row["eligibility"] == "eligible"
