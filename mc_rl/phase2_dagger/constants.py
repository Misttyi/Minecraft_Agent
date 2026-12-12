"""Frozen inputs, budgets and seed rosters for the Phase 2 targeted DAgger run.

Everything here is read from the frozen Phase 1.2 joint acceptance commit
c90ae947f3d24f8e6b641338e8f6456f1fa072a2.  The teacher controller is vendored
into mc_rl/phase2_dagger/teacher_controller.py and is never imported by the
deployment, training or evaluation paths.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN = ROOT / "runs/bc/phase2_dagger"

# ---------------------------------------------------------------- frozen inputs
START_COMMIT = "c90ae947f3d24f8e6b641338e8f6456f1fa072a2"
BC_RUN = ROOT / "runs/bc/phase1_1_bc"
M12_RUN = ROOT / "runs/bc/phase1_2_manager"
JOINT_RUN = ROOT / "runs/bc/phase1_2_joint_eval"
DATA = ROOT / "runs/demo/phase0_v2"

WEIGHTS = BC_RUN / "conditional/bc.pt"
CHECKPOINT_SHA256 = "0f19ffd6f94b7934ae78c51531cacb10844158184dc48b57d221051af6ee53b6"
M12_LOCK_SHA256 = "c5e1354149437148f9025f3a84bc3eb092311b47e4f7d27028a0f89e9c2c9843"
PHASE0_PACKAGE_SHA256 = "5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e"
M12_COMMIT = "aa73eabfb927416712356f8be0e42630f6b9de4d"
TEACHER_COMMIT = "1f39de9b8449d0ad011ceedf4ce53141da6719c0"
TEACHER_FILE = ROOT / "mc_rl/phase2_dagger/teacher_controller.py"
TEACHER_SHA256 = "a545816430ecab8b65dcd9aa25b35e76b83d4488d04d0665a8de395c76265d24"

# The training condition whose corrections are the primary target.  The student
# runtime reports the actual condition as a frozen dictionary string.
# The wood primary target spans the three runtime conditions the frozen route
# actually uses to call CBC during wood location/approach (goal:gathering),
# harvesting (gathering/harvest) and pickup (gathering/pickup).
PRIMARY_CONDITION = "goal:gathering"
PRIMARY_CONDITIONS = ("goal:gathering", "gathering/harvest", "gathering/pickup")
OPTIONAL_CONDITIONS = ("combat/retreat", "goal:navigation", "recovery/restore_air",
                       "recovery/unstick", "goal:shelter")

# ---------------------------------------------------------------- task budgets
# Hard technical ceilings from the task book section 5.  Real runs use the
# minimum of these and the reconciled global remaining balance.
COLLECTION_BUDGET = dict(
    max_worlds=4, max_starts=4, ticks_per_world=23800, max_ticks=95200,
    max_macros_per_world=3000, max_macros=12000, wall_seconds=4800,
    max_expert_macros_per_world=16, max_expert_macros=64,
    first_batch_worlds=2, intervention_gap_bc_boundaries=8,
)
TRAIN_BUDGET = dict(max_epochs=3, max_updates=96, wall_seconds=1800, batch_size=128,
                    rows_per_epoch=4096, lr=3e-5, seed=3303, optimizer="Adam",
                    dagger_share=0.20, min_primary_rows=16, min_worlds=2,
                    optional_min_rows=6, optional_max_share=0.25,
                    dagger_per_row_cap=2, dagger_per_world_share=0.5)
EVAL_BUDGET = dict(max_worlds=4, max_starts=8, ticks_per_world=23800, max_ticks=190400,
                   max_macros_per_world=3000, max_macros=24000, wall_seconds=7200,
                   min_complete_pairs=3)

# Global course training budget: 100,000 decisions or 100 episodes, first hit wins.
GLOBAL_TRAINING_BUDGET = dict(decisions=100000, episodes=100)

# ---------------------------------------------------------------- seeds
# Collection 91032001..91032004 and evaluation 91032101..91032104 are the task
# book's starting candidates.  They are checked against every frozen exclusion
# list before the roster is frozen in locks/seed_roster.json.
COLLECTION_SEED_CANDIDATES = (91032001, 91032002, 91032003, 91032004)
EVAL_SEED_CANDIDATES = (91032101, 91032102, 91032103, 91032104)


def collection_targets():
    return dict(primary=PRIMARY_CONDITION, optional=list(OPTIONAL_CONDITIONS))
