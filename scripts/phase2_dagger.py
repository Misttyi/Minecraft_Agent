"""Phase 2 targeted DAgger entrypoint.

Commands:
  preflight --run runs/bc/phase2_dagger --offline
  budget    --run runs/bc/phase2_dagger --verify
  collect   --run runs/bc/phase2_dagger --round round_01 --env minerl
  aggregate --run runs/bc/phase2_dagger --round round_01
  train     --run runs/bc/phase2_dagger --round round_01
  eval      --run runs/bc/phase2_dagger --round round_01 --env minerl
  report    --run runs/bc/phase2_dagger
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mc_rl.phase0_v2_data import file_sha  # noqa: E402
from mc_rl.skill_bc import read_json  # noqa: E402
from mc_rl.phase2_dagger.aggregate import (  # noqa: E402
    build_aggregate, coverage_report, deduplicate, eligible_records,
    load_interventions, load_queries, read_jsonl_gz, write_json,
)
from mc_rl.phase2_dagger.constants import (  # noqa: E402
    BC_RUN, CHECKPOINT_SHA256, COLLECTION_BUDGET, COLLECTION_SEED_CANDIDATES,
    DATA, EVAL_BUDGET, EVAL_SEED_CANDIDATES, M12_LOCK_SHA256, M12_RUN,
    PHASE0_PACKAGE_SHA256, PRIMARY_CONDITION, RUN, START_COMMIT, TEACHER_FILE,
    TEACHER_SHA256, WEIGHTS,
)
from mc_rl.phase2_dagger.ledger import Ledger  # noqa: E402


def verify_frozen_inputs():
    from mc_rl.skill_bc import FrozenData, read_json

    checks = {}
    checks["weights_sha256"] = file_sha(WEIGHTS) == CHECKPOINT_SHA256
    checks["m12_lock_sha256"] = file_sha(M12_RUN / "lock.json") == M12_LOCK_SHA256
    try:
        from scripts.phase1_2_manager import binding as m12_binding

        checks["m12_binding"] = read_json(M12_RUN / "lock.json") == m12_binding()
    except Exception as exc:  # noqa: BLE001
        checks["m12_binding"] = repr(exc)
    checks["teacher_sha256"] = file_sha(TEACHER_FILE) == TEACHER_SHA256
    try:
        data = FrozenData(DATA)
        checks["phase0_package"] = True
        checks["reserved_seeds"] = sorted(int(s) for s in data.reserved_seeds)
    except Exception as exc:  # noqa: BLE001
        checks["phase0_package"] = repr(exc)
        checks["reserved_seeds"] = []
    return checks


def build_exclusions(data):
    from survive_day.constants import EVAL_SEEDS

    excluded = set(EVAL_SEEDS)
    excluded.update(int(s) for s in data.reserved_seeds)
    historical = {91031521, 91031537, 91031551, 91031611,
                  91031001, 91031347, 91031409, 3900,
                  3840, 3841, 3842, 3880, 3881, 3882, 3883}
    excluded.update(historical)
    return excluded


def seed_roster(data):
    excluded = build_exclusions(data)
    collection = []
    for seed in COLLECTION_SEED_CANDIDATES:
        if seed not in excluded:
            collection.append(seed)
    evaluation = []
    for seed in EVAL_SEED_CANDIDATES:
        if seed not in excluded:
            evaluation.append(seed)
    if len(collection) < COLLECTION_BUDGET["first_batch_worlds"]:
        raise ValueError("insufficient collection seeds after exclusions")
    if len(evaluation) < EVAL_BUDGET["min_complete_pairs"]:
        raise ValueError("insufficient evaluation seeds after exclusions")
    return dict(collection=collection, evaluation=evaluation,
                excluded=sorted(excluded))


def load_frozen_runtime_agent():
    from scripts.phase1_2_joint_eval import load_joint_agent

    return load_joint_agent()


def preflight(run, offline=True):
    from mc_rl.skill_bc import FrozenData, read_json

    run = Path(run)
    locks = run / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    checks = verify_frozen_inputs()
    data = FrozenData(DATA)
    roster = seed_roster(data)
    write_json(locks / "inputs.json", dict(
        start_commit=START_COMMIT,
        weights=str(WEIGHTS.relative_to(ROOT)), weights_sha256=CHECKPOINT_SHA256,
        m12_lock_sha256=M12_LOCK_SHA256,
        phase0_package_sha256=PHASE0_PACKAGE_SHA256,
        teacher_file=str(TEACHER_FILE.relative_to(ROOT)),
        teacher_sha256=TEACHER_SHA256,
        checks=checks,
    ))
    write_json(locks / "seed_roster.json", roster)
    config = dict(collection=COLLECTION_BUDGET, evaluation=EVAL_BUDGET,
                  primary_condition=PRIMARY_CONDITION,
                  teacher_capability=dict(
                      wood_locate="supported (privileged grid -> turn toward nearest log)",
                      wood_approach="supported (approach_on_land / forward / forward_jump)",
                      wood_harvest="supported (chop when ray on log or within reach)",
                      wood_pickup="not_supported (nearest_drop only summarizes meat drops)",
                      combat_retreat="limited (uses hidden hostile positions; public POV required)",
                  ))
    write_json(locks / "collection_config.json", config)
    import hashlib

    config_sha = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()).hexdigest()
    # Offline forward/routing snapshot: no MineRL, same fixed input/output.
    agent = load_frozen_runtime_agent()
    import numpy as np
    from mc_rl.macros import NUM_MACROS

    obs = {"pov": np.zeros((64, 64, 3), dtype=np.uint8),
           "vec": np.zeros(67, dtype=np.float32),
           "mask": np.ones(NUM_MACROS, dtype=bool)}
    shapes = {c: list(np.asarray(agent.policy(obs, c)).shape)
              for c in ("goal:navigation", "goal:gathering", "goal:shelter", "shelter/verify")}
    write_json(run / "preflight.json", dict(
        checks=checks, seed_roster=roster, config_sha256=config_sha,
        policy_shapes=shapes, offline=True))
    print("preflight ok; config_sha256", config_sha, flush=True)
    return checks, roster, config_sha


def historical_ledger_summary():
    import hashlib
    import sqlite3

    rows = []
    seen = set()
    history_dir = ROOT / "runs/dagger/history"
    for p in sorted(history_dir.glob("*.sqlite")):
        db = sqlite3.connect("file:" + str(p) + "?mode=ro", uri=True)
        actions = db.execute("select count(*) from actions").fetchone()[0]
        episodes = db.execute("select count(*) from episodes").fetchone()[0]
        seeds = sorted({r[3] for r in db.execute("select * from episodes").fetchall()})
        db.close()
        fingerprint = hashlib.sha256(
            json.dumps([actions, episodes, seeds], sort_keys=True).encode()).hexdigest()
        smoke = "smoke" in p.name
        rows.append(dict(path=str(p), actions=actions, episodes=episodes,
                         seeds=seeds, smoke=smoke, fingerprint=fingerprint,
                         duplicate=fingerprint in seen))
        seen.add(fingerprint)
    return rows


def budget_verify(run):
    from mc_rl.phase2_dagger.constants import GLOBAL_TRAINING_BUDGET

    run = Path(run)
    history = historical_ledger_summary()
    ledger = Ledger(run / "budget.sqlite")
    summary = ledger.summary()
    summary["historical"] = history
    unique = [r for r in history if not r.get("duplicate")]
    historical_actions = sum(r.get("actions", 0) for r in unique
                             if not r.get("smoke"))
    historical_episodes = sum(r.get("episodes", 0) for r in unique
                              if not r.get("smoke"))
    smoke_actions = sum(r.get("actions", 0) for r in unique if r.get("smoke"))
    global_remaining = dict(
        decisions=max(0, GLOBAL_TRAINING_BUDGET["decisions"] - historical_actions),
        episodes=max(0, GLOBAL_TRAINING_BUDGET["episodes"] - historical_episodes))
    summary["global_remaining"] = global_remaining
    summary["historical_used"] = dict(decisions=historical_actions,
                                      episodes=historical_episodes,
                                      smoke_actions=smoke_actions)
    write_json(run / "locks/budget.json", summary)
    ledger.write_summary()
    ledger.close()
    print("budget verified; global remaining", global_remaining, flush=True)
    return summary


def load_collector(config_sha):
    from mc_rl.phase2_dagger.collector import DaggerCollector

    agent = load_frozen_runtime_agent()
    return DaggerCollector(agent, config_sha=config_sha)


def collect(run, round_id, env_kind):
    from mc_rl.phase2_dagger.collector import collect_episode
    from mc_rl.phase2_dagger.ledger import Ledger

    run = Path(run)
    round_dir = run / round_id
    output = round_dir / ("collection" if env_kind == "minerl" else "collection_mock")
    output.mkdir(parents=True, exist_ok=True)
    seeds = read_json(run / "locks/seed_roster.json")["collection"]
    config = read_json(run / "locks/collection_config.json")
    import hashlib

    config_sha = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()).hexdigest()
    ledger = Ledger(run / "budget.sqlite")
    collector = load_collector(config_sha)
    spent = ledger.totals("collect")
    remaining_worlds = []
    for seed in seeds:
        receipt_path = output / ("seed_%s.json" % seed)
        if receipt_path.exists():
            prior = read_json(receipt_path)
            if prior.get("status") == "completed" and not prior.get("error"):
                continue
        remaining_worlds.append(seed)
    for seed in remaining_worlds[:COLLECTION_BUDGET["first_batch_worlds"]]:
        launch_id = ledger.precharge("collect", seed, "collector") if env_kind == "minerl" else None
        if env_kind == "mock":
            # Mock smoke is offline and never charged against the real budget.
            tick_cap, macro_cap = 1100, 3250
        else:
            tick_cap = min(COLLECTION_BUDGET["ticks_per_world"],
                           COLLECTION_BUDGET["max_ticks"] - spent["ticks"])
            macro_cap = min(COLLECTION_BUDGET["max_macros_per_world"],
                            COLLECTION_BUDGET["max_macros"] - spent["macros"])
        collector.decision_limit = macro_cap
        receipt = collect_episode(output, seed, tick_cap, macro_cap, collector,
                                  env_kind=env_kind, ledger=ledger, launch_id=launch_id,
                                  config_sha=config_sha)
        print(seed, receipt["status"], "ticks", receipt["ticks"],
              "expert", receipt["expert_macros"],
              "rejected", receipt.get("rejected"), flush=True)
    ledger.write_summary()
    ledger.close()


def aggregate(run, round_id):
    from mc_rl.phase2_dagger.aggregate import write_json as _w

    run = Path(run)
    round_dir = run / round_id
    collection = round_dir / "collection"
    data_dir = round_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    interventions = load_interventions(collection)
    queries = load_queries(collection)
    from mc_rl.phase2_dagger.aggregate import reclassify_unverified

    interventions = reclassify_unverified(interventions)
    eligible, reasons = eligible_records(interventions)
    kept = deduplicate(eligible)
    from scripts.phase1_2_manager import material

    dispatch, _ = material()
    ids = {name: info["id"] for name, info in dispatch.conditions.items()}
    n = build_aggregate(kept, ids, data_dir) if kept else 0
    if not kept:
        write_json(data_dir / "manifest.json", dict(count=0, rows=[],
                                                    condition=PRIMARY_CONDITION))
        # write an empty aggregate placeholder for reproducibility
        import numpy as np
        np.savez_compressed(data_dir / "dagger.npz", pov=np.zeros((0, 64, 64, 3), np.uint8),
                            vec=np.zeros((0, 67), np.float32),
                            mask=np.zeros((0, 33), np.bool_),
                            labels=np.zeros((0,), np.int64),
                            conditions=np.zeros((0,), np.int64))
    report = coverage_report(interventions, queries, data_dir)
    report.update(eligible_before_dedup=len(eligible), eligible_after_dedup=n,
                  filter_reasons=dict(reasons),
                  worlds=sorted({r["world_id"] for r in kept}))
    write_json(data_dir / "aggregate_report.json", report)
    student_only_worlds = sorted({r["world_id"] for r in kept
                                  if r.get("rollin") == "student_only"})
    gate = dict(eligible=n, worlds=sorted({r["world_id"] for r in kept}),
                student_only_worlds=student_only_worlds,
                min_rows=16, min_worlds=2,
                passed=(n >= 16 and len({r["world_id"] for r in kept}) >= 2
                        and len(student_only_worlds) >= 2))
    write_json(data_dir / "train_gate.json", gate)
    print("aggregate: eligible", n, "worlds", report["worlds"],
          "gate", gate["passed"], flush=True)
    return report


def train(run, round_id):
    from mc_rl.phase2_dagger.train import train as run_train

    run = Path(run)
    round_dir = run / round_id
    gate = read_json(round_dir / "data/train_gate.json")
    write_json(round_dir / "train_gate.json", gate)
    if not gate["passed"]:
        agg = read_json(round_dir / "data/aggregate_report.json")
        agg.update(gate)
        write_json(round_dir / "data/aggregate_report.json", agg)
        write_json(round_dir / "conditional/offline_metrics.json",
                   dict(decision="no_train_evidence", gate=gate))
        print("no_train_evidence:", gate, flush=True)
        return gate
    history = run_train(run, round_dir)
    return history


def evaluate(run, round_id):
    from mc_rl.phase2_dagger.evaluate import run_paired

    run = Path(run)
    round_dir = run / round_id
    return run_paired(run, round_dir)


def report(run):
    run = Path(run)
    # handoff report is written by the report command in a separate module to keep
    # this entrypoint small.
    from mc_rl.phase2_dagger.report import build_report

    return build_report(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "budget", "collect",
                                            "aggregate", "train", "eval", "report"))
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--round", type=str, default="round_01")
    parser.add_argument("--env", choices=("mock", "minerl"), default="mock")
    parser.add_argument("--offline", action="store_true", default=True)
    parser.add_argument("--verify", action="store_true", default=False)
    args = parser.parse_args()
    if args.command == "preflight":
        preflight(args.run, offline=args.offline)
    elif args.command == "budget":
        budget_verify(args.run)
    elif args.command == "collect":
        collect(args.run, args.round, args.env)
    elif args.command == "aggregate":
        aggregate(args.run, args.round)
    elif args.command == "train":
        train(args.run, args.round)
    elif args.command == "eval":
        evaluate(args.run, args.round)
    elif args.command == "report":
        report(args.run)


if __name__ == "__main__":
    main()
