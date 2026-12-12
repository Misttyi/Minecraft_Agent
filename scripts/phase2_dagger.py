"""Phase 2 targeted DAgger entrypoint.

Commands:
  preflight --run runs/bc/phase2_dagger_1_1 --offline
  budget    --run runs/bc/phase2_dagger_1_1 --verify
  collect   --run runs/bc/phase2_dagger_1_1 --round round_01 --env minerl
  aggregate --run runs/bc/phase2_dagger_1_1 --round round_01
  train     --run runs/bc/phase2_dagger_1_1 --round round_01
  eval      --run runs/bc/phase2_dagger_1_1 --round round_01 --env minerl
  report    --run runs/bc/phase2_dagger_1_1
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
    AGENT2_COMMIT, DATA, EVAL_BUDGET, EVAL_SEED_CANDIDATES, GLOBAL_TRAINING_BUDGET,
    M12_LOCK_SHA256, M12_RUN, M13_COMMIT, M13_HASHES, PRIMARY_CONDITIONS, TRAIN_BUDGET,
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
        from scripts.phase1_2_manager import binding

        expected = dict(read_json(M12_RUN / "lock.json")["files"], **M13_HASHES)
        checks["m13_binding"] = binding()["files"] == expected
    except Exception as exc:  # noqa: BLE001
        checks["m13_binding"] = repr(exc)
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
                  3840, 3841, 3842, 3880, 3881, 3882, 3883, 92022001}
    historical.update(range(91032001, 91032005))
    historical.update(range(91032101, 91032105))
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
    from mc_rl.phase2_dagger.evaluate import load_baseline

    return load_baseline()


def preflight(run, offline=True):
    from mc_rl.skill_bc import FrozenData, read_json

    run = Path(run)
    locks = run / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    checks = verify_frozen_inputs()
    if any(value is not True for key, value in checks.items() if key != "reserved_seeds"):
        raise ValueError("frozen inputs failed verification: " + repr(checks))
    data = FrozenData(DATA)
    roster = seed_roster(data)
    write_json(locks / "inputs.json", dict(
        start_commit=START_COMMIT,
        weights=str(WEIGHTS.relative_to(ROOT)), weights_sha256=CHECKPOINT_SHA256,
        manager="M1.3", manager_commit=M13_COMMIT, agent2_commit=AGENT2_COMMIT,
        manager_files=M13_HASHES, m12_lock_sha256=M12_LOCK_SHA256,
        phase0_package_sha256=PHASE0_PACKAGE_SHA256,
        teacher_file=str(TEACHER_FILE.relative_to(ROOT)),
        teacher_sha256=TEACHER_SHA256,
        checks=checks,
    ))
    write_json(locks / "seed_roster.json", roster)
    config = dict(collection=COLLECTION_BUDGET, evaluation=EVAL_BUDGET,
                  primary_conditions=PRIMARY_CONDITIONS, manager=M13_COMMIT,
                  teacher=AGENT2_COMMIT)
    write_json(locks / "train_config.json", TRAIN_BUDGET)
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


def budget_verify(run):
    run = Path(run)
    lock = read_json(run / "locks/training_route_budget.json")
    used = lock["inherited_training"]
    remaining = {key: max(0, limit - used[key]) for key, limit in GLOBAL_TRAINING_BUDGET.items()}
    print("active route balance before DAgger1.1", remaining, flush=True)
    return dict(lock, remaining_before_dagger=remaining)


def load_collector(config_sha):
    from mc_rl.phase2_dagger.collector import DaggerCollector

    agent = load_frozen_runtime_agent()
    return DaggerCollector(agent, config_sha=config_sha)


def require_shared_budget(run):
    path = Path(run) / "locks/training_route_budget.json"
    if not path.is_file():
        raise ValueError("missing active route training budget")
    budget = read_json(path)
    used = budget["inherited_training"]
    remaining = {key: max(0, limit - used[key]) for key, limit in GLOBAL_TRAINING_BUDGET.items()}
    if budget["status"] != "available" or not all(remaining.values()):
        raise ValueError("real interaction blocked by the active route budget: " + str(remaining))
    return remaining


def collect(run, round_id, env_kind, approach_cap=None):
    from mc_rl.phase2_dagger.collector import collect_episode
    from mc_rl.phase2_dagger.ledger import Ledger

    run = Path(run)
    remaining = require_shared_budget(run) if env_kind == "minerl" else None
    round_dir = run / round_id
    output = round_dir / ("collection" if env_kind == "minerl" else "collection_mock")
    output.mkdir(parents=True, exist_ok=True)
    seeds = read_json(run / "locks/seed_roster.json")["collection"]
    config = read_json(run / "locks/collection_config.json")
    if approach_cap is not None:
        if not 1 <= approach_cap <= COLLECTION_BUDGET["max_expert_macros_per_world"]:
            raise ValueError("approach cap exceeds the per-world expert allowance")
        config["approach_cap"] = approach_cap
    import hashlib

    config_sha = hashlib.sha256(
        json.dumps(config, sort_keys=True).encode()).hexdigest()
    ledger = Ledger(run / "budget.sqlite")
    collector = load_collector(config_sha)
    collector.approach_cap = approach_cap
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
        launch_id = None
        if remaining is not None:
            spent = ledger.totals("collect")
            if spent["launches"] >= min(COLLECTION_BUDGET["max_starts"], remaining["episodes"]):
                break
            if spent["wall_seconds"] >= COLLECTION_BUDGET["wall_seconds"]:
                break
        if env_kind == "mock":
            # Mock smoke is offline and never charged against the real budget.
            tick_cap, macro_cap = 1100, 3250
        else:
            tick_cap = min(COLLECTION_BUDGET["ticks_per_world"],
                           COLLECTION_BUDGET["max_ticks"] - spent["ticks"])
            macro_cap = min(COLLECTION_BUDGET["max_macros_per_world"],
                            COLLECTION_BUDGET["max_macros"] - spent["macros"],
                            remaining["decisions"] - spent["macros"])
            if (tick_cap <= 0 or macro_cap <= 0 or
                    ledger.db.execute("SELECT 1 FROM launches WHERE status = 'precharged'").fetchone()):
                break
            launch_id = ledger.precharge("collect", seed, "collector")
            print(f"MineRL collection launch {launch_id} seed={seed} ticks<={tick_cap} macros<={macro_cap}", flush=True)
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
    from mc_rl.phase2_dagger.aggregate import apply_pov_review, review_agent2_rows
    from scripts.phase1_2_manager import material

    dispatch, _ = material()
    ids = {name: info["id"] for name, info in dispatch.conditions.items()}
    review = data_dir / "pov_review.json"
    apply_pov_review(interventions, read_json(review) if review.is_file() else {})
    archived, admission = review_agent2_rows(ids)
    write_json(data_dir / "agent2_admission.json", admission)
    eligible, reasons = eligible_records([*interventions, *archived])
    kept = deduplicate(eligible)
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
    primary = [r for r in kept if r["actual_condition"] in PRIMARY_CONDITIONS
               and r.get("origin") == "student_rollin"]
    student_only_worlds = sorted({r["world_id"] for r in primary if r["rollin"] == "student_only"})
    harvest_or_pickup = sum(r["correction_kind"] == "pickup" or r["executed_action_name"] == "chop"
                            for r in primary)
    gate = dict(eligible=n, worlds=sorted({r["world_id"] for r in kept}),
                new_primary_rows=len(primary), harvest_or_pickup=harvest_or_pickup,
                student_only_worlds=student_only_worlds,
                min_rows=TRAIN_BUDGET["min_primary_rows"], min_worlds=TRAIN_BUDGET["min_worlds"],
                passed=(len(primary) >= TRAIN_BUDGET["min_primary_rows"]
                        and len(student_only_worlds) >= TRAIN_BUDGET["min_worlds"]
                        and harvest_or_pickup > 0))
    write_json(data_dir / "train_gate.json", gate)
    print("aggregate: eligible", n, "worlds", report["worlds"],
          "gate", gate["passed"], flush=True)
    return report


def train(run, round_id):
    from mc_rl.phase2_dagger.train import train as run_train

    run = Path(run)
    round_dir = run / round_id
    gate = read_json(round_dir / "data/train_gate.json")
    formal = run / "locks/formal.json"
    if formal.exists():
        import hashlib
        from collections import Counter
        spec = read_json(formal)
        if (not spec["mixed_rollin"] or spec["config"] != TRAIN_BUDGET
                or file_sha(WEIGHTS) != CHECKPOINT_SHA256):
            raise ValueError("formal training configuration mismatch")
        for name in ("dagger.npz", "manifest.json"):
            raw = (round_dir / "data" / name).read_bytes()
            if name.endswith(".json"):
                raw = raw.replace(b"\r\n", b"\n")
            if hashlib.sha256(raw).hexdigest() != spec["sha256"][name]:
                raise ValueError("changed approved input: " + name)
        rows = read_json(round_dir / "data/manifest.json")["rows"]
        if Counter(r["origin"] for r in rows) != spec["origins"]:
            raise ValueError("correction sources changed")
        return run_train(run, round_dir, spec["dagger_loss_weight"])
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


def evaluate(run, round_id, baseline_only=False):
    from mc_rl.phase2_dagger.evaluate import run_baseline_regression, run_paired

    run = Path(run)
    require_shared_budget(run)
    round_dir = run / round_id
    if baseline_only:
        return run_baseline_regression(run, round_dir)
    return run_paired(run, round_dir)


def report(run, round_id):
    import sqlite3
    from collections import Counter

    run = Path(run)
    rnd = run / round_id

    def saved(path):
        return read_json(path) if path.is_file() else None

    collection = []
    if (run / "budget.sqlite").is_file():
        uri = (run / "budget.sqlite").resolve().as_uri() + "?mode=ro"
        with sqlite3.connect(uri, uri=True) as db:
            db.row_factory = sqlite3.Row
            collection = [dict(x) for x in db.execute(
                "SELECT id, seed, status, macros, ticks, wall_seconds, error "
                "FROM launches WHERE kind = 'collect' ORDER BY id")]
    collection_receipts = [read_json(p) for p in sorted((rnd / "collection").glob("seed_*.json"))]
    evaluation = []
    for p in sorted((rnd / "eval/minerl").glob("*/seed_*/seed_*.launch.json")):
        evaluation.append(dict(read_json(p), arm=p.parent.parent.name))
    inherited = budget_verify(run)
    spent = dict(decisions=sum(x["macros"] for x in collection), episodes=len(collection))
    used = {key: inherited["inherited_training"][key] + spent[key] for key in spent}
    balance = {key: max(0, limit - used[key]) for key, limit in GLOBAL_TRAINING_BUDGET.items()}
    paired = saved(rnd / "eval/minerl/paired_summary.json")
    m13_regression = saved(rnd / "eval/minerl/m13_regression.json")
    result = dict(
        budget=inherited,
        active_training_used=used,
        remaining_for_dapg=balance if all(r["status"] != "precharged" for r in collection) else None,
        collection=dict(spent, game_ticks=sum(x["ticks"] for x in collection),
                        launches=collection, receipts=collection_receipts,
                        expert_macros=sum(r["expert_macros"] for r in collection_receipts),
                        queries=sum(r["queries"] for r in collection_receipts),
                        statuses=dict(Counter(x["status"] for x in collection))),
        evaluation=dict(decisions=sum(x["macro_decisions"] for x in evaluation),
                        episodes=sum(x["real_launches"] for x in evaluation), launches=evaluation),
        historical_accounting=saved(run / "locks/shared_training_budget.json"),
        train_gate=saved(rnd / "data/train_gate.json"),
        agent2_admission=saved(rnd / "data/agent2_admission.json"),
        offline=saved(rnd / "conditional/offline_metrics.json"),
        paired=paired,
        m13_regression=m13_regression,
        accepted_baseline="CBC1.1 + M1.3",
        formal_training=saved(run / "locks/formal.json"),
        baseline_evaluation="round_01/eval/minerl/baseline",
        handoff="handoff/phase2_dagger_1_1.md",
    )
    result["decision"] = "promote" if (paired or {}).get("promote") else "keep_cbc1_1"
    write_json(run / "result.json", result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "budget", "collect",
                                            "aggregate", "train", "eval", "report"))
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--round", type=str, default="round_01")
    parser.add_argument("--env", choices=("mock", "minerl"), default="mock")
    parser.add_argument("--offline", action="store_true", default=True)
    parser.add_argument("--verify", action="store_true", default=False)
    parser.add_argument("--approach-cap", type=int)
    parser.add_argument("--baseline-only", action="store_true")
    args = parser.parse_args()
    if args.command == "preflight":
        preflight(args.run, offline=args.offline)
    elif args.command == "budget":
        budget_verify(args.run)
    elif args.command == "collect":
        collect(args.run, args.round, args.env, args.approach_cap)
    elif args.command == "aggregate":
        aggregate(args.run, args.round)
    elif args.command == "train":
        train(args.run, args.round)
    elif args.command == "eval":
        if args.env != "minerl":
            parser.error("paired acceptance requires --env minerl")
        evaluate(args.run, args.round, args.baseline_only)
    elif args.command == "report":
        report(args.run, args.round)


if __name__ == "__main__":
    main()
