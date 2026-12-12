"""Single-checkpoint M1.3 evaluation. No training-side imports."""
from time import monotonic
from collections import Counter

from mc_rl.phase2_dagger.constants import RUN, ROOT, WEIGHTS, M13_HASHES, EVAL_BUDGET
from mc_rl.phase2_dagger.evaluate import (
    read_json, write_json, load_arm, run_arm, file_sha, first_wood, opportunity, _read_macros,
)

OUT = RUN.parent / "phase2_dagger_1_2"
PRIOR = RUN / "round_01"
EVAL = OUT / "eval"
PATHS = dict(cbc=WEIGHTS, dagger11=PRIOR / "conditional/bc.pt", dagger12=OUT / "bc.pt")


def load_dagger12():
    path = PATHS["dagger12"]
    if file_sha(path) != read_json(OUT / "selection.json")["sha256"]:
        raise ValueError("DAgger1.2 fingerprint mismatch")
    return load_arm(path)


def schedule():
    spec = read_json(OUT / "protocol.json")
    seeds = read_json(RUN / "locks/seed_roster.json")
    fresh = spec["held_out"]
    assert not set(fresh).intersection(seeds["excluded"] + seeds["collection"] +
                                       seeds["evaluation"] + spec["collection"])
    assert spec["evaluation_ticks"] == EVAL_BUDGET["ticks_per_world"]
    assert spec["evaluation_macros"] == EVAL_BUDGET["max_macros_per_world"]
    assert spec["manager"] == M13_HASHES
    arms = ["dagger12", "cbc", "dagger11"]
    runs = [(seed, arm, False) for i, seed in enumerate(fresh) for arm in arms[i:] + arms[:i]]
    runs += [(seed, arm, arm != "dagger12") for seed in seeds["evaluation"] for arm in arms]
    return runs


def review(arm, seed, reuse, lock, launch_allowed):
    mapping = dict(cbc="baseline", dagger11="candidate")
    name = "seed_%d" % seed
    folder = (PRIOR / "eval/minerl" / mapping[arm] if reuse else EVAL / arm) / name
    receipt = folder / (name + ".launch.json")
    result = folder / (name + ".json")
    if not receipt.exists():
        if reuse or not launch_allowed:
            raise RuntimeError("Missing evaluation evidence: " + str(receipt))
        agent = load_dagger12() if arm == "dagger12" else load_arm(PATHS[arm])
        print("Starting", arm, seed, flush=True)
        run_arm(folder, seed, agent, arm, EVAL_BUDGET["ticks_per_world"],
                EVAL_BUDGET["max_macros_per_world"], lock, monotonic()+1800)
    rec = read_json(receipt)
    expected = file_sha(RUN / "locks/inputs.json") if reuse else lock
    if (rec["env"], rec["seed"], rec["lock_sha256"]) != ("minerl", seed, expected):
        raise ValueError("Wrong environment, seed or evaluation protocol")
    r = read_json(result)
    evidence = r["environmental_evidence"]
    rows = _read_macros(folder / (name + ".macros.jsonl.gz"))
    wood = first_wood(rows)
    start = opportunity(rows)
    valid = not (r["error"] or r.get("budget_limit") or r["illegal_macros"]) and (
        r["completed_day"] or r["life"] == 0)
    return dict(arm=arm, seed=seed, reuse=reuse, ticks=r["game_ticks"],
                decisions=rec["macro_decisions"], first_wood=wood, wood=wood is not None,
                opportunity=start, early=wood is not None and start is not None and 0 <= wood-start <= 1200,
                placed="table_placed" in evidence, craft=r["complete_craft_chain"],
                sealed="shaft_sealed" in evidence, day=r["completed_day"],
                recovery_events=len(r["recovery_evidence"]), illegal=r["illegal_macros"],
                valid=valid, stop=r["stop"], relocations=sum(
                    b["requested"]["reason"] == "shelter_relocate" for b in rows))


def main(launch_allowed):
    if launch_allowed:
        from survive_day.survive_specs import require_java8
        require_java8()
    config = EVAL / "protocol.json"
    spec = read_json(OUT / "protocol.json")
    hashes = {a: file_sha(p) for a, p in PATHS.items()}
    for arm in ("cbc", "dagger11"):
        assert hashes[arm] == spec["hashes"][PATHS[arm].relative_to(ROOT).as_posix()]
    assert hashes["dagger12"] == read_json(OUT / "selection.json")["sha256"]
    runs = schedule()
    protocol = dict(hashes=hashes, order=[list(r) for r in runs], spec=spec,
                    primary="wood, craft, sealed, survival on matched held-out worlds",
                    historical="development comparison only; no tuning")
    if config.exists() and read_json(config) != protocol:
        raise ValueError("locked protocol changed")
    write_json(config, protocol)
    results = []
    for seed, arm, reuse in runs:
        row = review(arm, seed, reuse, file_sha(config), launch_allowed)
        row["split"] = "held_out" if seed in spec["held_out"] else "dev"
        print(row, flush=True)
        results.append(row)
        write_json(EVAL / "results.json", results)
    totals = {}
    for split in ("held_out", "dev"):
        totals[split] = {}
        for arm in PATHS:
            valid = [r for r in results if r["arm"] == arm and r["split"] == split and r["valid"]]
            totals[split][arm] = dict(valid=len(valid), **{
                k: sum(r[k] for r in valid) for k in ("wood", "early", "placed", "craft", "sealed",
                                                       "day", "ticks", "recovery_events", "illegal")})
    write_json(EVAL / "summary.json", totals)
    worlds = read_json(OUT / "data/worlds.json")
    used = sum(r["macros"] for r in worlds)
    inherited = spec["inherited"]
    decisions, episodes = used + inherited["decisions"], len(worlds) + inherited["episodes"]
    write_json(OUT / "budget.json", dict(
        inherited=inherited, added=dict(decisions=used, episodes=len(worlds),
        queries=sum(r["queries"] for r in worlds), interventions=sum(r["expert_macros"] for r in worlds),
        optimizer_updates=read_json(OUT / "selection.json")["total_updates"]),
        active=dict(decisions=decisions, episodes=episodes),
        remaining=dict(decisions=100000-decisions, episodes=100-episodes),
        evaluation={label: dict(decisions=sum(r["decisions"] for r in results if r["reuse"] == reuse),
                                episodes=sum(r["reuse"] == reuse for r in results))
                    for label, reuse in [("new", False), ("prior", True)]},
        separate_interrupted_hybrid_eval=dict(episodes=2, decisions=2498+188)))
    print(totals)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--minerl", action="store_true")
    main(parser.parse_args().minerl)
