"""Train and evaluate the frozen Phase 1 Conditional BC candidate."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import platform
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from torch.nn import functional as F

from mc_rl.macros import MACROS
from mc_rl.phase0_v2_data import file_sha
from mc_rl.skill_bc import (CONFIG, PACKAGE, SAMPLING, ConditionalBC, FrozenData,
                            read_json, sample_epoch)

DEFAULT_RUN = ROOT / "runs/bc/phase1_skill_bc_v2"
CORE = {
    "goal:gathering", "gathering/harvest", "gathering/pickup",
    "crafting/process_materials", "crafting/make_table", "crafting/place_table",
    "crafting/return_table", "crafting/make_tools",
    "recovery/leave_water", "recovery/restore_air", "recovery/unstick",
    "food/equip", "food/consume", "shelter/site", "shelter/dig", "shelter/seal",
}
DEPLOYED_GOALS = {"goal:navigation", "goal:gathering", "goal:hunting", "goal:shelter"}
KEY_ACTIONS = {"chop", "attack", "craft_planks", "craft_stick", "craft_table", "place_table",
               "craft_pickaxe", "craft_sword", "equip_meat", "eat", "dig_down", "seal_above",
               "craft_torch", "place_torch", "craft_furnace", "place_furnace", "smelt_meat"}


def write_json(path, value, *, freeze=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    if freeze and path.exists():
        if read_json(path) != json.loads(json.dumps(value)):
            raise ValueError("frozen configuration changed: " + str(path))
        return
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n",
                   encoding="utf-8")
    tmp.replace(path)


def prepare(run, source):
    routes = read_json(run / "routes.json")
    data = FrozenData(source)
    vocab = data.conditions(routes)
    names = {info["id"]: name for name, info in vocab.items()}
    supported_core = sorted(name for name in CORE if name in vocab and
                            vocab[name]["train"] and vocab[name]["validation"])
    write_json(run / "config.json", {**CONFIG, "core_selection": supported_core,
                                   "order": ["world_macro_top1", "core_nll", "earlier_epoch"]},
               freeze=True)
    write_json(run / "sampling.json", {**SAMPLING, "skill_order": list(SAMPLING["skill_targets"])},
               freeze=True)
    write_json(run / "condition_map.json",
               {"conditions": vocab, "runtime_coarse": sorted(DEPLOYED_GOALS),
                "cross_skill_gathering": "explicit wood task or consecutive navigation into a wood harvest"},
               freeze=True)
    entries = {}
    for name, info in vocab.items():
        train, validation = [sum(info[side].values()) for side in ("train", "validation")]
        status = ("rules" if train == 0 else
                  "limited" if validation < routes["trial"]["min_validation"] else "eligible")
        entries[name] = dict(id=info["id"], status=status, train_rows=train,
                             validation_rows=validation, worlds=info["worlds"])
    write_json(run / "dispatch.json", {"schema_version": "phase1.v2", "conditions": entries,
                                      "condition_map_sha256": file_sha(run / "condition_map.json")},
               freeze=True)
    return data, routes, vocab, names, supported_core


def sampling(run, data, vocab, epoch):
    seq, report = sample_epoch(data.rows["train"], data.eligible["train"], vocab, epoch)
    folder = run / "sampling"
    folder.mkdir(exist_ok=True)
    path = folder / ("epoch_%02d.npy" % epoch)
    if path.exists():
        if not np.array_equal(np.load(path, allow_pickle=False), seq):
            raise ValueError("sampling sequence no longer replays")
    else:
        with path.with_suffix(".tmp").open("wb") as handle:
            np.save(handle, seq, allow_pickle=False)
        path.with_suffix(".tmp").replace(path)
    report["sequence_sha256"] = file_sha(path)
    write_json(path.with_suffix(".json"), report, freeze=True)
    return seq, report


def seed_model(names):
    torch.manual_seed(CONFIG["seed"])
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    return ConditionalBC(len(names)).cpu()


def fingerprints(run, data):
    return {"data": PACKAGE, "macros": data.schema["macros_sha256"],
            "columns": data.schema["columns_sha256"], **{
                name: file_sha(run / (name + ".json")) for name in
                ("config", "sampling", "condition_map", "routes", "dispatch")}}


def preflight(run, source):
    data, routes, vocab, names, _ = prepare(run, source)
    seq, sample = sampling(run, data, vocab, 1)
    missing = DEPLOYED_GOALS - sample["condition"].keys()
    if missing:
        raise ValueError("deployed conditions absent from real sample: " + str(missing))
    indices = np.unique(np.r_[np.arange(16),
        [np.flatnonzero(seq[:, 1] == vocab[goal]["id"])[0] for goal in sorted(DEPLOYED_GOALS)]])
    model = seed_model(names)
    obs, conditions, labels = data.batch("train", seq[indices], names, routes, "cpu")
    logits = model(obs, conditions)
    if (obs["vec"].shape[-1] != 67 or obs["mask"].shape != logits.shape
            or logits.shape[-1] != 33 or not obs["mask"].gather(1, labels[:, None]).all()):
        raise ValueError("preflight tensor or label mismatch")
    loss = F.cross_entropy(logits, labels)
    loss.backward()
    if not torch.isfinite(loss) or not all(p.grad is not None and
            torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError("nonfinite training smoke test")
    receipt = dict(fingerprints=fingerprints(run, data), seed=CONFIG["seed"],
                   environment=dict(python=platform.python_version(), platform=platform.platform(),
                                    torch=str(torch.__version__), numpy=np.__version__, device="cpu"),
                   rows={side: len(rows) for side, rows in data.rows.items()},
                   worlds={side: sorted({row.world for row in rows}) for side, rows in data.rows.items()},
                   sampled=sample, loss=float(loss), batch=len(indices), optimizer_updates=0)
    write_json(run / "preflight.log", receipt)
    print("preflight passed", receipt["rows"], "rows sampled", len(seq), "loss", float(loss),
          "coarse", {goal: sample["condition"][goal] for goal in sorted(DEPLOYED_GOALS)}, flush=True)


@torch.inference_mode()
def validate(model, data, names, vocab, routes, core):
    rows = data.rows["validation"]
    fine = np.array([(i, vocab[r.fine]["id"]) for i, r in enumerate(rows)], dtype=np.int64)
    coarse = np.array([(i, vocab[r.coarse]["id"]) for i, r in enumerate(rows)
                      if r.coarse and r.coarse in data.eligible["validation"][i]], dtype=np.int64)
    groups = defaultdict(lambda: [0, 0, 0.0])
    core_worlds = defaultdict(lambda: [0, 0, 0.0])

    def add(group, hit, loss):
        group[0] += 1
        group[1] += int(hit)
        group[2] += float(loss)

    for view, seq in (("fine_original", fine), ("coarse_deployment", coarse)):
        for start in range(0, len(seq), CONFIG["batch_size"]):
            part = seq[start:start + CONFIG["batch_size"]]
            obs, conditions, labels = data.batch("validation", part, names, routes, "cpu")
            if view == "fine_original":
                # Original validation includes all frozen rows, with the original legal mask.
                obs["mask"] = torch.from_numpy(data.arrays["validation"]["mask"][part[:, 0]])
            logits = model(obs, conditions)
            nll = F.cross_entropy(logits, labels, reduction="none").tolist()
            hits = (logits.argmax(dim=1) == labels).tolist()
            for (i, cid), hit, loss in zip(part, hits, nll):
                row, name = rows[i], names[cid]
                for key in ((view, "all"), (view, row.origin), (view, name),
                            (view, name, row.origin), (view, name, row.world)):
                    add(groups[key], hit, loss)
                action = MACROS[row.action]
                if action in KEY_ACTIONS:
                    add(groups[(view, name, "action", action)], hit, loss)
                    add(groups[(view, "action", action)], hit, loss)
                # Avoid counting a physical row twice in the selection set.
                if name in core and (view == "fine_original" or row.fine not in core):
                    add(core_worlds[row.world], hit, loss)

    def result(values):
        return {"/".join(key) if isinstance(key, tuple) else key:
                dict(rows=n, hits=hits, top1=hits / n, nll=loss / n)
                for key, (n, hits, loss) in values.items()}

    total = sum(n for n, _, _ in core_worlds.values())
    return dict(groups=result(groups), core_worlds=result(core_worlds), core_rows=total,
                core_world_macro_top1=float(np.mean([hits / n for n, hits, _ in core_worlds.values()])),
                core_nll=sum(loss for _, _, loss in core_worlds.values()) / total)


def save_pt(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    temp.replace(path)


def train(run, source):
    import fcntl
    output = run / "conditional"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "training.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        train_locked(run, source, output)


def train_locked(run, source, output):
    data, routes, vocab, names, core = prepare(run, source)
    binding = fingerprints(run, data)
    if read_json(run / "preflight.log")["fingerprints"] != binding:
        raise ValueError("preflight does not bind the training inputs")
    model = seed_model(names)
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
    history, updates, elapsed = [], 0, 0.0
    for path in sorted(output.glob("epoch_*.pt")):
        cp = torch.load(path, map_location="cpu", weights_only=True)
        if cp["fingerprints"] != binding or cp["epoch"] != len(history) + 1:
            raise ValueError("cannot resume mismatched or incomplete checkpoint series")
        if cp["report"]["sampling"]["sequence_sha256"] != file_sha(
                run / "sampling" / ("epoch_%02d.npy" % cp["epoch"])):
            raise ValueError("checkpoint sequence fingerprint changed")
        history.append(cp["report"])
    if history:
        model.load_state_dict(cp["model"])
        optimizer.load_state_dict(cp["optimizer"])
        torch.set_rng_state(cp["rng"])
        updates, elapsed = cp["updates"], cp["elapsed_seconds"]
    for epoch in range(len(history) + 1, CONFIG["epochs"] + 1):
        start = monotonic()
        seq, sample = sampling(run, data, vocab, epoch)
        model.train()
        summed_loss = 0.0
        for offset in range(0, len(seq), CONFIG["batch_size"]):
            obs, conditions, labels = data.batch("train", seq[offset:offset + CONFIG["batch_size"]],
                                                  names, routes, "cpu")
            if not obs["mask"].gather(1, labels[:, None]).all():
                raise ValueError("invalid effective training label")
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(obs, conditions), labels)
            if not torch.isfinite(loss):
                raise ValueError("nonfinite training loss")
            loss.backward()
            optimizer.step()
            summed_loss += float(loss.detach()) * len(labels)
            updates += 1
        validation = validate(model.eval(), data, names, vocab, routes, core)
        elapsed += monotonic() - start
        report = dict(epoch=epoch, updates=updates, elapsed_seconds=elapsed,
                      sampling=sample, train_nll=summed_loss / len(seq), validation=validation)
        history.append(report)
        save_pt(output / ("epoch_%02d.pt" % epoch),
                dict(epoch=epoch, updates=updates, elapsed_seconds=elapsed, fingerprints=binding,
                     init_seed=CONFIG["seed"], conditions=names, model=model.state_dict(),
                     optimizer=optimizer.state_dict(), rng=torch.get_rng_state(), report=report))
        publish_history(output, history, binding)
        print("epoch", epoch, "updates", updates, "seconds", round(elapsed, 1),
              "core", validation["core_world_macro_top1"], flush=True)
    publish_history(output, history, binding)


def publish_history(output, history, binding):
    def rank(row):
        metrics = row["validation"]
        return -metrics["core_world_macro_top1"], metrics["core_nll"], row["epoch"]

    selected = min(history, key=rank)
    source = output / ("epoch_%02d.pt" % selected["epoch"])
    cp = torch.load(source, map_location="cpu", weights_only=True)
    save_pt(output / "bc.pt", {key: cp[key] for key in
                             ("model", "epoch", "updates", "fingerprints", "conditions", "init_seed")})
    tmp = output / "train.tmp"
    # Detailed validation slices remain in per-epoch checkpoints and selected metrics.
    tmp.write_text("".join(json.dumps({**row, "validation": {key: value for key, value in
                   row["validation"].items() if key not in ("groups", "core_worlds")}}) + "\n"
                   for row in history), encoding="utf-8")
    tmp.replace(output / "train.jsonl")
    write_json(output / "offline_metrics.json", dict(selected=selected["epoch"],
               completed_epochs=len(history), updates=history[-1]["updates"],
               elapsed_seconds=history[-1]["elapsed_seconds"], fingerprints=binding,
               checkpoint_sha256=file_sha(output / "bc.pt"), validation=selected["validation"]))


def eval_binding(run):
    paths = ("conditional/bc.pt", "config.json", "condition_map.json", "dispatch.json",
             "routes.json", "sampling.json", "protocol.json")
    return {**{name: file_sha(run / name) for name in paths}, **{
        name: file_sha(ROOT / name) for name in ("mc_rl/skill_bc.py", "mc_rl/skill_agent.py",
                                                 "mc_rl/survival_manager.py", "scripts/phase1_skill_bc.py")}}


def evaluation_protocol(run, source):
    from survive_day.constants import EVAL_SEEDS
    # Predeclared seed range lies outside all historical course/demo ranges.
    protocol = dict(pov_size=64, action_repeat=1, deterministic=True, detector=None,
                    training=dict(decisions=0, episodes=0),
                    development=dict(seeds=[91031311, 91031323, 91031347], start_tick=0, end_tick=13000),
                    holdout=dict(seeds=[91031383, 91031397, 91031409], start_tick=0, end_tick=23800),
                    smoke=dict(seeds=[91031001], start_tick=0, end_tick=1100))
    reserved = set(EVAL_SEEDS)
    for line in (source / "trajectories.jsonl").read_text(encoding="utf-8").splitlines():
        reserved.add(json.loads(line)["seed"])
    reserved.update(read_json(source / "exclusions.json")["seeds"])
    seeds = [seed for kind in ("development", "holdout", "smoke") for seed in protocol[kind]["seeds"]]
    if len(set(seeds)) != len(seeds) or reserved.intersection(seeds):
        raise ValueError("evaluation seed overlaps a reserved seed")
    write_json(run / "protocol.json", protocol, freeze=True)
    return protocol


def load_agent(run):
    from mc_rl.models import to_tensors
    from mc_rl.skill_agent import Dispatch, SkillAgent
    torch.set_num_threads(2)
    root = run / "conditional"
    metrics = read_json(root / "offline_metrics.json")
    if metrics["completed_epochs"] != CONFIG["epochs"]:
        raise ValueError("candidate has not completed the fixed training run")
    if metrics["checkpoint_sha256"] != file_sha(root / "bc.pt"):
        raise ValueError("candidate weight fingerprint mismatch")
    for name in ("config", "sampling", "condition_map", "routes", "dispatch"):
        if metrics["fingerprints"][name] != file_sha(run / (name + ".json")):
            raise ValueError("candidate configuration fingerprint mismatch: " + name)
    cp = torch.load(root / "bc.pt", map_location="cpu", weights_only=True)
    model = ConditionalBC(len(cp["conditions"]))
    model.load_state_dict(cp["model"])
    model.eval()
    ids = {name: cid for cid, name in cp["conditions"].items()}

    @torch.inference_mode()
    def policy(obs, condition):
        batch = to_tensors({key: value[None] for key, value in obs.items()}, "cpu")
        return model(batch, torch.tensor([ids[condition]], dtype=torch.long))[0].numpy()

    dispatch = Dispatch.load(run / "dispatch.json")
    if {name: entry["id"] for name, entry in dispatch.conditions.items()} != ids:
        raise ValueError("model and dispatch condition IDs differ")
    return SkillAgent(policy, detector=None, dispatch=dispatch, routes=read_json(run / "routes.json"))


def transition_events(before, after):
    state, new = before["state"], after["state"]
    action, evidence = before["action"], after["evidence"]

    def delta(key):
        if new.get(key) is None or state.get(key) is None:
            return 0
        return new[key] - state[key]

    events = [name for key, name in (
        ("log", "wood"), ("planks", "planks"), ("stick", "sticks"), ("crafting_table", "table"),
        ("wooden_pickaxe", "pickaxe"), ("wooden_sword", "sword"), ("coal", "coal"),
        ("torch", "torch"), ("furnace", "furnace"), ("cooked", "cooked_meat"))
        if delta(key) > 0]
    if evidence.get("placement_consumed"):
        placement = {"place_table": "table_placed", "place_torch": "torch_placed",
                     "place_furnace": "furnace_placed"}.get(action)
        if placement:
            events.append(placement)
        if action == "seal_above" and evidence["three_deep"] and new["sky"] is False:
            events.append("shaft_sealed")
    if action == "eat" and state["hand"] in new and delta(state["hand"]) < 0 and delta("food") > 0:
        # Consumed raw meats can increase food even if poisoning follows later.
        events.append("meal")
    if before["executed"].skill_id == "hunting" and delta("meat") > 0:
        events.append("hunt_meat")
    if delta("air") > 0:
        events.append("air_recovered")
    if state["pos"] is not None and new["pos"] is not None:
        distance = sum((b - a) ** 2 for a, b in zip(state["pos"], new["pos"])) ** 0.5
        if distance >= 0.15:
            events.append("displacement")
    if action in ("equip_pickaxe", "equip_sword") and state["hand"] != new["hand"]:
        events.append("tool_equipped")
    return events


SKILL_EVENTS = {
    "navigation": {"displacement"}, "gathering": {"wood", "coal"},
    "crafting": {"planks", "sticks", "table", "table_placed", "pickaxe", "sword", "torch",
                 "torch_placed", "furnace", "furnace_placed", "tool_equipped"},
    "food": {"meal", "cooked_meat"}, "hunting": {"hunt_meat"}, "combat": set(),
    "recovery": {"air_recovered", "displacement"},
    "shelter": {"shaft_sealed"}, "survival": {"completed_day"},
}


def summarize_episode(logs):
    from dataclasses import asdict
    skills = {name: dict(opportunities=0, boundaries=0, bc_calls=0, bc_selected=0,
                         bc_executed=0, controller_executed=0, success_opportunities=0,
                         uncertain_opportunities=0, failures=Counter(),
                         phases=Counter(), conditions=Counter())
              for name in SKILL_EVENTS}
    events, opportunities = [], []
    opportunity = None
    for a, b in zip(logs, logs[1:]):
        requested = a["requested"]
        skill = requested.skill_id
        stat = skills[skill]
        if opportunity is None or opportunity["skill"] != skill:
            opportunity = dict(skill=skill, start_tick=a["tick"], end_tick=b["tick"],
                               bc_calls=0, bc_executed=0, evidence=[], failure_reasons=[])
            opportunities.append(opportunity)
            stat["opportunities"] += 1
        opportunity["end_tick"] = b["tick"]
        stat["boundaries"] += 1
        stat["phases"][requested.phase_id] += 1
        if a.get("candidate_condition"):
            stat["conditions"][a["candidate_condition"]] += 1
        for field, value in (
                ("bc_calls", a.get("bc_called")), ("bc_selected", a.get("bc_selected")),
                ("bc_executed", a.get("source") == "bc" and a["emitted_steps"]),
                ("controller_executed", a.get("source") != "bc" and a["emitted_steps"])):
            if value:
                stat[field] += 1
                if field in opportunity:
                    opportunity[field] += 1
        if b.get("previous_result", {}).get("failure") or a.get("interrupted"):
            reason = a.get("interrupted") or b["requested"].reason
            opportunity["failure_reasons"].append(reason)
            stat["failures"][reason] += 1
        for name in transition_events(a, b):
            if name in SKILL_EVENTS[skill]:
                opportunity["evidence"].append(name)
            events.append(dict(event=name, tick=b["tick"], action=a["action"], source=a["source"],
                               condition=a.get("actual_condition"), route=asdict(a["executed"])))
    for record in opportunities:
        stat = skills[record["skill"]]
        if record["evidence"]:
            stat["success_opportunities"] += 1
        elif not record["failure_reasons"]:
            stat["uncertain_opportunities"] += 1
    return skills, events, opportunities


def run_episode(run, kind, split, seed, cap, agent, binding, repeat):
    import gzip
    from dataclasses import asdict, is_dataclass
    from survive_day import make_env
    from survive_day.constants import DAY_COMPLETION_STEPS
    from survive_day.eval import AgentEnvView
    from mc_rl.mock_env import MockSurviveEnv

    def serial(value):
        if is_dataclass(value):
            return asdict(value)
        if isinstance(value, np.ndarray):
            return value.tolist()
        if isinstance(value, np.generic):
            return value.item()
        raise TypeError(type(value).__name__)

    output = run / "eval" / split
    output.mkdir(parents=True, exist_ok=True)
    base = output / ("seed_%s" % seed)
    ledger = base.with_suffix(".launch.json")
    if kind == "minerl" and ledger.exists():
        stale = base.with_suffix(".json")
        if stale.exists():
            old = read_json(stale)
            if old["binding"] != binding:
                raise ValueError("completed evaluation belongs to another candidate")
            return old
        raise ValueError("launch was already charged; inspect its ledger and trace: " + str(ledger))
    receipt = dict(seed=seed, env=kind, split=split, start_tick=0, end_tick=cap,
                   binding=binding, real_launches=int(kind == "minerl"), wrapper_calls=0,
                   bc_macros=0, game_ticks=0, status="launching")
    write_json(ledger, receipt)
    start = monotonic()
    steps = tick = 0
    env = None
    frames, frame_ticks = [], []
    try:
        env = (make_env(seed, action_repeat=repeat, strip_reward=True, resolution=(64, 64))
               if kind == "minerl" else MockSurviveEnv(seed=seed, action_repeat=repeat, privileged=False))
        view = AgentEnvView(env)
        raw = env.reset()
        if raw["pov"].shape != (64, 64, 3):
            raise ValueError("unexpected course POV resolution")
        done = False
        info = {}
        with gzip.open(base.with_suffix(".steps.jsonl.gz"), "wt", encoding="utf-8") as replay:
            while not done and tick < cap:
                observed = len(agent.boundaries) if agent._env is view else 0
                action = agent(raw, view, tick=tick)
                if len(agent.boundaries) > observed:
                    frames.append(raw["pov"].copy())
                    frame_ticks.append(tick)
                if action is None:
                    break
                action_record = dict(tick=tick, macro=len(agent.boundaries) - 1, native=action)
                raw, _, done, info = env.step(action)
                steps += 1
                tick = int(info.get("episode_steps", steps * repeat))
                replay.write(json.dumps(action_record, default=serial, separators=(",", ":")) + "\n")
                if steps % 1000 == 0:
                    write_json(ledger, dict(receipt, wrapper_calls=steps, game_ticks=tick, status="running"))
        if not agent._ended:
            agent(raw, view, tick=tick, terminal=True)
        logs = agent.boundaries
        with gzip.open(base.with_suffix(".macros.jsonl.gz"), "wt", encoding="utf-8") as trace:
            for row in logs:
                trace.write(json.dumps(row, default=serial, separators=(",", ":")) + "\n")
        np.savez_compressed(base.with_suffix(".pov.npz"), ticks=np.asarray(frame_ticks), pov=np.asarray(frames))
        skills, events, opportunities = summarize_episode(logs)
        life = float(info.get("life", 0))
        alive = life > 0 and bool(info.get("alive", True))
        completed = alive and int(info.get("survival_steps", tick)) >= DAY_COMPLETION_STEPS
        if completed:
            events.append(dict(event="completed_day", tick=tick, source="environment"))
            if skills["survival"]["opportunities"]:
                skills["survival"]["success_opportunities"] += 1
        result = dict(receipt, status="complete", elapsed_seconds=monotonic() - start,
                      wrapper_calls=steps, game_ticks=tick, macro_decisions=sum(s["boundaries"] for s in skills.values()),
                      bc_macros=sum(s["bc_executed"] for s in skills.values()),
                      alive=alive, life=life, food=float(info.get("food", 0)), completed_day=completed,
                      first_wood_tick=next((row["tick"] for row in events if row["event"] == "wood"), None),
                      skills=skills, events=events, opportunities=opportunities)
        write_json(base.with_suffix(".json"), result)
        write_json(ledger, {key: result[key] for key in receipt})
        print(split, seed, "ticks", tick, "BC macros", result["bc_macros"], "alive", alive,
              "completed day", completed, flush=True)
        return result
    except BaseException as err:
        write_json(ledger, dict(receipt, wrapper_calls=steps, game_ticks=tick,
                                status="failed", error=str(err), elapsed_seconds=monotonic() - start))
        raise
    finally:
        if env is not None:
            env.close()


def evaluate(run, source, kind, split):
    if (kind == "mock") != (split == "smoke"):
        raise ValueError("smoke uses mock; development and holdout use the real course environment")
    protocol = evaluation_protocol(run, source)
    binding = eval_binding(run)
    if split == "holdout" and read_json(run / "lock.json")["binding"] != binding:
        raise ValueError("holdout candidate differs from the locked version")
    agent = load_agent(run)
    phase = protocol[split]
    results, failed = [], []
    for seed in phase["seeds"]:
        base = run / "eval" / split / ("seed_%s" % seed)
        ledger = base.with_suffix(".launch.json")
        if kind == "minerl" and ledger.exists():
            receipt = read_json(ledger)
            if receipt["status"] == "failed":
                # This launch consumed evaluation budget even with a partial trace.
                failed.append(receipt)
                continue
        results.append(run_episode(run, kind, split, seed, phase["end_tick"],
                                   agent, binding, protocol["action_repeat"]))
    skills = {}
    for name in SKILL_EVENTS:
        rows = [r["skills"][name] for r in results]
        fields = ("opportunities", "boundaries", "bc_calls", "bc_selected", "bc_executed",
                  "controller_executed", "success_opportunities", "uncertain_opportunities")
        skills[name] = {key: sum(row[key] for row in rows) for key in fields}
        skills[name]["worlds_with_opportunity"] = sum(row["opportunities"] > 0 for row in rows)
        skills[name]["worlds_without_opportunity"] = len(results) - skills[name]["worlds_with_opportunity"]
        for key in ("failures", "phases", "conditions"):
            total = Counter()
            for row in rows:
                total.update(row[key])
            skills[name][key] = total
    summary = dict(binding=binding, env=kind, split=split, skills=skills,
                   completed_days=sum(r["completed_day"] for r in results),
                   episodes=[{key: r[key] for key in ("seed", "alive", "life", "food",
                              "first_wood_tick", "completed_day", "bc_macros", "game_ticks")} for r in results],
                   failed_launches=failed,
                   costs={key: sum(r.get(key, 0) for r in results + failed) for key in
                          ("real_launches", "wrapper_calls", "macro_decisions", "game_ticks", "elapsed_seconds")},
                   exact_macro_decisions=not failed)
    write_json(run / "eval" / split / "summary.json", summary)
    if split == "smoke" and sum(r["bc_macros"] for r in results) < 2:
        raise ValueError("smoke did not execute BC on multiple macro boundaries")


def lock_candidate(run, source, repair_runtime=False):
    evaluation_protocol(run, source)
    binding = eval_binding(run)
    summary = read_json(run / "eval" / "development" / "summary.json")
    frozen_inputs = [key for key in binding if key.endswith((".json", ".pt"))]
    if any(summary["binding"][key] != binding[key] for key in frozen_inputs):
        raise ValueError("development evidence refers to different weights or frozen inputs")
    smoke = run / "eval" / "smoke" / "summary.json"
    checked = read_json(smoke)
    if checked["binding"] != binding or sum(ep["bc_macros"] for ep in checked["episodes"]) < 2:
        raise ValueError("current candidate code has not passed multi-boundary smoke")
    path = run / "lock.json"
    record = {"binding": binding, "development_binding": summary["binding"],
              "development_summary_sha256": file_sha(run / "eval" / "development" / "summary.json"),
              "smoke_summary_sha256": file_sha(smoke)}
    if repair_runtime:
        previous = read_json(path)
        failures = [read_json(item) for item in (run / "eval" / "holdout").glob("*.launch.json")]
        if (previous.get("runtime_repair") or not failures
                or any(r["status"] != "failed" or "removeprefix" not in r.get("error", "")
                       for r in failures)
                or any(previous["binding"][key] != binding[key] for key in frozen_inputs)):
            raise ValueError("runtime compatibility repair requires the recorded Python 3.8 failure")
        record["runtime_repair"] = {"previous_lock_sha256": file_sha(path),
                                   "previous_binding": previous["binding"],
                                   "failed_seeds": [r["seed"] for r in failures],
                                   "reason": "Python 3.8 equip-prefix removal compatibility"}
    elif path.exists() and read_json(path).get("runtime_repair"):
        record["runtime_repair"] = read_json(path)["runtime_repair"]
    write_json(path, record, freeze=not repair_runtime)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "train", "eval", "lock"))
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--data", type=Path, default=ROOT / "runs/demo/phase0_v2")
    parser.add_argument("--variant", choices=("conditional",), default="conditional")
    parser.add_argument("--env", choices=("mock", "minerl"), default="mock")
    parser.add_argument("--split", choices=("smoke", "development", "holdout"), default="smoke")
    parser.add_argument("--repair-runtime", action="store_true")
    args = parser.parse_args()
    if args.command == "lock":
        lock_candidate(args.run, args.data, args.repair_runtime)
    elif args.command == "eval":
        evaluate(args.run, args.data, args.env, args.split)
    else:
        {"preflight": preflight, "train": train}[args.command](args.run, args.data)


if __name__ == "__main__":
    main()
