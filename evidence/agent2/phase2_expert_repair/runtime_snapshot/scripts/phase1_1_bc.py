"""Phase 1.1 B. Fine-tune the fixed Conditional BC and evaluate with Manager A."""
import argparse
from collections import Counter, defaultdict
from dataclasses import replace
import fcntl
import gzip
from importlib.metadata import version
import json
from pathlib import Path
import signal
import sys
from time import monotonic

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from torch.nn import functional as F

from mc_rl.macros import MACROS, MACRO_INDEX
from mc_rl.models import to_tensors
from mc_rl.phase0_v2_data import file_sha
from mc_rl.skill_agent import Dispatch, SkillAgent
from mc_rl.skill_bc import PACKAGE, ConditionalBC, FrozenData, read_json, route_mask
from scripts.phase1_1_manager import episode, wall_timeout, dump_line
from scripts.phase1_skill_bc import save_pt, write_json

RUN = ROOT / "runs/bc/phase1_1_bc"
MANAGER = ROOT / "runs/bc/phase1_1_manager"
DATA = ROOT / "runs/demo/phase0_v2"
OLD = ROOT / "runs/bc/phase1_skill_bc_v2"
WEIGHTS = OLD / "conditional/bc.pt"
SOURCE_SHA = "6ab01d8e523fcef935240fd75b760bc86458304d94377e8ac6f88b498c61d883"
MANAGER_COMMIT = "02b471d91696e6d1cfb61db284ebd4ed187ac511"
A_HASHES = {"interface.json": "d539a87948b118183aae14001322794abf880adb693dae30ba47674ef9728e47",
            "routes.json": "fd2dce0e71b0f53ec6d8e6549d6013d5fdd486ec9b831b111c65476743cfd5ee",
            "lock.json": "68f199418dbb5e4cdc5c3f0a1f195f48e166654905862c9a9a1d5d34e50d5bc9"}
QUOTAS = dict(navigation=1800, gathering=1380, crafting=720, recovery=840, shelter=600,
              food=360, survival=180, hunting=60, combat=60)
CONFIG = dict(seed=3303, epochs=6, max_updates=282, batch=128, lr=5e-5, optimizer="Adam",
              loss="masked_cross_entropy", class_weight=1, device="cpu", init=SOURCE_SHA,
              manager=MANAGER_COMMIT, train_game_decisions=0, train_game_episodes=0)
MOVING = {"forward", "forward_jump"}
BIG_TURN = {"turn_left_big", "turn_right_big"}
COARSE = {
    "goal:gathering": dict(approach=400, pickup=350, harvest=250),
    "goal:navigation": dict(moving=500, big_turn=300, other=200),
}
PROTOCOL = dict(pov_size=64, detector=None, greedy=True, action_repeat=1,
                training=dict(decisions=0, episodes=0),
                minerl=dict(seeds=[91031521, 91031537, 91031551], ticks_per_world=23800,
                            max_starts=3, max_ticks=71400, max_macros=8925, wall_seconds=3600, instances=1),
                mock=dict(seeds=[91031001], ticks_per_world=1100))
WEIGHTING = dict(gather=0.35, navigation=0.20, craft=0.15, recovery=0.15, shelter=0.15)
CORE = {
    "gather": ("goal:gathering/search", "goal:gathering/approach", "goal:gathering/harvest", "goal:gathering/pickup"),
    "navigation": ("goal:navigation/forward", "goal:navigation/forward_jump"),
    "craft": ("crafting/process_materials", "crafting/make_table", "crafting/place_table", "crafting/make_tools"),
    "recovery": ("recovery/leave_water", "recovery/restore_air", "recovery/unstick"),
    "shelter": ("goal:shelter", "shelter/dig", "shelter/seal"),
}
PRESERVE = {"gathering/harvest": (378, 388), "crafting/place_table": (30, 32),
            "meal": (24, 27)}


def manager_contract(manager):
    if {name: file_sha(manager / name) for name in A_HASHES} != A_HASHES:
        raise ValueError("A input differs from its accepted freeze")
    for name, fingerprint in read_json(manager / "lock.json")["files"].items():
        path = (ROOT if "/" in name else manager) / name
        if file_sha(path) != fingerprint:
            raise ValueError("A runtime input changed: " + name)
    interface = read_json(manager / "interface.json")
    if (interface["contract_version"] != "phase1.1.v1" or interface["macro_table"] != list(MACROS)
            or interface["data_sha256"] != PACKAGE or interface["checkpoint_sha256"] != SOURCE_SHA
            or file_sha(WEIGHTS) != SOURCE_SHA
            or file_sha(OLD / "condition_map.json") != interface["condition_map_sha256"]):
        raise ValueError("A/Phase 1 contract differs")
    return interface, read_json(manager / "routes.json")


def assert_seed_isolation(data, manager):
    from survive_day.constants import EVAL_SEEDS
    reserved = set(EVAL_SEEDS) | data.reserved_seeds
    for path in (OLD / "protocol.json", manager / "protocol.json"):
        for spec in read_json(path).values():
            if isinstance(spec, dict):
                reserved.update(spec.get("seeds", []))
    seeds = PROTOCOL["minerl"]["seeds"]
    if len(set(seeds)) != 3 or reserved.intersection(seeds):
        raise ValueError("evaluation seeds overlap a frozen experiment")


def validation_rows(data, vocab):
    for i, row in enumerate(data.rows["validation"]):
        for condition in data.eligible["validation"][i]:
            stage = row.fine.split("/")[1]
            groups = [condition]
            if condition == "goal:gathering":
                groups.append(condition + "/" + stage)
            if condition == "goal:navigation":
                groups.append(condition + "/" + MACROS[row.action])
            if condition == row.fine and condition in ("food/equip", "food/consume"):
                groups.append("meal")
            yield i, vocab[condition]["id"], groups


def prepare(run, source, manager):
    interface, routes = manager_contract(manager)
    data = FrozenData(source)
    assert_seed_isolation(data, manager)
    for side, rows in data.rows.items():
        data.rows[side] = [replace(row, coarse="") if row.coarse == "goal:shelter"
                           and row.fine != "shelter/site" else row for row in rows]
    vocab = data.conditions(routes)
    ids = {k: v["id"] for k, v in vocab.items()}
    if ids != {k: v["id"] for k, v in interface["conditions"].items()}:
        raise ValueError("condition IDs differ from the A interface")
    sample_rules = dict(skill_targets=QUOTAS, skill_order=list(QUOTAS), coarse_targets=COARSE,
        hierarchy=["skill", "condition_slice", "original_phase", "world", "window", "physical_row"],
        phase_weight="sqrt(frozen_train_rows)", repeat_max=4, rare_stage_max_rows=5,
        rare_stage_repeat_max=2, verify_cap=150, overflow=["navigation", "gathering", "recovery"],
        shelter_coarse_source=["shelter/site"], shelter_dig_seal="fine diagnostic; rules in A",
        hunting_coarse_every_other_draw=True)
    points = list(validation_rows(data, vocab))
    expected = defaultdict(list)
    worlds = defaultdict(set)
    for i, _, groups in points:
        for key in groups:
            expected[key].append(i)
            worlds[key].add(data.rows["validation"][i].world)
    criteria = {group: {part: {"rows": len(expected[part]), "worlds": sorted(worlds[part]),
                               "scored": len(expected[part]) >= 10 and len(worlds[part]) >= 2}
                        for part in parts} for group, parts in CORE.items()}
    write_json(run / "config.json", {**CONFIG, "core_weights": WEIGHTING, "core": criteria,
              "preserve": PRESERVE, "early_stop": "two epochs without improving a qualified candidate, >=3"},
              freeze=True)
    write_json(run / "condition_map.json", {"conditions": vocab, "runtime": interface["runtime"],
               "source": "FrozenData path,row; original task one-hot and original phases",
               "shelter_active": ["shelter/site"]}, freeze=True)
    dispatch = {}
    for name, row in vocab.items():
        train, val = (sum(row[side].values()) for side in ("train", "validation"))
        status = interface["conditions"][name]["status"]
        if train == 0:
            status = "rules"
        elif status == "eligible" and val < routes["trial"]["min_validation"]:
            status = "limited"
        dispatch[name] = dict(id=row["id"], status=status, train_rows=train,
                              validation_rows=val, worlds=row["worlds"])
    write_json(run / "dispatch.json", dict(schema_version="phase1.v2", conditions=dispatch,
               condition_map_sha256=file_sha(run / "condition_map.json")), freeze=True)
    Dispatch.load(run / "dispatch.json", condition_map=run / "condition_map.json")
    write_json(run / "sampling.json", sample_rules, freeze=True)
    write_json(run / "protocol.json", PROTOCOL, freeze=True)
    return data, routes, vocab, points, criteria


def draw_epoch(data, vocab, epoch):
    """Draw once from a shared physical population with deterministic per-slice budgets."""
    rows, allowed = data.rows["train"], data.eligible["train"]
    stage_counts = Counter(row.fine for row in rows)
    caps = np.array([2 if stage_counts[r.fine] <= 5 else 4 for r in rows])
    initial_caps = caps.copy()
    sqrt = {key: value ** 0.5 for key, value in stage_counts.items()}
    rng = np.random.default_rng(np.random.SeedSequence([CONFIG["seed"], epoch]))
    credited, by_slice, shortages, reassigned = Counter(), Counter(), {}, Counter()
    pools = defaultdict(lambda: defaultdict(lambda: defaultdict(lambda: defaultdict(list))))
    table = []
    for i, row in enumerate(rows):
        for name in allowed[i]:
            if name == row.fine:
                if row.fine == "shelter/site":
                    continue
                bucket = "verify" if name == "shelter/verify" else "fine:" + row.skill
            elif name == "goal:gathering":
                stage = row.fine.split("/")[1]
                bucket = name + ":" + ("approach" if row.skill == "navigation" else stage)
            elif name == "goal:navigation":
                a = MACROS[row.action]
                bucket = name + ":" + ("moving" if a in MOVING else "big_turn" if a in BIG_TURN else "other")
            else:
                bucket = name
            pools[bucket][row.fine][row.world][row.path].append((i, name))

    def choose(keys, weights=None):
        keys = sorted(keys)
        if weights is None:
            return keys[rng.integers(len(keys))]
        p = np.array([weights[k] for k in keys])
        return keys[rng.choice(len(keys), p=p / p.sum())]

    def draw(bucket):
        phases = pools[bucket]
        while phases:
            phase = choose(phases, sqrt)
            worlds = phases[phase]
            world = choose(worlds)
            windows = worlds[world]
            path = choose(windows)
            candidates = windows[path]
            pos = rng.integers(len(candidates))
            i, condition = candidates[pos]
            selected = caps[i] > 0
            if selected:
                caps[i] -= 1
                credited[rows[i].skill] += 1
                by_slice[bucket] += 1
                table.append((i, vocab[condition]["id"]))
            if caps[i] == 0:
                candidates[pos] = candidates[-1]
                candidates.pop()
                if not candidates:
                    del windows[path]
                if not windows:
                    del worlds[world]
                if not worlds:
                    del phases[phase]
            if selected:
                return True
        return False

    def allocated(bucket, count):
        return sum(1 for _ in range(count) if draw(bucket))

    for name, targets in COARSE.items():
        for category, count in targets.items():
            bucket = name + ":" + category
            got = allocated(bucket, count)
            if got < count:
                shortages[bucket] = count - got
    allocated("goal:shelter", 140)
    allocated("verify", 150)
    for skill, quota in QUOTAS.items():
        left = quota - credited[skill]
        for ordinal in range(left):
            bucket = "fine:" + skill
            if skill == "hunting" and ordinal % 2 == 0 and draw("goal:hunting"):
                continue
            if not draw(bucket):
                break
    deficits = {skill: max(0, quota - credited[skill]) for skill, quota in QUOTAS.items()}
    for source in QUOTAS:
        deficit = deficits[source]
        for _ in range(deficit):
            choices = {key: QUOTAS[key] for key in ("navigation", "gathering", "recovery")}
            while choices:
                dest = choose(choices, choices)
                if draw("fine:" + dest):
                    reassigned[source, dest] += 1
                    break
                del choices[dest]
            if not choices:
                reassigned[source, "shortfall"] += 1
    rng.shuffle(table)
    sequence = np.array(table, dtype=np.int64).reshape(-1, 2)
    names = {v["id"]: k for k, v in vocab.items()}
    uses = Counter(int(i) for i, _ in sequence)
    if any(n > initial_caps[i] for i, n in uses.items()) or by_slice["verify"] > 150:
        raise ValueError("sampling cap exceeded")
    if any(names[int(cid)] not in allowed[int(i)] for i, cid in sequence):
        raise ValueError("sampled an unavailable condition")
    info = {key: Counter(getattr(rows[i], key) for i, _ in sequence)
            for key in ("fine", "world", "origin")}
    info.update(epoch=epoch, rows=len(sequence), unique=len(uses), skill_targets=QUOTAS,
        skill_actual=credited, slices=by_slice, shortages=shortages,
        redistribution=[{"from": a, "to": b, "rows": n} for (a, b), n in reassigned.items()],
        action=Counter(MACROS[rows[i].action] for i, _ in sequence),
        conditions=Counter(names[cid] for _, cid in sequence),
        condition_actions={name: Counter(MACROS[rows[i].action] for i, cid in sequence
                           if names[cid] == name) for name in vocab},
        condition_unique={name: len({int(i) for i, cid in sequence if names[cid] == name})
                          for name in vocab})
    return sequence, info


def sampling(run, data, vocab, epoch):
    sequence, report = draw_epoch(data, vocab, epoch)
    folder = run / "sampling"
    folder.mkdir(exist_ok=True)
    path = folder / ("epoch_%02d.npy" % epoch)
    if path.exists():
        if not np.array_equal(np.load(path, allow_pickle=False), sequence):
            raise ValueError("sampling sequence does not replay")
    else:
        with path.with_suffix(".tmp").open("wb") as stream:
            np.save(stream, sequence, allow_pickle=False)
        path.with_suffix(".tmp").replace(path)
    report["sequence_sha256"] = file_sha(path)
    write_json(path.with_suffix(".json"), report, freeze=True)
    return sequence, report


def training_binding(run, data):
    return {"package": PACKAGE, "starting_checkpoint": SOURCE_SHA, "manager_commit": MANAGER_COMMIT,
            "vector": data.schema["columns_sha256"], "actions": data.schema["macros_sha256"],
            "manager_inputs": A_HASHES, **{name: file_sha(run / (name + ".json")) for name in
                ("config", "condition_map", "dispatch", "sampling", "protocol")}}


def setup_model(vocab, model=None):
    names = {v["id"]: k for k, v in vocab.items()}
    torch.set_num_threads(2)
    torch.manual_seed(CONFIG["seed"])
    torch.use_deterministic_algorithms(True)
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    if checkpoint["epoch"] != 4 or names != checkpoint["conditions"]:
        raise ValueError("frozen checkpoint and condition map differ")
    if model is None:
        model = ConditionalBC(len(names))
    model.load_state_dict(checkpoint["model"], strict=True)
    return model, names


def preflight(run, source, manager):
    data, routes, vocab, _, criteria = prepare(run, source, manager)
    sequence, summary = sampling(run, data, vocab, 1)
    if summary["rows"] != 6000:
        raise ValueError("preflight did not meet the fixed first-epoch size")
    for name, slices in COARSE.items():
        if any(summary["slices"][name + ":" + stage] != target for stage, target in slices.items()):
            raise ValueError("coarse allocation does not match targets: " + name)
    chosen = list(range(16))
    for name in ("goal:gathering", "goal:navigation", "goal:shelter", "goal:hunting",
                 "crafting/process_materials", "recovery/restore_air", "survival/hold_night"):
        chosen.append(int(np.flatnonzero(sequence[:, 1] == vocab[name]["id"])[0]))
    model, names = setup_model(vocab)
    x, c, target = data.batch("train", sequence[sorted(set(chosen))], names, routes, "cpu")
    preds = model(x, c)
    if (x["vec"].shape[-1] != 67 or x["pov"].shape[1:] != (64, 64, 3)
            or preds.shape != x["mask"].shape or preds.shape[-1] != 33
            or not x["mask"].gather(1, target[:, None]).all()):
        raise ValueError("invalid frozen training batch")
    initial = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    ref = ConditionalBC(len(names))
    ref.load_state_dict(initial["model"])
    if not torch.equal(preds.detach(), ref(x, c).detach()):
        raise ValueError("initial model forward differs from epoch 4")
    loss = F.cross_entropy(preds, target)
    loss.backward()
    if not torch.isfinite(loss) or not all(torch.isfinite(p.grad).all() for p in model.parameters()):
        raise ValueError("nonfinite backward")
    write_json(run / "preflight.log", dict(binding=training_binding(run, data),
               rows={s: len(r) for s, r in data.rows.items()},
               worlds={s: len({r.world for r in rows}) for s, rows in data.rows.items()},
               batch=len(c), loss=float(loss), updates=0, copied_forward_equal=True,
               first_sampling=summary, selected_slices=criteria,
               python=sys.version.split()[0], torch=str(torch.__version__), numpy=np.__version__))
    print("preflight passed; first epoch", summary["rows"], "unique", summary["unique"],
          "batch", len(c), "loss", float(loss), "updates 0", flush=True)


@torch.inference_mode()
def validate(model, data, routes, names, points, criteria):
    group_stats = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0.0]))
    confusions = Counter()
    for start in range(0, len(points), CONFIG["batch"]):
        part = points[start:start + CONFIG["batch"]]
        seq = np.array([(i, cid) for i, cid, _ in part], dtype=np.int64)
        obs, conditions, labels = data.batch("validation", seq, names, routes, "cpu")
        logits = model(obs, conditions)
        vals, indices = logits.topk(3)
        raw_loss = F.cross_entropy(logits, labels, reduction="none").tolist()
        correct1 = (indices[:, 0] == labels).tolist()
        correct3 = ((indices == labels[:, None]) & (vals > -1e7)).any(dim=1).tolist()
        for (i, cid, groups), pick, hit1, hit3, nll in zip(part, indices[:, 0].tolist(),
                                                        correct1, correct3, raw_loss):
            row = data.rows["validation"][i]
            name = names[cid]
            view = "coarse" if name.startswith("goal:") else "fine"
            label, prediction = MACROS[row.action], MACROS[pick]
            if label != prediction and (label in MOVING or view == "coarse" or name in
                    ("crafting/process_materials", "crafting/make_tools", "shelter/seal", "shelter/dig")):
                confusions[name, label, prediction] += 1
            keys = [*groups, view + "/all", view + "/" + row.origin]
            for key in keys:
                counts = group_stats[key][row.world]
                counts[0] += 1
                counts[1] += int(hit1)
                counts[2] += int(hit3)
                counts[3] += nll
    metrics = {}
    for key, worlds in group_stats.items():
        n, hit1, hit3, nll = map(sum, zip(*worlds.values()))
        metrics[key] = dict(rows=n, hits=hit1, hits_top3=hit3, nll=nll / n,
            top1=hit1 / n, top3=hit3 / n, worlds=len(worlds),
            world_top1=sum(h / count for count, h, _, _ in worlds.values()) / len(worlds))
    scores = {}
    for group, slices in criteria.items():
        available = [metrics[key] for key, row in slices.items() if row["scored"]]
        if available:
            scores[group] = {key: sum(x[key] for x in available) / len(available)
                             for key in ("world_top1", "nll")}
    norm = sum(WEIGHTING[key] for key in scores)
    active = sum(WEIGHTING[key] * val["world_top1"] for key, val in scores.items()) / norm
    nll = sum(WEIGHTING[key] * val["nll"] for key, val in scores.items()) / norm
    floors = {key: dict(hits=metrics[key]["hits"], rows=metrics[key]["rows"], minimum=floor,
                        passed=metrics[key]["rows"] == denom and metrics[key]["hits"] >= floor)
              for key, (floor, denom) in PRESERVE.items()}
    return dict(active=active, core_nll=nll, group_scores=scores, metrics=metrics, retention=floors,
                retained=all(v["passed"] for v in floors.values()),
                confusion=[dict(condition=c, label=a, prediction=b, count=n)
                           for (c, a, b), n in confusions.most_common()])


def rank(row):
    m = row["validation"]
    return -m["active"], m["core_nll"], row["epoch"]


def should_stop(history):
    if len(history) < 3:
        return False
    qualified = [r for r in history if r["validation"]["retained"]]
    best_epoch = min(qualified, key=rank)["epoch"] if qualified else 1
    return history[-1]["epoch"] - best_epoch >= 2


def publish(output, history, binding):
    qualified = [r for r in history if r["validation"]["retained"]]
    chosen = min(qualified or history, key=rank)
    path = output / ("epoch_%02d.pt" % chosen["epoch"])
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    save_pt(output / "bc.pt", {k: checkpoint[k] for k in
            ("model", "conditions", "fingerprints", "epoch", "updates", "init_seed")})
    for row in history:
        write_json(output / ("validation_%02d.json" % row["epoch"]), row["validation"], freeze=True)
    receipt = dict(selected=chosen["epoch"], selected_updates=chosen["updates"],
                   completed_epochs=len(history), updates=history[-1]["updates"],
                   elapsed_seconds=history[-1]["elapsed_seconds"], retained=bool(qualified),
                   selection="qualified" if qualified else "diagnostic_only",
                   early_stop=should_stop(history), fingerprints=binding,
                   weight_sha256=file_sha(output / "bc.pt"), validation=chosen["validation"])
    write_json(output / "offline_metrics.json", receipt)
    lines = [{**row, "validation": {k: row["validation"][k] for k in
              ("active", "core_nll", "retained", "retention", "group_scores")}} for row in history]
    temp = output / "train.tmp"
    temp.write_text("".join(json.dumps(row, allow_nan=False) + "\n" for row in lines), encoding="utf-8")
    temp.replace(output / "train.jsonl")


def train(run, source, manager):
    output = run / "conditional"
    output.mkdir(parents=True, exist_ok=True)
    with (output / "training.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        data, routes, vocab, points, criteria = prepare(run, source, manager)
        binding = training_binding(run, data)
        if read_json(run / "preflight.log")["binding"] != binding:
            raise ValueError("train inputs differ from real-batch preflight")
        model, names = setup_model(vocab)
        opt = torch.optim.Adam(model.parameters(), lr=CONFIG["lr"])
        history, updates, elapsed = [], 0, 0.0
        for path in sorted(output.glob("epoch_*.pt")):
            cp = torch.load(path, map_location="cpu", weights_only=True)
            if (cp["fingerprints"] != binding or cp["epoch"] != len(history) + 1
                    or cp["report"]["sampling"]["sequence_sha256"] != file_sha(
                        run / "sampling" / ("epoch_%02d.npy" % cp["epoch"]))):
                raise ValueError("cannot resume mismatched checkpoint")
            history.append(cp["report"])
        if history:
            model.load_state_dict(cp["model"])
            opt.load_state_dict(cp["optimizer"])
            torch.set_rng_state(cp["rng"])
            updates, elapsed = cp["updates"], cp["elapsed_seconds"]
        for epoch in range(len(history) + 1, CONFIG["epochs"] + 1):
            if updates >= CONFIG["max_updates"] or should_stop(history):
                break
            start = monotonic()
            sequence, sample = sampling(run, data, vocab, epoch)
            model.train()
            sum_loss = seen = 0
            for offset in range(0, len(sequence), CONFIG["batch"]):
                if updates >= CONFIG["max_updates"]:
                    break
                x, c, y = data.batch("train", sequence[offset:offset + CONFIG["batch"]], names, routes, "cpu")
                if not x["mask"].gather(1, y[:, None]).all():
                    raise ValueError("illegal sampled label")
                opt.zero_grad(set_to_none=True)
                value = F.cross_entropy(model(x, c), y)
                if not torch.isfinite(value):
                    raise ValueError("nonfinite loss")
                value.backward()
                opt.step()
                updates += 1
                seen += len(y)
                sum_loss += value.detach().item() * len(y)
            validation = validate(model.eval(), data, routes, names, points, criteria)
            elapsed += monotonic() - start
            row = dict(epoch=epoch, updates=updates, seen=seen, elapsed_seconds=elapsed,
                       train_nll=sum_loss / seen, validation=validation, sampling=sample)
            history.append(row)
            save_pt(output / ("epoch_%02d.pt" % epoch), dict(epoch=epoch, updates=updates,
                elapsed_seconds=elapsed, fingerprints=binding, conditions=names, init_seed=CONFIG["seed"],
                model=model.state_dict(), optimizer=opt.state_dict(), rng=torch.get_rng_state(), report=row))
            publish(output, history, binding)
            print("epoch", epoch, "updates", updates, "active", round(validation["active"], 6),
                  "retained", validation["retained"], flush=True)
        if not (output / "bc.pt").exists():
            publish(output, history, binding)



STANDARD_FIELDS = ("life_stats", "location_stats", "inventory", "equipped_items")


class RecordedAgent(SkillAgent):
    """Record only the standard boundary observation and the policy input."""
    def reset(self):
        super().reset()
        self.observations = []
        self.model_input = None

    def __call__(self, obs, env, *, tick=None, terminal=False):
        if (not terminal and self._env is env and len(self.macros) >= self.decision_limit):
            return None
        last = len(self.boundaries) if self._env is env else 0
        self.model_input = None
        action = super().__call__(obs, env, tick=tick, terminal=terminal)
        if len(self.boundaries) > last:
            # A's POV NPZ uses the same boundary indexes as its macro trace.
            self.observations.append(dict(tick=self.mem.ticks, raw={k: obs[k] for k in STANDARD_FIELDS
                                      if k in obs}, actual_model_input=self.model_input))
        return action


def candidate(run, manager):
    _, routes = manager_contract(manager)
    report = read_json(run / "conditional/offline_metrics.json")
    weight = run / "conditional/bc.pt"
    if (file_sha(weight) != report["weight_sha256"] or report["updates"] > CONFIG["max_updates"]
            or report["completed_epochs"] > CONFIG["epochs"]):
        raise ValueError("candidate exceeds budget or differs from offline selection")
    names = ("config", "sampling", "condition_map", "dispatch", "protocol")
    binding = {name: file_sha(run / (name + ".json")) for name in names}
    if {name: report["fingerprints"][name] for name in names} != binding:
        raise ValueError("candidate differs from trained configuration")
    return dict(binding, weight=file_sha(weight), manager_commit=MANAGER_COMMIT, manager_inputs=A_HASHES,
                offline_report=file_sha(run / "conditional/offline_metrics.json"),
                code=file_sha(Path(__file__)), data=PACKAGE), routes


def load_candidate(run, manager):
    _, routes = candidate(run, manager)
    cp = torch.load(run / "conditional/bc.pt", map_location="cpu", weights_only=True)
    dispatch = Dispatch.load(run / "dispatch.json", condition_map=run / "condition_map.json")
    ids = {name: cid for cid, name in cp["conditions"].items()}
    if ids != {name: row["id"] for name, row in dispatch.conditions.items()}:
        raise ValueError("policy and runtime dispatch IDs differ")
    torch.set_num_threads(2)
    model = ConditionalBC(len(ids))
    model.load_state_dict(cp["model"], strict=True)
    model.eval()

    @torch.inference_mode()
    def policy(obs, condition):
        agent.model_input = dict(condition=condition, vec=obs["vec"].copy(),
                                 effective_mask=obs["mask"].copy())
        batch = to_tensors({k: array[None] for k, array in obs.items()}, "cpu")
        return model(batch, torch.tensor([ids[condition]], dtype=torch.long))[0].numpy()

    agent = RecordedAgent(policy, routes=routes, dispatch=dispatch, detector=None)
    agent.decision_limit = PROTOCOL["minerl"]["max_macros"]
    return agent


def lock(run, manager):
    frozen, _ = candidate(run, manager)
    observed = read_json(run / "eval/mock/smoke_gate.json")
    if observed["candidate"] != frozen or observed["bc_macros"] < 2 or observed["illegal_macros"]:
        raise ValueError("candidate lacks a legal multi-boundary smoke result")
    write_json(run / "lock.json", dict(candidate=frozen,
               smoke=file_sha(run / "eval/mock/smoke_gate.json")), freeze=True)


def read_gzip(path):
    if path.is_file():
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return [json.loads(line) for line in stream]
    return []


def review_episode(output, result, agent, macro_cap):
    seed = result["seed"]
    base = output / ("seed_%s" % seed)
    if agent.observations:
        with gzip.open(base.with_suffix(".observations.jsonl.gz"), "wt", encoding="utf-8") as stream:
            for index, row in enumerate(agent.observations):
                dump_line(stream, dict(index=index, pov_index=index, **row))
    macros = read_gzip(base.with_suffix(".macros.jsonl.gz"))
    skill = defaultdict(Counter)
    roles, table_chops, short_cycles = Counter(), [], []
    first_planks = reported_gold = None
    legal_planks = Counter()
    for row in macros:
        request, action, source = row["requested"]["skill_id"], row["action"], row["action_source"]
        stat = skill[request]
        stat["requested"] += 1
        stat["emitted"] += bool(row["emitted_steps"])
        stat["bc_called"] += bool(row.get("bc_called"))
        stat["bc_executed" if source == "bc" else "rules_executed"] += 1
        stat[row["status"]] += 1
        if row["actual_condition"]:
            roles[row["actual_condition"]] += 1
        if row["course_mask"][MACRO_INDEX["craft_planks"]]:
            legal_planks["all"] += 1
            legal_planks["dispatched"] += row.get("recipe_opportunity") == "craft_planks"
            if reported_gold is None:
                reported_gold = row["tick_before"]
        if action == "craft_planks" and first_planks is None and row["state_after"]["planks"] > row["state"]["planks"]:
            first_planks = row["tick_after"]
        if (request == "gathering" and action == "chop" and
                row["state_after"]["crafting_table"] > row["state"]["crafting_table"]):
            table_chops.append({k: row[k] for k in ("macro_step", "tick_before", "tick_after",
                                "actual_condition", "action_source", "state", "state_after", "pov", "pov_after")})
        if row["requested"]["reason"] == "short_cycle":
            short_cycles.append(row["tick_before"])
    if result["macro_decisions"] >= macro_cap and result["game_ticks"] < PROTOCOL["minerl"]["ticks_per_world"]:
        result["budget_limit"] = "macro_cap"
    fine = result["skills"]
    all_skills = ("navigation", "gathering", "crafting", "recovery", "shelter", "food",
                  "survival", "hunting", "combat")
    per_skill = {name: dict(skill[name], intervals=fine.get(name, {}).get("opportunities", 0),
                 proven_intervals=fine.get(name, {}).get("success_opportunities", 0))
                 for name in all_skills}
    events = result["events"]
    produced = {row["event"] for row in events}
    needed = {"planks", "table", "table_placed", "sticks"}
    craft_complete = needed <= produced and bool(produced & {"pickaxe", "sword"})
    alive = result["life"] is not None and result["life"] > 0
    result.update(completed_day=alive and result["game_ticks"] >= 23800,
        alive=alive, complete_craft_chain=craft_complete, bc_conditions=roles, per_skill=per_skill,
        table_chops=table_chops, first_planks_legal_tick=reported_gold, first_planks_tick=first_planks,
        planks_latency=None if reported_gold is None or first_planks is None else first_planks - reported_gold,
        planks_opportunities=legal_planks, reactions=Counter(row["requested"]["reason"] for row in macros),
        environmental_evidence=sorted(produced), short_cycle_ticks=short_cycles)
    # A's boundary event says air increased. Require a real low-to-restored
    # transition or documented movement from a stuck state for this gate.
    result["recovery_evidence"] = [dict(tick=row["tick_after"], kind=("air" if
        row["state"]["air"] is not None and row["state"]["air"] < 270 else "unstick"),
        source=row["action_source"], macro=row["macro_step"]) for row in macros if
        row["requested"]["skill_id"] == "recovery" and
        ((row["state"]["air"] is not None and row["state_after"]["air"] is not None
          and row["state"]["air"] < 270 and row["state_after"]["air"] >= 295) or
         (row["requested"]["phase_id"] == "unstick" and row["success"] is True))]
    write_json(base.with_suffix(".json"), result)
    return result


def summary(output, max_cost, elapsed, run):
    costs = Counter()
    results = []
    for path in sorted(output.glob("*.launch.json")):
        receipt = read_json(path)
        for key in ("real_launches", "game_ticks", "macro_decisions", "elapsed_seconds", "wrapper_calls"):
            costs[key] += receipt[key]
        base = output / ("seed_%s.json" % receipt["seed"])
        if base.exists():
            results.append(read_json(base))
    totals = defaultdict(Counter)
    for result in results:
        for skill, values in result.get("per_skill", {}).items():
            totals[skill].update(values)
    skills = {skill: {**count,
             "worlds_with_opportunity": sum(r["per_skill"][skill]["intervals"] > 0 for r in results)}
              for skill, count in totals.items()}
    gates = dict(offline=read_json(run / "conditional/offline_metrics.json")["retained"],
        wood_worlds=sum(r.get("first_wood_tick") is not None for r in results),
        full_craft_worlds=sum(r.get("complete_craft_chain", False) for r in results),
        shelter_worlds=sum("shaft_sealed" in r.get("environmental_evidence", []) for r in results),
        recovery_worlds=sum(bool(r.get("recovery_evidence")) for r in results),
        completed_days=sum(r.get("completed_day", False) for r in results),
        bc_progress=sum(sum(x["source"] == "bc" and x["event"] != "displacement"
                       for x in r["events"]) for r in results))
    passed = gates["offline"] and gates["wood_worlds"] >= 2 and gates["full_craft_worlds"] >= 1 and (
        gates["shelter_worlds"] or gates["recovery_worlds"]) and gates["completed_days"] >= 1 and gates["bc_progress"] > 0
    write_json(output / "budget.json", dict(spent=costs, max=max_cost, training=PROTOCOL["training"],
                                               session_wall_seconds=elapsed))
    write_json(output / "summary.json", dict(gates=gates, recommended=bool(passed), skills=skills,
        episodes=[{key: r.get(key) for key in ("seed", "stop", "budget_limit", "first_wood_tick", "bc_macros",
                 "game_ticks", "macro_decisions", "life", "error", "completed_day", "complete_craft_chain",
                 "environmental_evidence", "recovery_evidence", "planks_latency")} for r in results],
        table_chops=sum(len(r.get("table_chops", [])) for r in results)))


def evaluate(run, manager, kind):
    frozen, _ = candidate(run, manager)
    agent = load_candidate(run, manager)
    output = run / "eval" / kind
    output.mkdir(parents=True, exist_ok=True)
    spec = PROTOCOL[kind]
    if kind == "mock":
        result = episode(output, kind, spec["seeds"][0], spec["ticks_per_world"], 8925,
                         agent, frozen["weight"], None)
        review_episode(output, result, agent, 8925)
        if result["error"] or result["bc_macros"] < 2 or result["illegal_macros"]:
            raise ValueError("smoke failed: " + str(result["error"]))
        write_json(output / "smoke_gate.json", {"candidate": frozen, "bc_macros": result["bc_macros"],
                                                "illegal_macros": result["illegal_macros"]})
        return
    from survive_day.survive_specs import require_java8
    if (sys.version_info[:2] != (3, 8) or version("minerl") not in ("0.4.4", "0.4.4+local.1")
            or read_json(run / "protocol.json") != PROTOCOL):
        raise ValueError("real runtime or protocol mismatch")
    require_java8()
    lock_path = run / "lock.json"
    if read_json(lock_path)["candidate"] != frozen:
        raise ValueError("evaluation candidate is not the frozen tuple")
    lock_sha = file_sha(lock_path)
    with (output / ".session").open("a") as session:
        fcntl.flock(session, fcntl.LOCK_EX | fcntl.LOCK_NB)
        receipts = {p["seed"]: p for p in map(read_json, output.glob("*.launch.json"))}
        if any(r["status"] in ("launching", "running") or r["lock_sha256"] != lock_sha for r in receipts.values()):
            raise ValueError("previous launch is unresolved or bound to another candidate")
        keys = ("real_launches", "game_ticks", "macro_decisions", "elapsed_seconds")
        spent = Counter({key: sum(r[key] for r in receipts.values()) for key in keys})
        start = monotonic()
        deadline = start + spec["wall_seconds"] - spent["elapsed_seconds"]
        signal.signal(signal.SIGALRM, wall_timeout)
        for seed in spec["seeds"]:
            if seed in receipts:
                continue
            tick_cap = min(spec["ticks_per_world"], spec["max_ticks"] - spent["game_ticks"])
            macro_cap = spec["max_macros"] - spent["macro_decisions"]
            if min(tick_cap, macro_cap) <= 0 or monotonic() >= deadline or spent["real_launches"] >= spec["max_starts"]:
                break
            agent.decision_limit = macro_cap
            result = episode(output, kind, seed, tick_cap, macro_cap, agent, lock_sha, deadline)
            review_episode(output, result, agent, macro_cap)
            spent.update({key: result[key] for key in keys})
            if candidate(run, manager)[0] != frozen:
                raise ValueError("locked candidate changed")
            summary(output, spec, monotonic() - start, run)
        summary(output, spec, monotonic() - start, run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "train", "eval", "lock"))
    parser.add_argument("--run", type=Path, default=RUN)
    parser.add_argument("--manager-run", type=Path, default=MANAGER)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--env", choices=("mock", "minerl"), default="mock")
    args = parser.parse_args()
    if args.command == "eval":
        evaluate(args.run, args.manager_run, args.env)
    elif args.command == "lock":
        lock(args.run, args.manager_run)
    else:
        {"preflight": preflight, "train": train}[args.command](args.run, args.data, args.manager_run)


if __name__ == "__main__":
    main()
