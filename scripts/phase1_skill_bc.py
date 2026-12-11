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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("preflight", "train"))
    parser.add_argument("--run", type=Path, default=DEFAULT_RUN)
    parser.add_argument("--data", type=Path, default=ROOT / "runs/demo/phase0_v2")
    parser.add_argument("--variant", choices=("conditional",), default="conditional")
    args = parser.parse_args()
    {"preflight": preflight, "train": train}[args.command](args.run, args.data)


if __name__ == "__main__":
    main()
