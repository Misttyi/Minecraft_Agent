"""One-shot conditional BC fine-tune over frozen expert data + DAgger corrections."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from mc_rl.macros import MACROS
from mc_rl.models import to_tensors
from mc_rl.phase0_v2_data import file_sha
from mc_rl.skill_agent import Dispatch
from mc_rl.skill_bc import ConditionalBC, FrozenData, read_json, route_mask
from mc_rl.phase2_dagger.aggregate import write_json
from mc_rl.phase2_dagger.constants import (
    DATA,
    PRIMARY_CONDITION,
    PRIMARY_CONDITIONS,
    RUN,
    TRAIN_BUDGET,
    WEIGHTS,
)

RETENTION_GROUPS = (
    "gathering/harvest", "goal:gathering/harvest", "crafting/place_table",
    "meal", "survival/hold_night",
)


def _names_from_checkpoint(checkpoint):
    # checkpoint["conditions"] is {id: name}
    return {int(cid): name for cid, name in checkpoint["conditions"].items()}


def prepare_data():
    from scripts.phase1_2_manager import material

    dispatch, routes = material()
    data = FrozenData(DATA)
    for side in ("train", "validation"):
        data.rows[side] = [
            replace(row, coarse="") if row.coarse == "goal:shelter"
            and row.fine != "shelter/site" else row for row in data.rows[side]]
    vocab = data.conditions(routes)
    return data, routes, vocab


def validation_points(data, vocab):
    from scripts.phase1_1_bc import validation_rows

    return list(validation_rows(data, vocab))


def load_frozen_model():
    checkpoint = torch.load(WEIGHTS, map_location="cpu", weights_only=True)
    names = _names_from_checkpoint(checkpoint)
    ids = {name: cid for cid, name in names.items()}
    model = ConditionalBC(len(names))
    model.load_state_dict(checkpoint["model"], strict=True)
    return model, names, ids, checkpoint


def load_dagger(path):
    with np.load(path, allow_pickle=False) as npz:
        return {key: npz[key] for key in npz.files}


def _dagger_support(dagger, ids):
    n = len(dagger["labels"])
    condition_ids = dagger["conditions"].astype(np.int64)
    allowed = {ids[c] for c in PRIMARY_CONDITIONS}
    if not set(np.unique(condition_ids).tolist()) <= allowed:
        raise ValueError("dagger aggregate contains a non-primary condition")
    return n


def sample_old(data, vocab, epoch, n_old):
    from scripts.phase1_1_bc import draw_epoch

    seq, report = draw_epoch(data, vocab, epoch)
    return seq[:n_old], report


def sample_dagger(dagger, dagger_worlds, epoch, n_dagger, seed):
    worlds = np.unique(dagger_worlds)
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    cap = 2
    per_world_cap = max(1, -(-n_dagger // max(1, len(worlds))))  # ceil
    world_of = {w: i for i, w in enumerate(worlds)}
    counts = np.zeros(len(dagger["labels"]), dtype=np.int64)
    chosen = []
    order = rng.permutation(len(dagger["labels"]))
    for idx in order:
        w = dagger_worlds[idx]
        if counts[idx] >= cap:
            continue
        if sum(1 for c in chosen if dagger_worlds[c] == w) >= per_world_cap:
            continue
        counts[idx] += 1
        chosen.append(int(idx))
        if len(chosen) >= n_dagger:
            break
    return np.asarray(chosen, dtype=np.int64)


def build_epoch(data, routes, vocab, names, ids, dagger, dagger_worlds, epoch):
    budget = TRAIN_BUDGET
    n_dagger = min(int(budget["rows_per_epoch"] * budget["dagger_share"]),
                   _dagger_support(dagger, ids))
    n_old = budget["rows_per_epoch"] - n_dagger
    old_seq, old_report = sample_old(data, vocab, epoch, n_old)
    dagger_idx = sample_dagger(dagger, dagger_worlds, epoch, n_dagger, budget["seed"])
    combined = [("old", int(i), int(cid)) for i, cid in old_seq]
    combined += [("dagger", int(i), int(dagger["conditions"][i]))
                 for i in dagger_idx]
    rng = np.random.default_rng(np.random.SeedSequence([budget["seed"], epoch, 1]))
    order = rng.permutation(len(combined))
    combined = [combined[i] for i in order]
    report = dict(epoch=epoch, old_rows=n_old, dagger_rows=n_dagger,
                  dagger_sampled=int(len(dagger_idx)), total=len(combined),
                  old_sampling=old_report,
                  dagger_worlds={int(w): int((dagger_worlds == w).sum())
                                 for w in np.unique(dagger_worlds)})
    return combined, report


def _batch(data, routes, names, dagger, combined, offset, batch_size, device):
    chunk = combined[offset:offset + batch_size]
    povs, vecs, masks = [], [], []
    conds, labels = [], []
    for kind, i, cid in chunk:
        if kind == "old":
            povs.append(data.arrays["train"]["pov"][i])
            vecs.append(data.arrays["train"]["vec"][i])
            masks.append(data.arrays["train"]["mask"][i].copy())
            labels.append(int(data.arrays["train"]["labels"][i]))
        else:
            povs.append(dagger["pov"][i])
            vecs.append(dagger["vec"][i])
            masks.append(dagger["mask"][i].copy())
            labels.append(int(dagger["labels"][i]))
        conds.append(int(cid))
    cond = torch.as_tensor(conds, dtype=torch.long, device=device)
    obs = {"pov": torch.as_tensor(np.stack(povs), dtype=torch.uint8, device=device),
           "vec": torch.as_tensor(np.stack(vecs), dtype=torch.float32, device=device),
           "mask": torch.as_tensor(
               np.stack([route_mask(names[cid], m, routes)
                         for cid, m in zip(conds, masks)]), dtype=torch.bool,
               device=device)}
    labels = torch.as_tensor(labels, dtype=torch.long, device=device)
    return obs, cond, labels


@torch.inference_mode()
def frozen_validation(model, data, routes, names, points):
    from scripts.phase1_1_bc import CORE, PRESERVE, WEIGHTING, validate
    from mc_rl.phase2_dagger.aggregate import write_json
    from collections import defaultdict

    expected = defaultdict(list)
    for i, cid, groups in points:
        for key in groups:
            expected[key].append(i)
    criteria = {}
    worlds = defaultdict(set)
    for i, _, groups in points:
        for key in groups:
            worlds[key].add(data.rows["validation"][i].world)
    for group, parts in CORE.items():
        criteria[group] = {
            part: {"rows": len(expected[part]), "worlds": sorted(worlds[part]),
                   "scored": len(expected[part]) >= 10 and len(worlds[part]) >= 2}
            for part in parts}
    return validate(model, data, routes, names, points, criteria)


def retention_delta(base, candidate):
    out = {}
    for group in RETENTION_GROUPS:
        b = base.get("metrics", {}).get(group, {})
        c = candidate.get("metrics", {}).get(group, {})
        out[group] = dict(base_hits=b.get("hits", 0), base_rows=b.get("rows", 0),
                          hits=c.get("hits", 0), rows=c.get("rows", 0),
                          drop=int(b.get("hits", 0)) - int(c.get("hits", 0)),
                          passed=int(b.get("hits", 0)) - int(c.get("hits", 0)) <= 1)
    return out


def primary_score(validation):
    m = validation.get("metrics", {})
    approach = m.get("goal:gathering/approach", {}).get("top1", 0.0)
    pickup = m.get("goal:gathering/pickup", {}).get("top1", 0.0)
    return (approach + pickup) / 2.0


def train(run_dir, round_dir):
    run_dir = Path(run_dir)
    round_dir = Path(round_dir)
    output = round_dir / "conditional"
    output.mkdir(parents=True, exist_ok=True)
    data, routes, vocab = prepare_data()
    names = {int(v["id"]): name for name, v in vocab.items()}
    ids = {name: int(v["id"]) for name, v in vocab.items()}
    points = validation_points(data, vocab)
    dagger = load_dagger(round_dir / "data/dagger.npz")
    manifest = read_json(round_dir / "data/manifest.json")
    dagger_worlds = np.asarray([int(r["world_id"]) for r in manifest["rows"]],
                               dtype=np.int64)
    model, cp_names, cp_ids, checkpoint = load_frozen_model()
    if cp_names != names:
        raise ValueError("frozen checkpoint conditions differ from dispatch vocabulary")
    torch.set_num_threads(2)
    torch.manual_seed(TRAIN_BUDGET["seed"])
    optimizer = torch.optim.Adam(model.parameters(), lr=TRAIN_BUDGET["lr"])
    baseline = frozen_validation(model.eval(), data, routes, names, points)
    history = []
    updates = 0
    elapsed = 0.0
    start = time.monotonic()
    for epoch in range(1, TRAIN_BUDGET["max_epochs"] + 1):
        if updates >= TRAIN_BUDGET["max_updates"]:
            break
        epoch_start = time.monotonic()
        combined, sampling = build_epoch(data, routes, vocab, names, ids, dagger,
                                         dagger_worlds, epoch)
        model.train()
        total_loss = 0.0
        seen = 0
        batch = TRAIN_BUDGET["batch_size"]
        for offset in range(0, len(combined), batch):
            if updates >= TRAIN_BUDGET["max_updates"]:
                break
            obs, cond, labels = _batch(data, routes, names, dagger, combined,
                                       offset, batch, "cpu")
            if not obs["mask"].gather(1, labels[:, None]).all():
                raise ValueError("illegal sampled label under effective mask")
            optimizer.zero_grad(set_to_none=True)
            value = F.cross_entropy(model(obs, cond), labels)
            if not torch.isfinite(value):
                raise ValueError("nonfinite loss")
            value.backward()
            optimizer.step()
            updates += 1
            seen += len(labels)
            total_loss += value.detach().item() * len(labels)
        validation = frozen_validation(model.eval(), data, routes, names, points)
        elapsed += time.monotonic() - epoch_start
        row = dict(epoch=epoch, updates=updates, seen=seen,
                   elapsed_seconds=elapsed, train_nll=total_loss / max(1, seen),
                   primary_score=primary_score(validation),
                   retention=retention_delta(baseline, validation),
                   retained=all(v["passed"] for v in
                                retention_delta(baseline, validation).values()),
                   sampling=sampling, validation=validation)
        history.append(row)
        torch.save(dict(epoch=epoch, updates=updates, elapsed_seconds=elapsed,
                        model=model.state_dict(), optimizer=optimizer.state_dict(),
                        rng=torch.get_rng_state(), conditions=names,
                        report=row), output / ("epoch_%02d.pt" % epoch))
        write_json(output / ("validation_%02d.json" % epoch), validation)
        print("epoch", epoch, "updates", updates, "primary", round(row["primary_score"], 6),
              "retained", row["retained"], flush=True)
        if elapsed >= TRAIN_BUDGET["wall_seconds"]:
            break
    select(output, history, baseline)
    return history


def select(output, history, baseline):
    from mc_rl.phase2_dagger.aggregate import write_json

    qualified = [r for r in history if r["retained"]]
    chosen = min(qualified, key=lambda r: (-r["primary_score"], r["epoch"])) \
        if qualified else None
    if chosen is not None:
        cp = torch.load(output / ("epoch_%02d.pt" % chosen["epoch"]),
                        map_location="cpu", weights_only=True)
        torch.save({k: cp[k] for k in ("model", "conditions", "epoch", "updates")},
                   output / "bc.pt")
    result = dict(
        selected=(chosen["epoch"] if chosen else None),
        selected_updates=(chosen["updates"] if chosen else None),
        completed_epochs=len(history),
        updates=(history[-1]["updates"] if history else 0),
        retained=bool(qualified),
        baseline_primary=primary_score(baseline),
        selected_primary=(chosen["primary_score"] if chosen else None),
        selection="qualified" if qualified else "no_qualified_candidate",
    )
    write_json(output / "offline_metrics.json", result)
    return result
