"""One-shot conditional BC fine-tune over frozen expert data + DAgger corrections."""

from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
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
    TRAIN_CONDITIONS,
    RUN,
    TRAIN_BUDGET,
    WEIGHTS,
)
from mc_rl.phase2_dagger.conditions import old_row_slice, training_slice_for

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
    allowed = {ids[c] for c in TRAIN_CONDITIONS}
    if not set(np.unique(condition_ids).tolist()) <= allowed:
        raise ValueError("dagger aggregate contains an out-of-scope condition")
    return n


def sample_old(data, vocab, epoch, n_old):
    from scripts.phase1_1_bc import draw_epoch

    seq, report = draw_epoch(data, vocab, epoch)
    return seq[:n_old], report


def sample_dagger(dagger_meta, epoch, n_dagger, seed):
    """Sample DAgger rows with per-row and per-world caps.

    Returns a list of DAgger array indices.  Each physical source row is limited
    to dagger_per_row_cap uses per epoch and no single world may contribute more
    than dagger_per_world_share of the sampled DAgger rows.
    """
    rng = np.random.default_rng(np.random.SeedSequence([seed, epoch]))
    cap = int(TRAIN_BUDGET["dagger_per_row_cap"])
    chosen = []
    world_counts = Counter()
    optional = [m["actual_condition"] not in PRIMARY_CONDITIONS for m in dagger_meta]
    support = Counter(m["actual_condition"] for m, extra in zip(dagger_meta, optional) if extra)
    extras = 0
    optional_limit = int(n_dagger * TRAIN_BUDGET["optional_max_share"])
    world_limit = int(np.ceil(n_dagger * TRAIN_BUDGET["dagger_per_world_share"]))
    for _ in range(cap):
        for idx in rng.permutation(len(dagger_meta)):
            if len(chosen) == n_dagger:
                break
            meta = dagger_meta[idx]
            world = meta["world_id"]
            if world_counts[world] >= world_limit:
                continue
            if optional[idx]:
                if extras >= optional_limit or support[meta["actual_condition"]] < TRAIN_BUDGET["optional_min_rows"]:
                    continue
                extras += 1
            chosen.append(int(idx))
            world_counts[world] += 1
    # Enforce shares against actual support after truncating sparse optional/world pools.
    while chosen:
        idx = next((i for i in reversed(chosen) if
                    world_counts[dagger_meta[i]["world_id"]] >
                    np.ceil(len(chosen) * TRAIN_BUDGET["dagger_per_world_share"]) or
                    (optional[i] and extras > len(chosen) * TRAIN_BUDGET["optional_max_share"])), None)
        if idx is None:
            break
        chosen.reverse()
        chosen.remove(idx)
        chosen.reverse()
        world_counts[dagger_meta[idx]["world_id"]] -= 1
        extras -= int(optional[idx])
    return chosen


def build_epoch(data, routes, vocab, names, ids, dagger, dagger_meta, epoch):
    """Build one epoch with condition-slice-aware mixing.

    DAgger corrections only replace *old rows of the same training slice*, so a
    ``goal:gathering`` locate/approach correction can never displace a harvest
    ``chop`` row.  The frozen CBC1.1 condition IDs are reused unchanged.
    """
    budget = TRAIN_BUDGET
    rows_per_epoch = int(budget["rows_per_epoch"])
    old_seq, old_report = sample_old(data, vocab, epoch, rows_per_epoch)
    n_dagger = min(int(len(old_seq) * budget["dagger_share"]),
                   len(dagger_meta) * budget["dagger_per_row_cap"])
    dagger_idx = sample_dagger(dagger_meta, epoch, n_dagger, budget["seed"])

    # Classify every frozen old row into a training slice.
    old_by_slice = defaultdict(list)
    for pos, (row_idx, cid) in enumerate(old_seq):
        name = names[int(cid)]
        slice_ = (old_row_slice(data.rows["train"][int(row_idx)])
                  if name == "goal:gathering" else name)
        old_by_slice[slice_].append(pos)

    # DAgger rows replace old rows of the same slice only.
    removed = [False] * len(old_seq)
    dagger_slices = [training_slice_for(m["actual_condition"], m["executed_action"],
                                       m.get("correction_kind"))
                     for m in dagger_meta]
    for d in dagger_idx:
        sl = dagger_slices[d]
        if old_by_slice.get(sl):
            removed[old_by_slice[sl].pop()] = True

    combined = [("dagger", int(d), int(dagger["conditions"][d])) for d in dagger_idx]
    combined += [("old", int(r), int(c)) for (r, c), gone in zip(old_seq, removed)
                 if not gone]
    rng = np.random.default_rng(np.random.SeedSequence([budget["seed"], epoch, 1]))
    order = rng.permutation(len(combined))
    combined = [combined[i] for i in order]

    source_counts = Counter(kind for kind, _, _ in combined)
    condition_counts = Counter(
        names[int(cid)] for _, _, cid in combined)
    report = dict(
        epoch=epoch, old_rows=int(source_counts["old"]),
        dagger_rows=int(len(dagger_idx)),
        dagger_sampled=int(len(dagger_idx)), unique_dagger=len(set(dagger_idx)),
        dagger_slices=dict(Counter(dagger_slices[i] for i in dagger_idx)),
        max_repeats=max(Counter(dagger_idx).values(), default=0),
        total=len(combined),
        old_sampling=old_report,
        source_counts=dict(source_counts),
        condition_counts=dict(condition_counts),
        dagger_worlds={int(w): sum(1 for d in dagger_idx
                                   if int(dagger_meta[d]["world_id"]) == w)
                       for w in sorted({int(m["world_id"]) for m in dagger_meta})},
    )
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


def choose_candidate(history, baseline_primary):
    """Pick the retained epoch that beats CBC1.1 on the primary target.

    Returns the chosen history row or None (keep_cbc1_1).  This is deliberately a
    pure function so the DAgger1.0 failure mode -- selecting an epoch with a
    primary score below CBC1.1 just because it passed retention -- is testable.
    """
    qualified = [r for r in history
                 if r["retained"] and r["primary_score"] > baseline_primary]
    return min(qualified, key=lambda r: (-r["primary_score"], r["epoch"])) \
        if qualified else None


def train(run_dir, round_dir, correction_weight=None):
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
    dagger_meta = [dict(world_id=int(r["world_id"]),
                        actual_condition=r["actual_condition"],
                        executed_action=r["executed_action"],
                        correction_kind=r.get("correction_kind"))
                   for r in manifest["rows"]]
    if _dagger_support(dagger, ids) != len(dagger_meta):
        raise ValueError("Dagger arrays and manifest differ")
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
                                         dagger_meta, epoch)
        model.train()
        total_loss = 0.0
        seen = 0
        seen_sources = Counter()
        correction_ids = Counter()
        nll = Counter()
        mass = 0.0
        batch = TRAIN_BUDGET["batch_size"]
        for offset in range(0, len(combined), batch):
            if updates >= TRAIN_BUDGET["max_updates"]:
                break
            obs, cond, labels = _batch(data, routes, names, dagger, combined,
                                       offset, batch, "cpu")
            if not obs["mask"].gather(1, labels[:, None]).all():
                raise ValueError("illegal sampled label under effective mask")
            optimizer.zero_grad(set_to_none=True)
            chunk = combined[offset:offset + batch]
            correction_ids.update(i for kind, i, _ in chunk if kind == "dagger")
            mask = torch.tensor([kind == "dagger" for kind, _, _ in chunk])
            losses = F.cross_entropy(model(obs, cond), labels, reduction="none")
            weights = 1.0 + mask.float() * ((correction_weight or 1.0) - 1.0)
            value = (losses * weights).sum() / weights.sum()
            mass += (weights[mask].sum() / weights.sum()).item() * len(labels)
            nll["dagger"] += losses.detach()[mask].sum().item()
            nll["old"] += losses.detach()[~mask].sum().item()
            if not torch.isfinite(value):
                raise ValueError("nonfinite loss")
            value.backward()
            optimizer.step()
            updates += 1
            seen += len(labels)
            seen_sources.update(kind for kind, _, _ in combined[offset:offset + batch])
            total_loss += value.detach().item() * len(labels)
        sampling.update(consumed=dict(seen_sources),
                        weighted_share=mass / seen,
                        consumed_ids={manifest["rows"][i]["row_id"]: n for i, n in correction_ids.items()},
                        consumed_dagger_share=seen_sources["dagger"] / max(seen, 1))
        validation = frozen_validation(model.eval(), data, routes, names, points)
        elapsed += time.monotonic() - epoch_start
        row = dict(epoch=epoch, updates=updates, seen=seen,
                   elapsed_seconds=elapsed, train_nll=sum(nll.values()) / seen,
                   weighted_loss=total_loss / seen,
                   source_nll={k: nll[k] / n for k, n in seen_sources.items()},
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
    write_json(output / "baseline_validation.json", baseline)
    write_json(output / "history.json", history)
    select(output, history, baseline, allow_pairing=correction_weight is not None)
    return history


def select(output, history, baseline, allow_pairing=False):
    from mc_rl.phase2_dagger.aggregate import write_json

    baseline_primary = primary_score(baseline)
    chosen = choose_candidate(history, baseline_primary)
    qualified = chosen is not None
    if not qualified and allow_pairing and history:
        chosen = min(history, key=lambda r: (
            sum(not item["passed"] for item in r["retention"].values()),
            -r["primary_score"], r["epoch"]))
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
        retained=bool(chosen and chosen["retained"]),
        candidate_sha256=file_sha(output / "bc.pt") if chosen else None,
        baseline_primary=baseline_primary,
        selected_primary=(chosen["primary_score"] if chosen else None),
        improved=(chosen["primary_score"] > baseline_primary if chosen else False),
        selection=("qualified" if qualified else "evaluation_only" if chosen else "keep_cbc1_1"),
    )
    write_json(output / "offline_metrics.json", result)
    return result
