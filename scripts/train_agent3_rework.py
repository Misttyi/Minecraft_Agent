"""Re-train the policy offline on the explicitly reviewed agent 2 demonstration splits."""

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mc_rl.features import task_of_vectors
from mc_rl.imitation import bc_step, load_demos
from mc_rl.macros import MACROS, NUM_MACROS
from mc_rl.models import load_checkpoint, save_checkpoint, to_tensors
from mc_rl.tasks import TASKS


def digest(path):
    checksum = hashlib.sha256()
    with Path(path).open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def load_split(name, split):
    root = ROOT / "runs" / "demo" / name
    paths = (root / (split + ".txt")).read_text(encoding="utf-8").splitlines()
    if not paths or len(paths) != len(set(paths)):
        raise ValueError(f"Empty or duplicate paths in {name}/{split}.txt")
    records = [json.loads(line) for line in (root / "episodes.jsonl").read_text(encoding="utf-8").splitlines()]
    if name == "repair_v1":
        indexed = {f"runs/demo/{name}/{row['file']}": row for row in records}
    else:
        indexed = {row["path"]: row for row in records}
    seeds = set()
    for path in paths:
        row = indexed[path]
        if row["split"] != split:
            raise ValueError(f"{path} is marked {row['split']}, expected {split}")
        if "sha256" in row and digest(ROOT / path) != row["sha256"]:
            raise ValueError(f"Checksum mismatch: {path}")
        seeds.add(int(row["seed"]))
    data = load_demos([str(ROOT / path) for path in paths])
    validate(data, f"{name}/{split}")
    return data, {"files": paths, "seeds": sorted(seeds), "samples": len(data["labels"])}


def recovery_indices(info):
    """Index audited actions in the exact order of the concatenated v4 shards."""
    index_path = ROOT / "runs/demo/recovery_v4/episodes.jsonl"
    records = {row["path"]: row for row in map(json.loads, index_path.read_text(encoding="utf-8").splitlines())}
    groups = {}
    offset = 0
    for path in info["files"]:
        row = records[path]
        size = len(load_demos([str(ROOT / path)])["labels"])
        if size != row["decisions"]:
            raise ValueError(f"Unexpected number of decisions: {path}")
        events = row["event_actions"]
        windows = {name: (action, action + 1) for name, action in events.items()}
        if "bench_resupply" in row["skills"]:
            windows["bench_resupply"] = events["bench_place"], events["bench_tool"] + 1
        if "full_to_meal" in row["skills"]:
            windows["full_to_meal"] = events["full"], events["meal"] + 1
        for interval in row["returns"]:
            start, stop = interval["start"], interval["stop"]
            windows[f"reacquisition_{start}_{stop}"] = start, stop
        for name, (start, stop) in windows.items():
            if not 0 <= start < stop <= size:
                raise ValueError(f"Invalid event range for {name}: {path}")
            if name.startswith("reacquisition_"):
                name = "reacquisition"
            groups.setdefault(name, set()).update(range(offset + start, offset + stop))
        offset += size
    if offset != info["samples"]:
        raise ValueError("Recovery index does not cover the v4 split")
    return {name: np.asarray(sorted(indices), dtype=np.int64) for name, indices in groups.items()}


def validate(data, name):
    labels = data["labels"]
    n = len(labels)
    if (data["pov"].shape != (n, 64, 64, 3) or data["pov"].dtype != np.uint8 or
            data["vec"].shape != (n, 61) or data["mask"].shape != (n, NUM_MACROS)):
        raise ValueError(f"Unexpected shapes or image dtype in {name}")
    if not np.isfinite(data["vec"]).all() or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"Invalid observations or label dtype in {name}")
    if not ((labels >= 0) & (labels < NUM_MACROS)).all() or not data["mask"][np.arange(n), labels].all():
        raise ValueError(f"Invalid or masked expert action in {name}")


def subset(data, idx):
    return {key: value[idx] for key, value in data.items()}


def combine(parts):
    return {key: np.concatenate([part[key] for part in parts]) for key in ("vec", "pov", "mask", "labels")}


@torch.no_grad()
def evaluate(model, data, train_counts, device, batch_size=256):
    model.eval()
    labels = data["labels"]
    predictions = []
    for start in range(0, len(labels), batch_size):
        batch = {key: data[key][start:start + batch_size] for key in ("vec", "pov", "mask")}
        logits, _ = model(to_tensors(batch, device))
        predictions.append(logits.argmax(-1).cpu().numpy())
    predicted = np.concatenate(predictions)
    correct = predicted == labels
    rare_classes = train_counts < 0.02 * train_counts.sum()
    rare = rare_classes[labels]
    tasks = task_of_vectors(data["vec"])
    per_class = {}
    for idx in np.unique(labels):
        selected = labels == idx
        per_class[MACROS[idx]] = {
            "count": int(selected.sum()), "correct": int(correct[selected].sum()),
            "accuracy": float(correct[selected].mean()),
            "predicted_as": dict(Counter(MACROS[i] for i in predicted[selected])),
        }
    per_task = {}
    for idx in np.unique(tasks):
        selected = tasks == idx
        per_task[TASKS[idx].name] = {
            "count": int(selected.sum()), "correct": int(correct[selected].sum()),
            "accuracy": float(correct[selected].mean()),
        }
    return {
        "samples": len(labels), "accuracy": float(correct.mean()),
        "rare_samples": int(rare.sum()), "rare_accuracy": float(correct[rare].mean()) if rare.any() else None,
        "macro_class_accuracy": float(np.mean([row["accuracy"] for row in per_class.values()])),
        "per_class": per_class, "per_task": per_task,
    }


def write_json(path, data):
    with path.open("w", encoding="utf-8", newline="\n") as output:
        output.write(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init", required=True, type=Path)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.0001)
    parser.add_argument("--balance", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--recovery-v4", action="store_true", help="Add the audited recovery split and evaluate it after model selection.")
    args = parser.parse_args()
    if args.epochs <= 0 or args.batch_size <= 0 or not 0 <= args.balance <= 1:
        parser.error("epochs/batch-size must be positive and balance must be between 0 and 1")
    args.run.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)

    original_path = ROOT / "runs/demo/demo_0.npz"
    if digest(original_path) != "fc3194e4cbbc38e44545b33bea986351258fa761d3040149e2c4780dcd0911ea":
        raise ValueError("Original demonstration SHA-256 mismatch")
    original = load_demos([str(original_path)])
    validate(original, "original")
    if len(original["labels"]) != 8520:
        raise ValueError("Unexpected original demonstration length")
    original_val_indices = np.concatenate([np.arange(2560, 2816), np.arange(7680, 7936)])
    use_train = np.ones(len(original["labels"]), dtype=bool)
    use_train[original_val_indices] = False
    original_val = subset(original, original_val_indices)
    old_train = subset(original, use_train)
    del original

    splits = {}
    descriptions = {}
    names = ("repair_v1", "foraging_v3") + (("recovery_v4",) if args.recovery_v4 else ())
    seen_seeds = set()
    for name in names:
        for group in ("train", "validation"):
            key = f"{name}_{group}"
            splits[key], descriptions[key] = load_split(name, group)
        train_seeds = set(descriptions[f"{name}_train"]["seeds"])
        valid_seeds = set(descriptions[f"{name}_validation"]["seeds"])
        if train_seeds & valid_seeds:
            raise ValueError(f"Overlapping train/validation seeds in {name}")
        if seen_seeds & (train_seeds | valid_seeds):
            raise ValueError(f"Seed in {name} also appears in another demonstration collection")
        seen_seeds.update(train_seeds | valid_seeds)

    train = combine([old_train] + [splits[f"{name}_train"] for name in names])
    labels = train["labels"]
    training_indices = np.arange(len(labels))
    groups = {}
    if args.recovery_v4:
        v4_info = descriptions["recovery_v4_train"]
        groups = recovery_indices(v4_info)
        # Emphasize verified recovery transitions, excluding long full-food movement windows.
        focus_names = ("hit", "pickup", "equipped", "meal", "bench_resupply", "reacquisition")
        focus = np.unique(np.concatenate([groups[name] for name in focus_names]))
        v4_offset = len(labels) - v4_info["samples"]
        training_indices = np.concatenate([training_indices, np.tile(focus + v4_offset, 2)])
    counts = np.bincount(labels, minlength=NUM_MACROS).astype(np.float64)
    freq = counts / counts.sum()
    weights = np.where(counts > 0, (1 / np.maximum(freq, 1e-6)) ** args.balance, 0.0)
    weights /= max((weights * freq).sum(), 1e-8)
    class_weights = torch.as_tensor(weights, dtype=torch.float32, device=args.device)
    model, extra = load_checkpoint(str(args.init), device=args.device, upgrade=True)
    model = model.to(args.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    manifest = {
        "initial_checkpoint": str(args.init), "initial_sha256": digest(args.init), "initial_extra": extra,
        "original_demo": str(original_path.relative_to(ROOT)), "original_sha256": digest(original_path),
        "original_train_samples": int(use_train.sum()), "original_validation_indices": [[2560, 2815], [7680, 7935]],
        "splits": descriptions, "train_samples": len(labels),
        "train_class_counts": {name: int(count) for name, count in zip(MACROS, counts)},
        "config": {"epochs": args.epochs, "batch_size": args.batch_size, "lr": args.lr,
                   "balance": args.balance, "seed": args.seed, "device": args.device},
        "selection": "0.5 * original-block accuracy + 0.25 * v1 validation accuracy + 0.25 * v1 validation macro-class accuracy",
        "validation_note": "v1 validation used for selection; original block split may share episodes. v3 whole-seed set evaluated after selection.",
    }
    if args.recovery_v4:
        manifest.update({
            "weighted_sample_draws_per_epoch": len(training_indices),
            "recovery_train_event_rows": {k: len(v) for k, v in groups.items()},
            "recovery_extra_repeats": 2,
            "recovery_extra_groups": list(focus_names),
            "selection": "0.25 * original-block accuracy + 0.25 * v1 macro accuracy + 0.25 * v3 accuracy + 0.25 * v3 macro accuracy; select among trained epochs",
            "validation_note": "Original, v1 and v3 are development data. Recovery v4 validation is evaluated only after checkpoint selection.",
        })
    else:
        manifest["weighted_sample_draws_per_epoch"] = len(training_indices)
    write_json(args.run / "manifest.json", manifest)

    history = []
    best_score = -1.0
    best_epoch = None
    for epoch in range(args.epochs + 1):
        losses = []
        if epoch:
            model.train()
            order = rng.permutation(training_indices)
            for start in range(0, len(order), args.batch_size):
                idx = order[start:start + args.batch_size]
                obs = to_tensors({key: train[key][idx] for key in ("vec", "pov", "mask")}, args.device)
                loss = bc_step(model, optimizer, obs, torch.as_tensor(labels[idx], device=args.device), class_weights)
                if not np.isfinite(loss):
                    raise FloatingPointError(f"Non-finite loss at epoch {epoch}")
                losses.append(loss)
        old = evaluate(model, original_val, counts, args.device)
        dev = evaluate(model, splits["repair_v1_validation"], counts, args.device)
        score = 0.5 * old["accuracy"] + 0.25 * dev["accuracy"] + 0.25 * dev["macro_class_accuracy"]
        record = {"epoch": epoch, "loss": float(np.mean(losses)) if losses else None,
                  "selection_score": score, "original_validation": old, "repair_v1_validation": dev}
        if args.recovery_v4:
            v3 = evaluate(model, splits["foraging_v3_validation"], counts, args.device)
            score = (old["accuracy"] + dev["macro_class_accuracy"] + v3["accuracy"] + v3["macro_class_accuracy"]) / 4
            record.update(selection_score=score, foraging_v3_development=v3)
        if score > best_score and (epoch or not args.recovery_v4):
            best_score, best_epoch = score, epoch
            save_checkpoint(str(args.run / "bc.pt"), model, {
                "method": "offline_bc_recovery_v4" if args.recovery_v4 else "offline_bc_rework_v3",
                "source_checkpoint_sha256": manifest["initial_sha256"],
                "epoch": epoch, "selection_score": score, "train_samples": len(labels),
                "online_decision_steps": 0, "online_episodes": 0,
            })
            record["best"] = True
        history.append(record)
        write_json(args.run / "history.json", history)
        print(f"epoch={epoch:2d} loss={record['loss']} old={old['accuracy']:.4f} "
              f"v1={dev['accuracy']:.4f} macro={dev['macro_class_accuracy']:.4f} "
              f"selected={best_epoch}", flush=True)

    selected, checkpoint_extra = load_checkpoint(str(args.run / "bc.pt"), device=args.device, upgrade=True)
    before, _ = load_checkpoint(str(args.init), device=args.device, upgrade=True)
    holdout = splits["foraging_v3_validation"]
    result = {
        "selected_epoch": best_epoch, "selection_score": best_score,
        "checkpoint_sha256": digest(args.run / "bc.pt"), "checkpoint_extra": checkpoint_extra,
        "v3_validation": {"initial": evaluate(before, holdout, counts, args.device),
                          "repaired": evaluate(selected, holdout, counts, args.device)},
        "warning": "v3 seeds are disjoint from reviewed demonstration splits; previous online training drew from 1000-1999, so some seeds may have been seen.",
    }
    if args.recovery_v4:
        v4 = splits["recovery_v4_validation"]
        validation_groups = recovery_indices(descriptions["recovery_v4_validation"])
        result["v4_validation"] = {}
        for key, policy in (("initial", before), ("repaired", selected)):
            result["v4_validation"][key] = {
                **evaluate(policy, v4, counts, args.device),
                "event_agreement": {
                    name: {"samples": len(indices), "accuracy": evaluate(policy, subset(v4, indices), counts, args.device)["accuracy"]}
                    for name, indices in validation_groups.items()
                },
            }
    write_json(args.run / "validation.json", result)
    print(f"selected epoch={best_epoch}, holdout initial={result['v3_validation']['initial']['accuracy']:.4f}, "
          f"repaired={result['v3_validation']['repaired']['accuracy']:.4f}", flush=True)


if __name__ == "__main__":
    main()
