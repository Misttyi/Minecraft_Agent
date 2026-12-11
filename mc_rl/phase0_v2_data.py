"""Named observation layout and strict Phase 0 V2 data adapters."""

import hashlib
import json
from pathlib import Path

import numpy as np

from mc_rl.features import (APPENDED_MEAT_ITEMS, EXTRA_NAMES, MEAT_ITEMS, VECTOR_HAND_ITEMS,
                            VECTOR_INVENTORY_ITEMS, VECTOR_NAMES, vectorize)
from mc_rl.macros import MACROS, MACRO_INDEX, action_mask
from mc_rl.tasks import EXTENSION_TASKS, TASKS, TASK_INDEX

VERSION = "phase0.v2"
V1_SHA256 = "21a71dcd484bdae933e0d4a5372f35ab6a0625044700bca8149a69ef45359089"
BASELINE = "3add573f62ec1aad576012ef38c02cc73bac0edb"
KEYS = ("pov", "vec", "mask", "labels")
ANIMAL_MEAT = dict(zip(("Cow", "Pig", "Sheep", "Chicken", "Rabbit"),
                       ("beef", "porkchop", "mutton", "chicken", "rabbit")))
RECIPE_CHANGE = {"dig_down", "seal_above"}
FIELDS = tuple((name, "divide_clip", scale) for name, scale in VECTOR_NAMES) + (
    ("yaw_sin", "sin_degrees", 1), ("yaw_cos", "cos_degrees", 1),
) + tuple(("inventory." + name, "log1p", 3) for name in VECTOR_INVENTORY_ITEMS) + tuple(
    ("hand." + name, "one_hot", 1) for name in VECTOR_HAND_ITEMS
) + tuple(("task." + task.name, "one_hot", 1) for task in TASKS) + tuple(
    (name, method, scale) for name, method, scale in zip(
        EXTRA_NAMES, ("sin_degrees", "cos_degrees", "cap64_divide", "log1p", "ticks_12500_to_23000", "bool"),
        (1, 1, 32, 4, 1, 1),
    )
) + tuple(("task." + task.name, "one_hot", 1) for task in EXTENSION_TASKS) + tuple(
    ("inventory." + item, "log1p", 3) for item in APPENDED_MEAT_ITEMS
)
COLUMN_NAMES = tuple(row[0] for row in FIELDS)
LEGACY_COLUMNS = COLUMN_NAMES[:61]
TASK_COLS = tuple(COLUMN_NAMES.index("task." + name) for name in TASK_INDEX)
INVENTORY_COLS = {name: COLUMN_NAMES.index("inventory." + name) for name in VECTOR_INVENTORY_ITEMS}
HAND_COLS = tuple(COLUMN_NAMES.index("hand." + name) for name in VECTOR_HAND_ITEMS)
UNITS = {
    "life": "health points", "food": "food points", "saturation": "food points",
    "air": "breath points", "pitch": "degrees", "dy": "blocks", "dist": "blocks",
    "home_dist": "blocks", "ticks": "game ticks", "sealed": "confirmed placement counter",
    "damage_recent": "smoothed health points", "stuck": "macro boundaries",
    "light": "light level", "xp": "experience",
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_sha(path):
    with Path(path).open("rb") as stream:
        result = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def schema():
    from mc_rl.survival_manager import PHASES

    pairs = [[skill, phase] for skill, phases in PHASES.items() for phase in phases]
    result = {
        "schema_version": VERSION, "official_commit": BASELINE,
        "arrays": {"pov": ["uint8", ["N", 64, 64, 3]], "vec": ["float32", ["N", 67]],
                   "mask": ["bool", ["N", 33]], "labels": ["int64", ["N"]]},
        "columns": [{"column": index, "name": name, "transform": method, "scale": scale,
                     "source_unit": "items" if name.startswith("inventory.") else UNITS.get(name, "unitless")}
                    for index, (name, method, scale) in enumerate(FIELDS)],
        "macros": list(MACROS), "skill_phase_pairs": pairs,
        "tasks": list(TASK_INDEX), "animals": ANIMAL_MEAT, "meats": list(MEAT_ITEMS),
        "legacy_package_sha256": V1_SHA256,
        "legacy_columns": list(LEGACY_COLUMNS),
        "changed_expansion": sorted(RECIPE_CHANGE),
        "missing_rule": "Only verified historical prefixes may zero-fill the six unavailable meat counts.",
    }
    for key in ("columns", "macros", "skill_phase_pairs"):
        result[key + "_sha256"] = digest(canonical(result[key]))
    return result


def _one_hot(values):
    return ((values == 0) | (values == 1)).all() and (values.sum(axis=-1) == 1).all()


def validate_arrays(arrays, task, columns=COLUMN_NAMES):
    names = tuple(columns)
    if names not in (COLUMN_NAMES, LEGACY_COLUMNS) or set(arrays) != set(KEYS):
        raise ValueError("unknown ordered layout or NPZ keys")
    labels = arrays["labels"]
    if labels.ndim != 1 or not len(labels):
        raise ValueError("expected at least one action")
    n = len(labels)
    requirements = {"pov": ((n, 64, 64, 3), np.uint8), "vec": ((n, len(names)), np.float32),
                    "mask": ((n, 33), np.bool_), "labels": ((n,), np.int64)}
    for key, (shape, dtype) in requirements.items():
        if arrays[key].shape != shape or arrays[key].dtype != dtype:
            raise ValueError("invalid shape or dtype: " + key)
    vec, mask = arrays["vec"], arrays["mask"]
    if not np.isfinite(vec).all() or not mask.any(axis=1).all():
        raise ValueError("non-finite vector or all-false mask")
    if ((labels < 0) | (labels >= 33)).any() or not mask[np.arange(n), labels].all():
        raise ValueError("label is illegal under the pre-action mask")
    tasks = vec[:, TASK_COLS]
    if not _one_hot(tasks) or not (tasks[:, TASK_INDEX[task]] == 1).all():
        raise ValueError("task one-hot mismatch")
    if not _one_hot(vec[:, HAND_COLS]):
        raise ValueError("hand is not one-hot")


def inventory_count(value):
    count = np.expm1(float(value) * 3)
    rounded = round(count)
    if rounded < 0 or not np.isclose(count, rounded, rtol=1e-6, atol=2e-5):
        raise ValueError("inventory feature cannot be decoded")
    return rounded


def legacy_candidate(arrays, task, *, columns, verified_sha256, front_states=None):
    """Intersect the original mask with every relevant compatible V2 mask."""
    if verified_sha256 != V1_SHA256 or tuple(columns) != LEGACY_COLUMNS:
        raise ValueError("legacy layout requires verified package provenance")
    validate_arrays(arrays, task, columns)
    n = len(arrays["labels"])
    result = dict(arrays)
    result["vec"] = np.pad(arrays["vec"], ((0, 0), (0, len(APPENDED_MEAT_ITEMS))))
    result["mask"] = arrays["mask"].copy()
    reasons = []
    for i, vec in enumerate(arrays["vec"]):
        hand = VECTOR_HAND_ITEMS[int(np.argmax(vec[list(HAND_COLS)]))]
        state = {name: inventory_count(vec[index]) for name, index in INVENTORY_COLS.items()}
        state.update(food=float(vec[COLUMN_NAMES.index("food")]) * 20,
                     table_near=vec[COLUMN_NAMES.index("table_near")],
                     furnace_near=vec[COLUMN_NAMES.index("furnace_near")])
        raw = {} if front_states is None else front_states[i]
        known = {item: raw[item] for item in APPENDED_MEAT_ITEMS if item in raw and raw[item] is not None}
        unknown = set(APPENDED_MEAT_ITEMS) - set(known)
        explicit_hand = raw.get("hand")
        if hand == "other" and explicit_hand in APPENDED_MEAT_ITEMS:
            hand = explicit_hand
        hands = ("other", *APPENDED_MEAT_ITEMS) if hand == "other" else (hand,)
        # For a fixed hand, equip/eat depend on held-item existence and total meat;
        # smelting depends on raw-meat existence. Bound both held-item cases and
        # the all-empty/all-present extremes of the remaining unknown counts.
        allowed = arrays["mask"][i].copy()
        for held in hands:
            for rest in (0, 1):
                for held_count in ((0, 1) if held in unknown else (None,)):
                    state.update(dict.fromkeys(unknown, rest), **known)
                    if held_count is not None:
                        state[held] = held_count
                    state.update(hand=held, meat=sum(state[item] for item in MEAT_ITEMS),
                                 raw_meat=sum(state[item] for item in ANIMAL_MEAT.values()))
                    allowed &= action_mask(state)
        for j, item in enumerate(APPENDED_MEAT_ITEMS, len(LEGACY_COLUMNS)):
            if item in known:
                result["vec"][i, j] = np.log1p(known[item]) / 3
        if not allowed[arrays["labels"][i]]:
            reasons.append("label_masked_in_v2")
        else:
            result["mask"][i] = allowed
            reasons.append("legacy_conservative_mask" if unknown or hand == "other"
                           else "legacy_rebuilt_mask")
    return result, reasons


def native_row(pov, vec, mask, label, state, task):
    """Verify a native pre-state against the official named feature and mask implementation."""
    if not isinstance(label, (int, np.integer)) or isinstance(label, (bool, np.bool_)):
        raise ValueError("action label must be an integer")
    arrays = {"pov": pov[None], "vec": vec[None], "mask": mask[None],
              "labels": np.asarray([label], dtype=np.int64)}
    validate_arrays(arrays, task)
    expected = vectorize(state, TASK_INDEX[task])
    if not np.array_equal(mask, action_mask(state)) or not np.allclose(vec, expected, rtol=0, atol=2e-6):
        raise ValueError("native pre-state mismatch")
    return arrays


def mask_logits(logits, mask):
    """Shared inference/loss mask for NumPy fixtures and differentiable Torch tensors."""
    if mask.shape[-1:] != (33,) or logits.shape != mask.shape:
        raise ValueError("expected 33 logits and matching mask")
    if isinstance(logits, np.ndarray):
        if mask.dtype != np.bool_ or not mask.any(axis=-1).all() or not np.isfinite(logits[mask]).all():
            raise ValueError("invalid mask or legal logits")
        return np.where(mask, logits, -np.inf)
    import torch

    if mask.dtype != torch.bool or not mask.any(dim=-1).all() or not torch.isfinite(logits[mask]).all():
        raise ValueError("invalid mask or legal logits")
    return logits.masked_fill(~mask, -torch.inf)
