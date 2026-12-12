"""Rebuild the reviewed DAgger1.2 dataset from exact query observations."""
import gzip
import json
import hashlib
from collections import Counter
import numpy as np

from mc_rl.macros import MACROS, MACRO_INDEX
from mc_rl.phase2_dagger.conditions import training_slice_for
from mc_rl.phase2_dagger.constants import DATA, BC_RUN
from scripts.dagger12_collect import OUT, OLD, SPEC, read_json, write_json, file_sha

# Manual inspection of unmodified 64x64 frames. Keys are world suffix and
# macro boundary, not action choices or runtime policy inputs.
REVIEW = {
    1: {"birch ahead or slightly off centre": [25, 28, 41, 49, 70, 104, 107],
        "visible oak directly ahead": [115]},
    2: {"birch to left": [32], "birch to right": [36, 55],
        "detached white birch drop beneath floating trunk, left then centred": [58, 59]},
    3: {"spruce right of crosshair": [37, 44, 99],
        "spruce on left under canopy": [76, 107, 214]},
    4: {"oak just right of centre, then aligned": [79, 82]},
    5: {"visible elevated trunk": [20, 85],
        "stump below centre": [33, 193], "bark on left at river": [104, 110],
        "overhead log offset left": [149, 155, 165], "oak on left or straight ahead": [187, 190],
        "visible trunk left of cow": [275, 289], "trunk just right of centre": [298],
        "left trunk at forest edge": [329]},
}
# Student/expert agreements replayed only as harvest anchors.
ANCHORS = {1: [23, 72, 119], 2: [105], 3: [45], 4: [80], 5: [3, 21, 34, 105]}
DEST = OUT / "data"


def annotation(r):
    world, i = r["seed"] % 100, r["step"]
    q = r["query"]["proposal"]
    if (world, i) == (3, 323):
        # Public stuck scalar, visible dirt ledge and failed forward. Same
        # heading in the next jump; persistent gain in the following window.
        w, s = r["window"], r["state_before"]
        assert (s["stuck"] >= 1 and r["vec"][15] > 0 and MACROS[r["student_action"]] == "forward"
                and w[1]["action"] == "forward_jump" and w[1]["state"]["yaw"] == s["yaw"]
                and w[3]["state"]["pos"][1] >= s["y"] + .9)
        return "offline", "forward_jump", "visible dirt step; forward stalled, same-heading jump climbed"
    if i in ANCHORS[world]:
        assert r["rejection_reason"] == "no_disagreement" and q["action"] == "chop"
        assert r["priv_before"]["ray"]["type"] == "log" and q["pixel_evidence"]
        return "agreement", "chop", "visible central trunk with expert and student chop"
    for evidence, steps in REVIEW[world].items():
        if i in steps:
            assert not r["rejection_reason"] and (q.get("pixel_evidence") or q.get("roi")) and not q.get("diagnostic_only")
            if r["executed_source"] == "expert":
                assert r["success"]
                return "intervention", q["action"], evidence
            assert r["eligibility"] == "shadow"
            return "shadow", q["action"], evidence
    return None


def main():
    ids = {k: v["id"] for k, v in read_json(BC_RUN / "condition_map.json")["conditions"].items()}
    frozen = OLD / "data"
    old = np.load(frozen / "dagger.npz", allow_pickle=False)
    arrays = {k: list(old[k]) for k in old.files}
    meta = read_json(frozen / "manifest.json")["rows"]
    assert len(meta) == len(arrays["labels"]) == 21
    for i, m in enumerate(meta):
        m.update(source="inherited", label=MACROS[int(arrays["labels"][i])])
    seen = set()
    worlds, audit = [], []
    for seed in SPEC["collection"]:
        base = OUT / "collection" / ("seed_%s" % seed)
        result = read_json(base.with_suffix(".json"))
        assert result["status"] == "completed"
        frames = np.load(base.with_suffix(".pov.npz"))
        pov, ticks = frames["pov"], frames["ticks"]
        counts, skills, rejects = Counter(), Counter(), Counter()
        with gzip.open(base.with_suffix(".queries.jsonl.gz"), "rt") as stream:
            rows = [json.loads(line) for line in stream]
        assert len(rows) == result["queries"]
        for r in rows:
            i = r["pov_index"]
            vec = np.array(r["vec"], np.float32)
            assert ticks[i] == r["tick_before"] and r["state_after"] and vec.shape == (67,)
            digest = hashlib.sha256(pov[i].tobytes() + vec.tobytes()).hexdigest()
            assert digest == r["pre_sha256"]
            verdict = dict(row_id=r["row_id"], step=i, world=seed)
            audit.append(verdict)
            approved = annotation(r)
            if not approved:
                s = r["state_before"]
                reason = r["rejection_reason"] or r["failure_reason"] or (
                    "tools_already_present" if s["wooden_sword"] and s["wooden_pickaxe"]
                    else "insufficient_or_redundant_pov_evidence")
                rejects[reason] += 1
                verdict.update(admitted=False, reason=reason)
                continue
            source, label, evidence = approved
            idx = MACRO_INDEX[label]
            condition = r["actual_condition"]
            assert r["effective_mask"][idx] and r["course_mask"][idx] and digest not in seen
            assert (idx == r["student_action"]) == (source == "agreement")
            seen.add(digest)
            counts[source] += 1
            skills[condition] += 1
            for k, value in dict(pov=pov[i], vec=vec, mask=r["effective_mask"],
                                 labels=idx, conditions=ids[condition]).items():
                arrays[k].append(value)
            verdict.update(admitted=True, source=source, label=label, reason=evidence)
            meta.append(dict(verdict, world_id=str(seed), actual_condition=condition,
                             rollin=r["rollin"], executed_action=MACROS[r["executed_action"]],
                             student_action=MACROS[r["student_action"]], pre_sha256=digest,
                             correction_kind="unstick" if source == "offline" else r["correction_kind"]))
        worlds.append(dict(result, accepted=counts, conditions=skills, excluded=rejects))
    for r in meta:
        r["slice"] = training_slice_for(r["actual_condition"], r["label"], r["correction_kind"])
    DEST.mkdir(exist_ok=True)
    np.savez_compressed(DEST / "dagger.npz", **{k: np.asarray(v, old[k].dtype) for k,v in arrays.items()})
    write_json(DEST / "admission.json", audit)
    write_json(DEST / "worlds.json", worlds)
    sources = Counter(r["source"] for r in meta)
    write_json(DEST / "manifest.json", dict(rows=meta, count=len(meta), sources=sources,
               data_sha256=file_sha(DEST / "dagger.npz"), conditions=ids,
               bc_package=read_json(DATA / "package_manifest.json")["package_sha256"]))
    print(sources, Counter(r["slice"] for r in meta))


if __name__ == "__main__":
    main()
