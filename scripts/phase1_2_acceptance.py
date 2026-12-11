"""Compute the two-defect acceptance verdicts from the joint-eval macro traces.

Read-only: consumes the completed macros.jsonl.gz replays under
runs/bc/phase1_2_joint_eval/eval/minerl and writes acceptance.json.
"""

import gzip
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/bc/phase1_2_joint_eval"
OUT = RUN / "eval" / "minerl"
SEEDS = (91031537, 91031551, 91031611)


def rows(seed):
    with gzip.open(OUT / ("seed_%d.macros.jsonl.gz" % seed), "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def table_verdict(trace):
    recalls = [r for r in trace
               if r["requested"]["skill_id"] == "gathering" and r["action"] == "chop"
               and r["state"].get("table_near") is True
               and (r["state_after"].get("crafting_table") or 0) > (r["state"].get("crafting_table") or 0)]
    by_index = {id(r): i for i, r in enumerate(trace)}
    immediate_replaces = 0
    reposition_after = 0
    for r in recalls:
        i = by_index[id(r)]
        following = [n for n in trace[i + 1:i + 5] if n.get("action")]
        if not following:
            continue
        if following[0]["requested"]["skill_id"] == "crafting" \
                and following[0]["action"] == "place_table":
            immediate_replaces += 1
        if any(n["requested"]["skill_id"] == "recovery" and n["requested"]["reason"] in
               ("table_recall", "table_clear") for n in following[:4]):
            reposition_after += 1
    normal_place = [r for r in trace if r["action"] == "place_table"]
    tools = [r for r in trace if r["requested"]["phase_id"] == "make_tools"
             and r["action"].startswith("craft_")]
    return dict(recall_windows=len(recalls),
                immediate_replaces_after_recall=immediate_replaces,
                reposition_after_recall=reposition_after,
                place_table_macros=len(normal_place),
                tool_craft_macros=len(tools),
                recall_ticks=[r["tick_before"] for r in recalls])


def shaft_verdict(trace):
    truncated = [r for r in trace if r.get("interrupted") in ("dig_overshot", "dig_target_reached")]
    overshot_site = [r for r in trace if r["requested"]["reason"] == "shaft_overshot"]
    site_dig = [r for r in trace if r["requested"]["phase_id"] == "site" and r["action"] == "dig_down"]
    dig_macros = [r for r in trace if r["requested"]["phase_id"] == "dig"]
    sealed = [r for r in trace if r["action"] == "seal_above"]
    return dict(truncated_dig_macros=[dict(tick=r["tick_before"], reason=r["interrupted"],
                                            depth=r.get("dig_depth"),
                                            emitted_steps=r.get("emitted_steps")) for r in truncated],
                shaft_overshot_windows=len(overshot_site),
                site_dig_down_macros=len(site_dig),
                dig_macros=len(dig_macros),
                seal_macros=len(sealed))


def main():
    result = {}
    for seed in SEEDS:
        trace = rows(seed)
        result[str(seed)] = dict(table=table_verdict(trace), shaft=shaft_verdict(trace),
                                 macros=len(trace))
    (RUN / "acceptance.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                         encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
