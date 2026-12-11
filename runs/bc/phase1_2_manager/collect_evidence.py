"""Extract the two defect windows from the frozen B real replays into a JSON ledger."""

import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
BC_RUN = ROOT / "runs/bc/phase1_1_bc"
OUT = ROOT / "runs/bc/phase1_2_manager"


def rows(seed):
    path = BC_RUN / ("eval/minerl/seed_%d.macros.jsonl.gz" % seed)
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def pick(row, fields):
    return {key: row.get(key) for key in fields}


def main():
    recall_37 = rows(91031537)
    recall_51 = rows(91031551)
    evidence = {
        "table_recall": [
            {"seed": 91031537, "window": "806-811",
             "rows": [pick(r, ("macro_step", "tick_before", "tick_after", "requested", "action",
                               "action_source", "state", "state_after")) for r in recall_37[806:812]]},
            {"seed": 91031551, "window": "264-265",
             "rows": [pick(r, ("macro_step", "tick_before", "tick_after", "requested", "action",
                               "action_source", "state", "state_after")) for r in recall_51[264:266]]},
        ],
        "shaft_overshoot": [
            {"seed": 91031551, "window": "1047-1052",
             "rows": [pick(r, ("macro_step", "tick_before", "tick_after", "requested", "action",
                               "action_source", "course_mask", "state", "state_after"))
                      for r in recall_51[1047:1053]]},
        ],
        "notes": [
            "table_recall: gathering/locate picks chop with table_near=true while crafting_table rises and log is unchanged; the next macro immediately re-places at the same position.",
            "shaft_overshoot: rule digging drops y from 64 to 60 across macros 1047-1049, then shaft_overshot returns shelter/site but the BC keeps choosing dig_down because the course mask still allows it.",
        ],
    }
    (OUT / "replay_evidence.json").write_text(
        json.dumps(evidence, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print("wrote", OUT / "replay_evidence.json")


if __name__ == "__main__":
    main()
