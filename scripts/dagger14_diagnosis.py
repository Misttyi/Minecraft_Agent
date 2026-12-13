"""Read-only analysis of archived DAgger1.4 trajectories. No game or Torch imports."""
import csv
import gzip
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "runs/bc/dagger14"
TOOLS = "tools_97532101"
DAY = "survive_day_97351104"


def traces():
    with (RUN / "comparison.csv").open(encoding="utf8") as f:
        for item in csv.DictReader(f):
            if item["arm"] != "DAgger1.4":
                continue
            name = item["task"] + "_" + item["seed"]
            path = RUN / "eval" / item["receipt_arm"] / name / "macros.jsonl.gz"
            assert hashlib.sha256(path.read_bytes()).hexdigest() == item["trace_sha256"]
            with gzip.open(path) as archive:
                rows = [json.loads(line) for line in archive]
            assert len(rows) == int(item["decisions"])
            yield name, rows


def attempts(rows):
    # A neural start and the inherited automatic second swing are one trial.
    # Do not credit another neural start or a future unrelated pickup.
    seen = False
    for i, x in enumerate(rows):
        g = x["grid"]
        if x["macro"] == "chop" and g and g[5] == 0:
            j = i + 1
            if j < len(rows) and rows[j]["macro"] == "chop" and not rows[j]["grid"]:
                j += 1
            duration = rows[j-1]["end"] - x["start"]
            pickup = (j < len(rows) and rows[j]["phase"] == "gathering/pickup"
                      and rows[j]["macro"] == "forward")
            before = rows[i-1]["inventory"]["log"] if i else 0
            outcome = any(z["inventory"]["log"] > before for z in rows[i:j+int(pickup)])
            yield dict(tick=x["start"], duration=duration, pickup=pickup, first=not seen,
                       gain=outcome, suggested=g[3], contact=g[6], peak=g[0], center=g[4],
                       offset=g[1:3], prior=bool(g[8]))
        seen |= bool(x["inventory"]["log"])


def prefix(x, y):
    return (x["phase"] == "goal:navigation" and x["macro"] == "look_level"
            and y["macro"] == "back")


def exits(rows):
    for i in range(len(rows)-10):
        x = rows[i]
        if not prefix(x, rows[i+1]):
            continue
        # Same denominator and post-macro positions as dagger14_report.
        route = next(z["grid"][5] for z in reversed(rows[:i]) if z["grid"])
        assert route in (0, 1)
        window = rows[i+1:i+31]
        gains = [j for j,z in enumerate(window, 1) if any(
            z["inventory"][k] > x["inventory"][k] for k in ("log","meat","coal"))]
        following = next((j for j,(a,b) in enumerate(zip(window,window[1:])) if prefix(a,b)), len(window))

        def classify(part):
            signals = [z for z in part if z["grid"] and z["grid"][5] == route]
            peaks = [z for z in signals if z["grid"][0] > (1.2, 2.85)[route]]
            if any(z["macro"] == ("chop", "attack")[route] for z in signals):
                return "acted"
            if not signals:
                return "route_missing"
            return ("weak", "one", "multiple")[min(len(peaks), 2)]

        moved = math.dist(rows[i+10]["pos"], x["pos"]) >= 3.5
        if moved and not gains:
            assert classify(window) == classify(window[:following])
        grids = [z["grid"] for z in window if z["grid"] and z["grid"][5] == route]
        if gains:
            assert window[gains[0]-1]["inventory"]["log"] > x["inventory"]["log"]
        yield dict(tick=x["start"], route=route, moved=moved, gain=bool(gains),
                   span=len(window), overlap=following < len(window), stage=classify(window),
                   next_gain=gains[0] if gains else None, prior=any(g[8] for g in grids),
                   repeated=sum(g[0] > (1.2, 2.85)[route] for g in grids) >= 2)


def seal(rows):
    i = next(j for j,z in enumerate(rows) if z["macro"] == "seal_above")
    tail = rows[i:]
    assert [x["macro"] for x in tail] == (["seal_above"]*4+["sneak"])*134
    assert all(x["pos"] == tail[0]["pos"] and x["inventory"] == tail[0]["inventory"]
               and not x["sky"] for x in tail)
    quarry = next(j for j,z in enumerate(rows) if z["grid"] and z["grid"][5] == 2)
    start, end = rows[quarry-1]["pos"], rows[i-1]["pos"]
    return dict(start=tail[0]["start"], end=tail[-1]["end"], duration=tail[-1]["end"]-tail[0]["start"],
                macros=Counter(x["macro"] for x in tail), quarry_y=start[1], seal_y=end[1],
                horizontal_from_quarry=round(math.dist(start[::2],end[::2]),2))


def identity_pairs():
    # Teacher-selected identities are for counting available supervision only.
    pairs = Counter()
    corpora = [(ROOT/"evidence/agent2/phase3_skill_demos/raw", "trace.jsonl.gz", "meta"),
               (ROOT/"runs/bc/phase3_1/collection", "steps.jsonl.gz", "evidence")]
    for base, filename, key in corpora:
        for path in sorted(base.glob("*/"+filename)):
            last = None
            with gzip.open(path) as f:
                for line in f:
                    target = (json.loads(line)[key].get("target") or {}).get("id")
                    if last and target:
                        pairs["same" if target == last else "switch"] += 1
                    last = target
    return pairs


def main():
    data = dict(traces())
    assert len(data) == 21
    cuts = {k:list(attempts(t)) for k,t in data.items()}
    case = cuts[TOOLS]
    assert len(case) == 16 and all(x["duration"] == 96 and x["first"] and not x["gain"] for x in case)
    assert sum(x["macro"] == "chop" for x in data[TOOLS]) == 32
    contrast = [x for k,v in cuts.items() if k != TOOLS for x in v if x["first"]]
    summary = {}
    for positive in (False,True):
        group = [x for x in contrast if (x["contact"] > 0) == positive]
        summary[str(positive)] = dict(n=len(group),gains=sum(x["gain"] for x in group))
    events = [dict(name=k,**x) for k,v in data.items() for x in exits(v)]
    failed = [e for e in events if e["moved"] and not e["gain"]]
    assert len(events) == 112 and len(failed) == 73
    assert all(e["moved"] for e in events if e["gain"])
    first = Counter()
    for rows in data.values():
        for i,x in enumerate(rows):
            if not x["inventory"]["log"]:
                continue
            if x["macro"] == "chop" and not x["grid"] and i and rows[i-1]["macro"] == "chop":
                first["second_chop"] += 1
            else:
                first[x["macro"]] += 1
            break
    assert sum(first.values()) == 14
    report = dict(first_log_on=first,tools=case, other_first_log=summary, seal=seal(data[DAY]),
                  adjacent_teacher_ids=identity_pairs(), windows=len(events),
                  moved=sum(e["moved"] for e in events), gains=sum(e["gain"] for e in events),
                  short=sum(e["span"]<30 for e in events), overlap=sum(e["overlap"] for e in events),
                  failed_after_move={name:Counter(e["stage"] for e in failed if e["route"]==r)
                                     for r,name in enumerate(("wood","hunt"))},
                  repeated_with_prior=sum(e["repeated"] and e["prior"] for e in failed),
                  windows_detail=events)
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
