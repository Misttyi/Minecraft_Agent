"""Check the distributed files without loading PyTorch or starting Minecraft."""
import csv
import hashlib
import json
import re
from pathlib import Path

root = Path(__file__).resolve().parents[1]
results = root / "results"


def read(name):
    return json.loads((results / name).read_bytes())


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = read("manifest.json")
    original = read("freeze.json")
    for name, h in manifest["sha256"].items():
        check(digest(root / name) == h, name)
    for path, h in original["hash"].items():
        if path.startswith("survive_day/") or path == "mc_rl/tasks.py":
            check(digest(root / path) == h, path)
    for path in (root / "code" / "mc_rl").glob("*.py"):
        check(digest(path) == digest(root / "mc_rl" / path.name), path)
    for name in ("general_student", "skills"):
        path = "code/" + name + ".py"
        check(digest(root / "code/route3" / (name + ".py")) ==
              original["hash"]["frozen/offline3/" + path], name)
    for name, key in (("best", "sha"), ("skill", "skill")):
        check(digest(root / "weights" / (name + ".pt")) == original[key], name)
    check(not (root / "code/survive_day").exists(), "Forbidden evaluator overlay")
    check(not (root / "code/mc_rl/tasks.py").exists(), "Forbidden task overlay")
    seeds = read("policy.json")["seeds"]
    check(len(set(seeds)) == 10, "Fixed seeds")
    for arm in ("policy", "noop", "daytime", "random_macro"):
        r = read(arm + ".json")
        check([x["seed"] for x in r["episodes"]] == seeds, arm)
    ledger = read("budget.json")
    counts = [sum(r[k] for r in ledger["student_runs"]) for k in ("decisions", "episodes", "pending")]
    check(counts == ledger["totals"] == original["account"] == [87928, 100, 0], "Training budget")
    check(ledger["sha256"] == original["ledger"], "Ledger hash")
    all_runs = read("summary.json")
    pairs = set()
    for arm, rows in all_runs.items():
        for r in rows:
            pairs.add((arm, r["seed"]))
            check(r["started"] > original["time"] and r["freeze"] == digest(results / "freeze.json"), arm)
            check(r["calls"] == r["n"], "Missing model call")
            check((results / r["replay"]).is_file(), r["replay"])
    check(len(pairs) == 160 and pairs == set(map(tuple, original["jobs"])), "Evaluation set")
    with (results / "scores.csv").open(encoding="utf-8-sig", newline="") as f:
        scores = list(csv.reader(f))[1:]
    check(len(scores) == 490 and all((results / r[-1]).is_file() for r in scores), "Scores")
    for f in [root / "README.md", root / "work_report.md", results / "ablation.md",
              results / "failures.html", results / "dashboard.html"]:
        text = f.read_text(encoding="utf8")
        links = re.findall(r'\]\(<?([^)>]+)>?\)', text) + re.findall('href="([^"]+)"', text)
        for link in links:
            check((f.parent / link).exists(), (f.name, link))
    print("OK: release files, frozen policy, evaluator, 160 episodes and 490 milestone records")


if __name__ == "__main__":
    main()

