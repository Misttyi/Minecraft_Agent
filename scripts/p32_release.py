"""Package existing runtime contracts and verify the immutable evidence."""
from pathlib import Path
from scripts.p32_check import run, read_json, file_sha, write_json, out, PATHS
from scripts.phase1_2_manager import DISPATCH, CONDITION_MAP, RUN, WEIGHTS, DATA, material
from mc_rl.phase2_dagger.constants import M13_HASHES


def main():
    run()
    dispatch,routes=material()
    assert len(dispatch.conditions)==39
    for name in ("config","inference","stage"):
        for p,h in read_json(out/f"{name}.json")["sha256"].items():
            assert file_sha(p)==h,p
    for p,h in read_json(out/"pilot/stage.json")["sha256"].items():
        if p!="scripts/p32_receipt.py":  # Original script is pinned in the pilot commit.
            assert file_sha(p)==h,p
    files=[DISPATCH,CONDITION_MAP,RUN/"routes.json",WEIGHTS,DATA/"package_manifest.json",PATHS["dagger12"],
           out.parent/"phase3_1/bc.pt",out.parent/"phase3_skills/bc.pt",Path("mc_rl/phase32_bc.py"),
           Path("mc_rl/phase2_dagger/evaluate.py"),Path("scripts/phase1_2_manager.py"),
           Path("scripts/p32_report.py"),Path("scripts/p32_release.py")]+list(map(Path,M13_HASHES))
    files.extend(f for f in out.glob("*.*") if f.name!="release.json")
    files.append(out/"pilot/stage.json")
    assert read_json(out/"budget.json")["total_new_evaluation"]["starts"]==28
    assert len(read_json(out/"stage.json")["rows"])==23
    payload=dict(status="research_only_keep_existing_release",agent4="DAgger1.2 + M1.3",
                 candidate="mc_rl.phase32_final.load_phase32",pilot_commit="e087de311cd3c59dd39aae7092a56503ead33674",
                 candidate_commit="a801fc3bf5e23fb9867f60a7287838b8c600ff71",
                 conditions={name:entry["id"] for name,entry in dispatch.conditions.items()},
                 routes=routes,sha256={p.resolve().relative_to(Path.cwd()).as_posix():file_sha(p) for p in files})
    write_json(out/"release.json",payload)
    print(len(payload["sha256"]),"files plus stage and training manifests verified")


if __name__=="__main__":
    main()
