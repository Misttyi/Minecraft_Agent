from common import *
from concurrent.futures import ThreadPoolExecutor
import statistics,subprocess
CANDIDATES=["stage2.pt","stage4.pt"]
DEV=[(36306,"wood"),(36307,"survive_day"),(36308,"nightfall"),(36309,"survive_day")]
def evaluate(name,seed,task):
    guard(seed,"dev")
    path=f"dev/{name}_{seed}.json"
    if not (D/path).exists():
        from roll import rollout
        r=rollout("dev",task,seed,D/name)
        r.update(candidate=name,sha=sha(D/name))
        write(path,r)
    assert read(path)["sha"]==sha(D/name)
def run(item):
    name,seed,task=item
    for k in range(3):
        if not subprocess.call([sys.executable,__file__,name,str(seed),task]):return
    raise RuntimeError(item)
def select_model():
    assert not (D/"freeze.json").exists()
    write("status.json",dict(msg="在独立真实地图比较第 2、4 批检查点"))
    spec=dict(candidates=CANDIDATES,worlds=DEV,priority=["alive_days","roof_before_12000","worlds_with_wood","mean_score","lower_rotation","latest"])
    if (D/"criteria.json").exists():
        assert read("criteria.json")==json.loads(json.dumps(spec))
    else:write("criteria.json",spec)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(run,[(c,s,t) for s,t in DEV for c in CANDIDATES]))
    results={}
    from survive_day.scoring import completed_day
    for c in CANDIDATES:
        rows=[read(f"dev/{c}_{s}.json") for s,t in DEV]
        results[c]=[sum(completed_day(r) for r in rows if r["task"]=="survive_day"),
           sum((r.get("roof") or 1e9)<12000 for r in rows),
           sum(r["wood"]>0 for r in rows),statistics.mean(r["score"] for r in rows),
           -statistics.mean(r["turn"] for r in rows),CANDIDATES.index(c)]
    name=max(CANDIDATES,key=results.get)
    write("selection.json",dict(selected=name,sha=sha(D/name),rank=results))
    write("status.json",dict(msg="独立开发验证已完成，待冻结"))
if __name__=="__main__":
    if len(sys.argv)>1:evaluate(sys.argv[1],int(sys.argv[2]),sys.argv[3])
    else:select_model()

