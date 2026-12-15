from pathlib import Path
import os,sys,time,json,hashlib,sqlite3
D=Path(__file__).resolve().parent
ROOT=next(p for p in D.parents if (p/"survive_day").is_dir())
sys.path.insert(0,str(ROOT))
from survive_day.constants import EVAL_SEEDS
OLD=ROOT/"frozen/final3"
LEDGER=D/"budget.sqlite3"
TASKS="survive_day explore wood craft tools hunt eat shelter nightfall torch".split()
SPLITS=dict(wood=range(45100,45118),food=range(45200,45228),mine=range(45300,45308),holdout=range(46100,46105))
BASE=ROOT/"frozen/general3"
LEDGER=D.parent/"general3/budget.sqlite3"
FOCUS="wood craft tools hunt eat torch".split()
flat=sum((list(v) for v in SPLITS.values()),[])
assert len(flat)==len(set(flat)) and not set(flat)&set(EVAL_SEEDS)
def guard(seed,split):
    if seed not in SPLITS[split] or seed in EVAL_SEEDS: raise ValueError((seed,split))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read(p):return json.loads((D/p).read_bytes())
def write(path,obj):
    path=D/path
    path.parent.mkdir(exist_ok=True,parents=True)
    tmp=path.with_suffix(".tmp."+str(os.getpid()))
    tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf8")
    tmp.replace(path)
def account():
    with sqlite3.connect(LEDGER.as_uri()+"?mode=ro&immutable=1",uri=True,timeout=8) as db:
        rows=db.execute("select metadata,decisions,episodes,pending,crashes,stop_reason from training_runs order by id").fetchall()
    n,e,p=[sum(r[i] for r in rows) for i in (1,2,3)]
    assert n<=100000 and e+p<=100
    return n,e,p,rows


BUDGET_HASH="3a46037b7393c65bf92bc6607447cc55ae2f2bc04df274251fb14f638ba703bc"
def check():
    if sha(LEDGER)!=BUDGET_HASH or account()[:3]!=(87928,100,0):raise RuntimeError("ledger changed")
def open_training():
    check()
    if (D/"freeze.json").exists() or (ROOT/"frozen/offline3").exists():raise RuntimeError("locked")
