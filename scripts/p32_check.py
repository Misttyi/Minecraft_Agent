"""No game launches. Frozen replay, split checks, artifact verification."""
from pathlib import Path
import numpy as np
import torch
from mc_rl.phase32_final import load_phase32, SHA, ROOT32 as out
from mc_rl.tasks import TASK_NAMES
from mc_rl.phase2_dagger.evaluate import write_json,read_json,file_sha
from scripts.p32_receipt import test_control, PREV
from scripts.dagger12_eval import PATHS


def run():
    torch.set_num_threads(2)
    test_control()
    tr=read_json(out/"training.json")
    cfg=read_json(out/"config.json")
    rows=read_json(out/"manifest.json")
    assert all(file_sha(f)==v for f,v in cfg["sha256"].items())
    assert tr["config_sha256"]==file_sha(out/"config.json")
    assert max(tr["history"],key=lambda r:r["rank"])==tr["selected"]
    assert tr["selected"]["sha256"]==SHA==tr["sha256"]==file_sha(out/"bc.pt")
    assert sum(tr["draws"])==cfg["steps"]*sum(cfg["counts"])
    assert len(rows)==len(tr["draws"]) and all(r["split"]=="train" or not n for r,n in zip(rows,tr["draws"]))
    assert not any(r["action"] for r in rows if r["parent_index"] is None)
    for r in tr["history"]:
        assert file_sha(out/("step%d.pt"%r["step"]))==r["sha256"]
    imgs=np.load(PREV/"samples.npz")["pov"]
    for i,name in enumerate(TASK_NAMES):
        a=load_phase32(name)
        a.reset()
        assert a.task==name
        log={}
        mask=np.ones(33,bool)
        mask[11]=False
        obs=dict(pov=imgs[i],mask=mask)
        a.aim({},obs,log)
        assert len(log["grid"])==7 and np.isfinite(log["grid"][-1])
        for j in (1,2):
            assert a.infer(obs,log,j)[3]!="attack" and log["grid"][5]==j
    files=[Path(f) for f in ("scripts/p32_check.py","scripts/p32_eval.py","scripts/p32_receipt.py",
             "mc_rl/phase32.py","mc_rl/phase32_final.py","mc_rl/phase31.py","mc_rl/phase3.py",
             "mc_rl/macros.py","mc_rl/skill_bc.py","scripts/dagger12_eval.py")]
    files.extend([PATHS["dagger12"],out/"training.json",out/"config.json",out/"bc.pt"])
    write_json(out/"inference.json",dict(sha256={f.resolve().relative_to(Path.cwd()).as_posix():file_sha(f) for f in files},
        factory="mc_rl.phase32_final.load_phase32",tasks=list(TASK_NAMES),repeat=8,resolution=[64,64],
        macro_limit=4000,teacher_calls=0,new_train_steps=0,new_train_worlds=0,
        updates_discarded=90,reason="validation background index error on first attempt",updates=450,
        selected_step=tr["selected"]["step"],eval_cap=28,screen_started=5))
    print("verified",len(TASK_NAMES),"tasks",len(rows),"rows",SHA)


if __name__=="__main__":
    run()
