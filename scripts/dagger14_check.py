"""Offline gradient artifact, causality, tracking and no-progress regressions."""
from collections import Counter
import gzip
import json
import torch
from mc_rl.dagger14 import load_dagger14,ROOT14 as out,SHA,Progress,ROOT32
from mc_rl.dagger14_memory import align,describe
from mc_rl.phase2_dagger.evaluate import read_json,file_sha,write_json
from mc_rl.tasks import TASK_NAMES
from scripts.dagger14_eval import GROUPS,ARM
from scripts.p31_data import OUT as old
import numpy as np


def main():
    cfg=read_json(out/"config.json")
    tr=read_json(out/"training.json")
    assert tr["config"]==file_sha(out/"config.json")
    for k,h in cfg["sha256"].items():assert file_sha(k)==h,k
    for x in tr["history"]:
        assert file_sha(out/("step%d.pt"%x["step"]))==x["sha256"]
    assert tr["weights"]==file_sha(out/"bc.pt")==SHA
    assert tr["selected"]==max(tr["history"],key=lambda x:x["full"]["score"])
    seq=read_json(out/"sequences.json")
    rows=read_json(seq["original"])
    assert len(rows)==len(tr["draws"])==len(seq["history"])
    for row,idx,count in zip(rows,seq["history"],tr["draws"]):
        assert row["split"]=="train" or not count
        assert seq["frames"][idx[-1]][2]==row["pov"]
        for gap,i in enumerate(reversed(idx)):
            if i>=0:assert seq["frames"][i][:2]==[row["seed"],row["step"]-gap]
    # 15 degrees clockwise should move the old centre to the left.
    oldmap=torch.zeros(1,1,32,32)
    oldmap[:,:,16,16]=1.
    poses=torch.zeros(1,2,8)
    poses[0,1,0]=15.
    rotated,_=align(oldmap,poses)
    assert int(rotated.argmax())%32==14
    poses[0,1,0]=0.
    poses[0,1,1]=15.
    assert int(align(oldmap,poses)[0].argmax())//32==14
    # Replay the failed mining trace only until the first divergence.
    trace=ROOT32/"eval/final/torch_97351010/macros.jsonl.gz"
    data=[json.loads(l) for l in gzip.open(trace)]
    guard=Progress()
    for i,x in enumerate(data[300:330]):
        s=dict(pos=x["pos"],pitch=x["pitch"],yaw=0,log=0,coal=0,meat=0)
        if guard.step(s,x["macro"],2):break
    assert guard.recovery and i<=22
    assert not guard.step(dict(s,coal=1),"chop",2) and not guard.recovery
    g=Progress()
    assert g.step(s,None,0) is None and g.step(s,"chop",0) is None
    p=np.load(old/"samples.npz")["pov"]
    for task in TASK_NAMES:
        agent=load_dagger14(task)
        agent.reset()
        assert agent.task==task and not agent.frames
    obs=dict(mask=np.ones(33,bool))
    obs["mask"][11]=False
    for j in range(5):
        obs["pov"]=p[j]
        agent.mem.decisions=j
        s["pos"]=(j,0,0)
        log={}
        assert agent.enter(s,obs,log,1) is None
        res=agent.infer(obs,log,1)
        assert res[3]!="attack" and log["grid"][7]==min(j+1,4)
    agent.mem.decisions+=2
    agent.enter(s,obs,{},1)
    assert len(agent.frames)==1
    agent.reset()
    assert not agent.frames and not agent.lock and not agent.guard.history
    with torch.no_grad():
        images=torch.from_numpy(p[:3])
        m,a,h=describe(agent.spatial,images)
        logits,fields,hit=agent.spatial.predict(images,torch.arange(3),torch.ones(3,33,dtype=torch.bool))
        assert torch.allclose(fields,m) and torch.allclose(h[:,0],hit)
        assert torch.allclose(logits,a[torch.arange(3),torch.arange(3)],atol=1e-5)
    print("verified",len(rows),"endpoints",len(TASK_NAMES),"loaders, escape at boundary",i+1)


if __name__=="__main__":
    main()
