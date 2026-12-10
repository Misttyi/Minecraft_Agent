"""Isolated32-action mock for a candidate controller; never starts a real environment."""
import argparse,importlib,json
from .record import H,ROOT,digest
from .runtime import source_hashes
from .live_io import Capture,append,write_json,finalize
from .verify import validate_record
from mc_rl.macros import MACROS

def main(revision,seed=720102):
    module=importlib.import_module('.controller_revision%d'%revision,__package__)
    folder=H/('revision%d_mock'%revision);folder.mkdir(exist_ok=False)
    hashes=source_hashes();candidate=H/('controller_revision%d.py'%revision)
    hashes[candidate.relative_to(ROOT).as_posix()]=digest(candidate)
    for path,sha in hashes.items():
        target=folder/'source_snapshot'/path;target.parent.mkdir(parents=True,exist_ok=True)
        target.write_bytes((ROOT/path).read_bytes());assert digest(target)==sha
    teacher=module.SupplementTeacher(seed);env=Capture('mock',folder,teacher)
    try:
        obs=env.reset('survive_day',seed);env.persist_boundary(obs)
        for i in range(32):
            write_json(folder/'ledger.json',dict(kind='mock',macro_limit=32,reserved_macros=i+1,real_reset_attempts=0))
            action=teacher.act(env.state,env.priv,env.mem,env.tracker);index=MACROS.index(action)
            if not obs['mask'][index]:raise ValueError('masked fixture action')
            append(folder/'dispatch.jsonl',dict(teacher.intent,eligibility='diagnostic',step=i,action=index,
                macro=action,tick_before=env.mem.ticks,evidence_frames=[i],controller_events=teacher.outcomes))
            obs,_,done,_=env.step(index);env.persist_boundary(obs)
            if done:break
    finally:env.close()
    metadata=dict(seed=seed,world_id='minerl:'+str(seed),task='survive_day',split='diagnostic',kind='mock',
        action_repeat=8,official_commit='3add573f62ec1aad576012ef38c02cc73bac0edb',
        teacher='SupplementTeacher_revision%d_draft'%revision,source_hashes=hashes,
        recording_stop='diagnostic_macro_limit',error=None)
    n,pending=finalize(folder,metadata);_,_,m=validate_record(folder)
    print(json.dumps(dict(revision=revision,mock_actions=n,boundaries=len(m['trace']),pending=pending,real_resets=0)))
if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--revision',type=int,required=True)
    parser.add_argument('--seed',type=int,default=720102);args=parser.parse_args()
    main(args.revision,args.seed)
