"""Verify delivery, reconstruct train-only and held-out temporal examples without changing source artifacts."""
import json, torch
import os, sys, types
# Linux-only training script imported by the upstream agent. Never use its lock here.
if os.name=='nt':
    sys.modules.setdefault('fcntl', types.ModuleType('fcntl'))
from pathlib import Path
from collections import Counter
from scripts import dagger14_train as data, agent3_final_check as test
from mc_rl.agent3_final import load_agent, SHA
from mc_rl.phase0_v2_data import file_sha
from mc_rl.macros import MACRO_INDEX
out=Path('runs/dapg/d14')
out.mkdir(parents=True,exist_ok=True)
def read(path):return json.loads(Path(path).read_text(encoding="utf8"))
def verify(path,value):
    if 'original' in value:value['original']=Path(value['original']).as_posix()
    if 'sha256' in value:value['sha256']={Path(k).as_posix():v for k,v in value['sha256'].items()}
    assert value==read(path),path
def main():
    torch.set_num_threads(3)
    m=read('runs/bc/agent3_final/manifest.json')
    for f,h in m['dependencies_and_evidence'].items():assert file_sha(Path(f))==h,f
    assert file_sha(Path('runs/bc/agent3_final/bc.pt'))==m['raw_weights_sha256']==SHA
    print('MANIFEST_OK',len(m['dependencies_and_evidence']),SHA)
    test.write_json=lambda path,value:(out/'interface.json').write_text(json.dumps(value,indent=2))
    test.main()
    data.write_json=verify
    cache,index,z,r,a,roll,train,known,truth=data.build()
    rows=read('runs/bc/phase3_2/manifest.json')
    assert not {x['seed'] for x in rows}.intersection(range(91824000,91824100))
    print('TEMPORAL_OK',len(rows),Counter((x['route'],x['split']) for x in rows if x['action']))
    torch.save((cache,index,z,r,a,roll,train,known,truth),out/'examples.pt')
    print('CACHE_OK',file_sha(out/'examples.pt'))
if __name__=='__main__':main()
