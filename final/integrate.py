"""Reproduce the Agent 1 import of the real baselines without changing model files."""
import hashlib
import json
from pathlib import Path
import shutil
import statistics

ROOT = Path(__file__).resolve().parent
V = ROOT/'Minecraft_V15'
TA = ROOT/'course'
OLD = ROOT.parent/'Homework2-MC-main'
RESULT = V/'results'
SEEDS = [11,23,47,83,149,211,307,401,503,607]
BASE = ['noop','daytime','random_macro']
FROZEN = '888d022facc4779017a879fbe57ec7b2037a67a8d033400cdffa5f156b6af471'
ACTOR = '25aa0165999ecf6ff3d9a54672ccfa5241ae31c0addafe9879ab95828d47e2c9'

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def read(p):
    return json.loads(p.read_bytes())

def save(p, data):
    p.parent.mkdir(exist_ok=True, parents=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2)+'\n', encoding='utf8')

def validate(data):
    rows = data['episodes']
    assert data['seeds'] == [r['seed'] for r in rows] == SEEDS
    assert data['pov_size'] == [64,64] and data['completion_threshold']==23800
    assert data['max_episode_steps'] == 24000
    for row in rows:
        assert 0 < row['survival_steps'] <= 24000
        assert row['completed_day'] == (row['survival_steps']>=23800 and row['alive'] and row['life']>0)
    assert data['median_survival_steps'] == statistics.median(r['survival_steps'] for r in rows)
    for key in ('completed_day','survived_day'):
        assert data[key+'_count'] == sum(r[key] for r in rows)
    return rows

def verify():
    files = [p.relative_to(TA) for p in (TA/'survive_day').rglob('*') if p.is_file()]
    files += [Path('mc_rl/tasks.py')]
    assert all(sha(V/p)==sha(TA/p) for p in files)
    assert sha(V/'weights/best.pt') == ACTOR
    return {p.as_posix():sha(V/p) for p in files}

def integrate():
    locked = verify()
    src = OLD/'runs/final3'
    assert sha(src/'freeze.json') == FROZEN
    frozen = read(src/'freeze.json')['files']
    script = OLD/'frozen/final3/mc_rl/agents.py'
    assert sha(script)==frozen['mc_rl/agents.py']
    RESULT.mkdir(exist_ok=True)
    proof = {'freeze':FROZEN,'framework':locked,'actor':ACTOR,'baselines':{}}
    for arm in BASE:
        path = src/'eval'/(arm+'.json')
        data = read(path)
        assert data['action_repeat']==1 and data['environment']=='minerl' and data['arm']==arm
        for r in validate(data):
            assert r == read(src/'eval'/arm/('seed_%s.json'%r['seed']))
            assert r['freeze_sha256']==data['freeze_sha256']==FROZEN
            assert r['environment']=='minerl' and r['minerl_version']=='0.4.4'
            assert r['arm']==arm and r['network_calls']==0
        shutil.copyfile(path, RESULT/path.name)
        proof['baselines'][arm]=dict(sha256=sha(path),median=data['median_survival_steps'],
                                      completed=data['completed_day_count'])
    # Keep the v1.2 PolicyAgent signature. Only DaytimeScript and its import change.
    orig = (TA/'mc_rl/agents.py').read_text(encoding='utf8').split('class DaytimeScript')[0]
    orig = orig.replace('MACROS, action_mask','MACROS, MACRO_INDEX, action_mask')
    day = script.read_text(encoding='utf8').split('class DaytimeScript')[1]
    (V/'mc_rl/agents.py').write_bytes((orig+'class DaytimeScript'+day).encode())
    proof.update(daytime_source=sha(script),agents=sha(V/'mc_rl/agents.py'))
    save(V/'evidence/agent1/baselines.json',proof)
    print(proof['baselines'])

if __name__=='__main__':
    integrate()
