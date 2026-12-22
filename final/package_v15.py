"""Assemble and independently extract a V15 submission over a clean course tree."""
import argparse
import hashlib
from pathlib import Path
import shutil
import tempfile
from zipfile import ZipFile, ZIP_DEFLATED

from integrate import ROOT, V, TA, RESULT, OLD, BASE, verify, validate, read, save, sha

ID = '524030910097'
DEPLOY = '''bc/dagger14/bc.pt bc/phase3_2/bc.pt bc/phase2_dagger_1_2/bc.pt
bc/phase2_dagger_1_2/selection.json bc/phase1_1_bc/conditional/bc.pt
bc/phase1_1_bc/dispatch.json bc/phase1_1_bc/condition_map.json
bc/phase1_2_manager/routes.json bc/phase0_manager_v2/config.json demo/phase0_v2/package_manifest.json'''.split()
MODULES = '''agents ppo agent3_actions agent3_final dagger14_memory dagger14 phase0_v2_data
phase3 phase3_bc phase31 phase31_bc phase32 phase32_bc phase32_final skill_agent skill_bc
survival_manager phase2_dagger/__init__ phase2_dagger/constants phase2_dagger/evaluate
phase2_dagger/aggregate phase2_dagger/conditions'''.split()
SCRIPTS = 'dagger12_eval phase1_1_bc phase1_1_manager phase1_2_manager phase1_skill_bc v15_control v15_replay'.split()

def sources():
    files = {'submission.py':V/'submission.py', 'weights/best.pt':V/'weights/best.pt'}
    files.update({'weights/'+x:V/'runs'/x for x in DEPLOY})
    for mod in MODULES + [p.stem for p in (V/'mc_rl').glob('agent4_*.py')]:
        files['code/mc_rl/'+mod+'.py']=V/'mc_rl'/(mod+'.py')
    for mod in SCRIPTS:
        files['code/scripts/'+mod+'.py']=V/'scripts'/(mod+'.py')
    files['code/mc_rl/expert.py']=OLD/'frozen/final3/mc_rl/expert.py'
    files['code/mc_rl/imitation.py']=ROOT/'agent3-src/mc_rl/imitation.py'
    return files

def deploy(files):
    payload = {k:p.read_bytes() for k,p in files.items()}
    # Retain the course's assignment markers in the exported source only.
    for module,func,label in [('ppo','compute_gae','GAE'),('ppo','ppo_loss','PPO'),
                              ('imitation','bc_step','BC')]:
        key='code/mc_rl/'+module+'.py'
        header=('def '+func+'(').encode()
        assert payload[key].count(header)==1
        payload[key]=payload[key].replace(header,('# TODO(学生) 已实现 '+label+'\n').encode()+header)
    # No training cache in the package. Maintain the pinned manager checksum
    # after relocating only the configuration reference.
    manager='code/mc_rl/survival_manager.py'
    def digest():return hashlib.sha256(payload[manager]).hexdigest().encode()
    old=digest()
    for name in (manager,'code/mc_rl/phase2_dagger/constants.py','code/scripts/phase1_2_manager.py'):
        payload[name]=payload[name].replace(b' / "runs/',b' / "weights/')
    constants='code/mc_rl/phase2_dagger/constants.py'
    assert old in payload[constants] and digest()!=old
    payload[constants]=payload[constants].replace(old,digest())
    # The original specialist loader imports a Windows training preparation script
    # which creates runs/. Load the same frozen actor without this side effect.
    v8='code/mc_rl/agent4_v8.py'
    payload[v8]=payload[v8].replace(b'runs/dapg/d14_fixed87/main/final_candidate.pt',b'weights/best.pt').replace(
        b'from presentation.d14_policy import load_candidate, file_sha',
        b'from mc_rl.phase0_v2_data import file_sha\n    from mc_rl.agent3_final import load_agent as base_agent, SHA\n    import torch').replace(
        b'base = load_candidate(WEIGHT,task)',
        b'base = base_agent(task,sample_moves=True)\n    cp = torch.load(WEIGHT,map_location="cpu",weights_only=True)\n    if cp["init_sha256"] != SHA or cp["updates"] != 297:\n        raise ValueError("Invalid initialization")\n    base.actor.load_state_dict(cp["model"])')
    return payload

def assemble(mode):
    assert __debug__
    locked=verify()
    files=sources()
    for arm in BASE+['policy','no_dapg_actor']:
        path=RESULT/(arm+'.json')
        if mode=='test' and not path.exists():continue
        validate(read(path))
        files['results/'+path.name]=path
    replays=list((RESULT/'replay').glob('*.html'))
    if mode!='test':
        assert any(p.name.startswith('craft_') for p in replays)
    files.update({'results/replay/'+p.name:p for p in replays})
    if mode=='final':
        for key in ['report.pdf','results/dashboard.html','pre.pptx']:
            files[key]=V/'deliverables'/Path(key).name
        assert files['report.pdf'].read_bytes().startswith(b'%PDF-')
        with ZipFile(files['pre.pptx']) as z:
            assert 'ppt/presentation.xml' in z.namelist() and z.testzip() is None
        assert b'<html' in files['results/dashboard.html'].read_bytes().lower()
    payload=deploy(files)
    assert all(p.isascii() and 'runs/' not in p and 'survive_day/' not in p
               and not p.endswith('/tasks.py') for p in payload)
    dest=ROOT/({'test':'acceptance','pending':'pending','final':'submission'}[mode])
    dest.mkdir(exist_ok=True)
    path=dest/(ID+'.zip')
    with ZipFile(path,'w',ZIP_DEFLATED) as z:
        for key,blob in sorted(payload.items()):
            z.writestr(ID+'/'+key,blob)
    tmp=Path(tempfile.mkdtemp(dir=dest))
    with ZipFile(path) as z:
        assert z.testzip() is None
        z.extractall(tmp)
    student=tmp/ID
    clean=tmp/'evaluation'
    shutil.copytree(TA,clean,ignore=shutil.ignore_patterns('.git','__pycache__'))
    shutil.copytree(student/'code',clean,dirs_exist_ok=True)
    shutil.copytree(student/'weights',clean/'weights')
    shutil.copyfile(student/'submission.py',clean/'submission.py')
    assert all(sha(clean/p)==v for p,v in locked.items())
    save(dest/'manifest.json',dict(sha256=sha(path),mode=mode,clean=clean.relative_to(ROOT).as_posix(),
        entries={p:sha(student/p) for p in payload}))
    print(path,len(payload),path.stat().st_size,clean)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('mode',choices=['test','pending','final'])
    assemble(parser.parse_args().mode)
