"""Separate in-sample experiment. Never use this run as a held-out evaluation."""
import random
import sys
from collections import Counter

import torch

from presentation.d14_run import (CFG, LIMITS, OUT, PRIOR, ROOT, SHA, Run, announce,
                                  file_sha, read_json, write)

SEEDS = (11, 23, 47, 83, 149, 211, 307, 401, 503, 607)
DEST = ROOT / 'runs/dapg/d14_fixed87'
BC = ROOT / 'runs/bc/agent3_final/bc.pt'
DEMO_SHA = 'f2875d316eecff36e608c35821090bdc06461e1a95cd5417c2540bb7d99e2d7b'


def build_plan():
    rng = random.Random(44014)
    plan = []

    def add(phase, task, seeds):
        batch = list(seeds)
        rng.shuffle(batch)
        if plan and len(batch)>1 and batch[0]==plan[-1]['seed']:
            batch[0], batch[1] = batch[1], batch[0]
        for seed in batch:
            plan.append(dict(world=len(plan)+1, phase=phase, task=task, seed=seed))

    for task in ('wood','craft','tools'):
        add('foundation',task,SEEDS)
    add('day1','survive_day',SEEDS)
    # Rotate the three advanced tasks so every block of 10 covers all worlds.
    order = list(SEEDS)
    rng.shuffle(order)
    for offset in range(3):
        batch = list(enumerate(order))
        rng.shuffle(batch)
        if batch[0][1]==plan[-1]['seed']:
            batch[0],batch[1]=batch[1],batch[0]
        for j,seed in batch:
            add('advanced',('hunt','eat','torch')[(j+offset)%3],[seed])
    extra = rng.sample(SEEDS,7)
    add('dusk','nightfall',extra[:4])
    add('day2','survive_day',SEEDS)
    add('wood_review','wood',extra[4:])
    assert len(plan)==87 and {p['seed'] for p in plan}==set(SEEDS)
    assert all(p['seed']!=q['seed'] for p,q in zip(plan,plan[1:]))
    for seed in SEEDS:
        tasks=Counter(p['task'] for p in plan if p['seed']==seed)
        assert tasks['survive_day']==2 and sum(tasks.values()) in (8,9)
        assert tasks['wood']>=1 and all(tasks[t]==1 for t in ('craft','tools','hunt','eat','torch'))
    return plan


def main(mode):
    import msvcrt
    if mode not in ('start','resume') or not __debug__:
        raise ValueError('Use start or resume with assertions enabled')
    plan=build_plan()
    assert PRIOR==[13531,13] and LIMITS['main']==(86469,87)
    assert file_sha(BC)==SHA==read_json(BC.parent/'manifest.json')['raw_weights_sha256']
    assert file_sha(OUT/'examples.pt')==DEMO_SHA
    assert torch.cuda.is_available()
    CFG.update(lr=1e-5,lr_end=3e-6,bc=.60,bc_floor=.30,decay=.998,save_every=5)
    DEST.mkdir(exist_ok=True)
    with (DEST/'train.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        if mode=='start':
            if (DEST/'main').exists():
                raise FileExistsError('Existing run, refusing to overwrite')
            write(DEST/'schedule.json',plan)
        else:
            assert read_json(DEST/'schedule.json')==plan
            assert (DEST/'main/last.pt').is_file()
            if (DEST/'main/STOP').exists():
                raise RuntimeError('Stop marker present')
        announce('FIXED87 in_sample=True GPU='+torch.cuda.get_device_name()+' init='+SHA)
        runner=Run('main',resume=mode=='resume',out=DEST,schedule=plan)
        if mode=='start':
            assert runner.budget.d==runner.budget.e==runner.model.updates==0
            assert not runner.model.opt.state
            base=torch.load(BC,map_location='cpu',weights_only=True)['model']
            for model in (runner.model.net, runner.model.sampler):
                assert all(torch.equal(v.cpu(),base[k]) for k,v in model.state_dict().items())
            announce('FRESH_INIT_OK DAgger1.4 + M1.3, frozen Controller, new optimizer, 0 steps, 0 worlds')
        runner.run()


if __name__=='__main__':
    main(sys.argv[1])
