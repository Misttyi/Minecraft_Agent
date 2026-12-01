"""4号上游交付审计；不启动游戏、不更新权重。"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np
import torch
from mc_rl.imitation import load_demos, evaluate_bc
from mc_rl.macros import MACROS, NUM_MACROS
from mc_rl.features import vector_size
from mc_rl.models import load_checkpoint, to_tensors


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--device', default='cpu')
    args = p.parse_args()
    torch.set_num_threads(2)
    report = {'device': args.device, 'torch': torch.__version__, 'checks': {}, 'warnings': []}
    def check(name, condition):
        report['checks'][name] = bool(condition)
    path = ROOT / 'runs/demo/demo_0.npz'
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    check('demo_sha256_matches_agent2', digest == 'fc3194e4cbbc38e44545b33bea986351258fa761d3040149e2c4780dcd0911ea')
    data = load_demos([str(path)])
    n = len(data['labels'])
    report['data_shapes'] = {k: list(v.shape) for k, v in data.items()}
    check('expected_shapes', data['vec'].shape == (8520, vector_size()) and
          data['pov'].shape == (8520, 64, 64, 3) and data['mask'].shape == (8520, NUM_MACROS))
    check('finite_vectors', np.isfinite(data['vec']).all())
    check('rgb_uint8', data['pov'].dtype == np.uint8)
    legal = (data['labels'] >= 0) & (data['labels'] < NUM_MACROS)
    check('labels_in_range', legal.all())
    check('labels_match_mask', legal.all() and data['mask'][np.arange(n), data['labels']].all())
    counts = np.bincount(data['labels'], minlength=NUM_MACROS)
    report['action_counts'] = dict(zip(MACROS, map(int, counts)))
    for name in ('eat', 'craft_torch', 'place_torch'):
        report['warnings'].append(f'{name}: {counts[MACROS.index(name)]} demonstration labels; cannot claim learned skill')
    expected = json.loads((ROOT / 'runs/dagger/shared_validation.json').read_text(encoding='utf-8'))
    idx = np.concatenate([np.arange(b * 256, (b + 1) * 256) for b in expected['validation_blocks_zero_based']])
    report['checkpoints'] = {}
    for name, cp in [('bc', 'runs/bc/bc.pt'), ('dagger', 'runs/dagger/bc.pt')]:
        raw = torch.load(ROOT / cp, map_location='cpu', weights_only=True)
        check(name + '_parameters_finite', all(torch.isfinite(t).all() for t in raw['state_dict'].values()))
        model, extra = load_checkpoint(str(ROOT / cp), device=args.device, upgrade=True)
        check(name + '_architecture', model.config() == {'vec_dim': 61, 'num_actions': 33, 'arch': 'cnn'})
        metrics = evaluate_bc(model, data, idx, args.device, batch_size=128)
        ref = expected['checkpoints'][name]['metrics']
        check(name + '_shared_validation_matches', abs(metrics['val_acc'] - ref['val_acc']) < 1e-6 and
              abs(metrics['val_rare_acc'] - ref['val_rare_acc']) < 1e-6)
        report['checkpoints'][name] = dict(config=model.config(), extra=extra, validation=metrics,
                        sha256=hashlib.sha256((ROOT / cp).read_bytes()).hexdigest())
        if name == 'dagger':
            with torch.no_grad():
                obs = to_tensors({k: data[k][:32] for k in ('vec', 'pov', 'mask')}, args.device)
                action, logp, value = model.act(obs)
            check('dagger_actions_legal', obs['mask'].gather(1, action[:, None]).all())
            check('dagger_outputs_finite', torch.isfinite(logp).all() and torch.isfinite(value).all())
    hist = json.loads((ROOT / 'runs/dagger/dagger_history.json').read_text(encoding='utf-8'))
    steps = sum(h['decision_steps'] for h in hist)
    episodes = sum(h['completed_episodes'] for h in hist)
    ledger_rows = [json.loads(line) for f in sorted((ROOT/'runs/dagger').glob('dagger_*_episodes.jsonl'))
                   for line in f.read_text(encoding='utf-8').splitlines() if line.strip()]
    extra = report['checkpoints']['dagger']['extra']
    check('dagger_budget_consistent', steps == 2400 == extra['decision_steps'] and episodes == 5 == extra['episodes'] == len(ledger_rows))
    check('three_round_beta_schedule', [h['beta'] for h in hist] == [.5, .25, .125])
    report['budget'] = dict(upstream_decisions=steps, upstream_episodes=episodes,
                           remaining_decisions=100000-steps, remaining_episodes=100-episodes)
    report['warnings'].append('512 shared validation labels contain no eat/pickaxe/sealing/torch examples; rare accuracy is not full skill coverage.')
    report['warnings'].append('Original DAgger collection NPZ files are not delivered; per-round logs/budget can be cross-checked, every new label cannot be independently re-audited.')
    report['warnings'].append('Reported DAgger success trajectories use teacher mixing; do not claim pure-student real survival success.')
    report['gpu_available'] = torch.cuda.is_available()
    if report['gpu_available']:
        report['gpu'] = torch.cuda.get_device_name()
        report['gpu_capability'] = list(torch.cuda.get_device_capability())
    report['passed'] = all(report['checks'].values())
    dest = ROOT / 'evidence/agent4' / ('upstream_audit_' + args.device + '.json')
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
