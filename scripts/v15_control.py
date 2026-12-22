"""Course ablation. Keep V1 routing and all frozen perception. Use each proposed
macro directly instead of sampling the trained DAPG movement distribution.
"""
from pathlib import Path
from mc_rl.agent3_final import load_agent
from mc_rl.agent4_shelter import revised
from survive_day.eval import evaluate, write_report


def main():
    out = Path('results/no_dapg_actor.json')
    if out.exists():
        raise FileExistsError(out)
    policy = revised(load_agent('survive_day', sample_moves=False))
    assert policy.actor is None and not policy.sample_moves and policy.pov_size == 64
    result = evaluate(policy)
    out.parent.mkdir(exist_ok=True)
    write_report(result, out)
    print(out, result['median_survival_steps'], result['completed_day_count'])


if __name__ == '__main__':
    main()
