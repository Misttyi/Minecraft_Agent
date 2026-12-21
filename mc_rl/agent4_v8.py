"""V8 uses exactly one existing controller per task, selected before reset."""
from pathlib import Path
from types import MappingProxyType

ROOT = Path(__file__).resolve().parents[1]
WEIGHT = ROOT/'runs/dapg/d14_fixed87/main/final_candidate.pt'
SHA256 = '25aa0165999ecf6ff3d9a54672ccfa5241ae31c0addafe9879ab95828d47e2c9'
ROUTES = MappingProxyType({
    'explore': 'original', 'wood': 'original', 'craft': 'original', 'tools': 'original',
    'hunt': 'v5', 'eat': 'v5', 'shelter': 'v1', 'nightfall': 'v2',
    'survive_day': 'v1', 'torch': 'v6',
})


def resolution(task):
    return 192 if ROUTES[task] in ('v5','v6') else 64


def load_agent(task='survive_day'):
    """Same sampled DAPG movement policy as the frozen controller evaluations."""
    if task not in ROUTES:
        raise ValueError(f'Unsupported V8 task {task!r}')
    from presentation.d14_policy import load_candidate, file_sha
    from mc_rl.agent3_final import Final
    from mc_rl.agent4_shelter import revised, RevisedFinal
    from mc_rl.agent4_shelter_v2 import optimized, SiteAwareFinal
    from mc_rl.agent4_v5 import select as v5, Specialist
    from mc_rl.agent4_v6 import select as v6, P0
    if file_sha(WEIGHT) != SHA256:
        raise ValueError('V8 requires the frozen update 297 checkpoint')
    base = load_candidate(WEIGHT,task)
    if type(base) is not Final:
        raise TypeError('Expected an unmodified Agent 3 Final instance')
    version = ROUTES[task]
    apply, expected = {'original': (None, Final), 'v1': (revised, RevisedFinal),
                       'v2': (optimized, SiteAwareFinal), 'v5': (v5, Specialist),
                       'v6': (v6, P0)}[version]
    agent = base if apply is None else apply(base)
    if type(agent) is not expected or agent.pov_size != resolution(task) or agent.task != task:
        raise ValueError(f'Controller mismatch for {task}')
    agent.actor.eval().requires_grad_(False)
    return agent
