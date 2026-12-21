"""V15 Final. Pick one complete controller per episode, using frozen update 297."""
from types import MappingProxyType
from mc_rl import agent4_v8 as v8

WEIGHT, SHA256 = v8.WEIGHT, v8.SHA256
ROUTES = MappingProxyType({
    'explore': 'original', 'wood': 'original', 'craft': 'original', 'tools': 'original',
    'hunt': 'v14', 'eat': 'v12', 'shelter': 'v1', 'nightfall': 'v11',
    'survive_day': 'v1', 'torch': 'v6',
})


def resolution(task):
    if task not in ROUTES:
        raise ValueError(f'Unknown V15 task {task!r}')
    return 192 if task in ('hunt', 'eat', 'torch') else 64


def load_agent(task='survive_day'):
    """Fresh instance for every world. Never patch a shared class or change tasks mid-game."""
    size = resolution(task)
    if task == 'hunt':
        from mc_rl import agent4_v14 as source
    elif task == 'eat':
        from mc_rl import agent4_v12 as source
    elif task == 'nightfall':
        from mc_rl import agent4_v11 as source
    else:
        source = v8
    if (source.ROUTES[task], source.resolution(task), source.SHA256, source.WEIGHT) != (
            ROUTES[task], size, SHA256, WEIGHT):
        raise RuntimeError(f'Unexpected reference controller for {task}')
    agent = source.load_agent(task)
    if (agent.task != task or agent.pov_size != size or not agent.sample_moves
            or agent.actor.training or any(p.requires_grad for p in agent.actor.parameters())):
        raise RuntimeError(f'Incorrect initialization for {task}')
    return agent
