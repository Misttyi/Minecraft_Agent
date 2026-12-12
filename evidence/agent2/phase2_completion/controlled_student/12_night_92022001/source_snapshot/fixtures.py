"""Controlled real-world capability tests. Never natural-rollin training data."""
def make_fixture(case,validate_only=False):
    from survive_day.survive_specs import SurviveDayEnvSpec,handlers,require_java8
    from survive_day.wrappers import SurviveDayWrapper
    from mc_rl.privileged import _build_handlers
    require_java8();classes=_build_handlers()
    archived=None
    if case=='pickup_archived':
        import gzip,json
        from pathlib import Path
        source=Path(__file__).resolve().parent.with_name('phase2_pickup_retreat')/'real/02_pickup_91032003/queries.jsonl.gz'
        with gzip.open(source,'rt') as f:archived=next(json.loads(l) for l in f if json.loads(l)['index']==19)
    class Fixture(SurviveDayEnvSpec):
        def create_observables(self):return super().create_observables()+[c() for c in classes]
        def create_server_world_generators(self):
            return [handlers.FlatWorldGenerator(generatorString='3;7,2*3,2;1;')]
        def create_agent_start(self):
            if archived:
                s=archived['state_before']
                return [handlers.AgentStartPlacement(**{k:s[k] for k in ('x','y','z','yaw','pitch')})]
            return [handlers.AgentStartPlacement(x=.5,y=4,z=.5,yaw=0,pitch=0)]
        def create_server_initial_conditions(self):
            return [handlers.TimeInitialCondition(allow_passage_of_time=False,start_time=18000 if case.startswith('night') else 1000),
                handlers.WeatherInitialCondition('clear'),handlers.SpawningInitialCondition(allow_spawning=False)]
        def create_server_decorators(self):
            if archived:
                # Recreate recorded collision categories. Species, plants,
                # item sub-block position and full world history are NOT
                # recoverable, so this is explicitly an approximate fixture.
                import math,numpy as np
                s=archived['state_before'];grid=np.asarray(archived['priv']['grid']).reshape(9,21,21)
                names={0:'stone',1:'air',2:'log',3:'leaves',4:'dirt',5:'stone',6:'coal_ore',7:'water',8:'lava',9:'sand'}
                scene=[]
                for y in range(9):
                    for z in range(21):
                        for x in range(21):
                            code=int(grid[y,z,x])
                            if code==1:continue
                            xx=math.floor(s['x'])+x-10;yy=math.floor(s['y'])+y-3;zz=math.floor(s['z'])+z-10
                            scene.append('<DrawBlock x="%s" y="%s" z="%s" type="%s"/>'%(xx,yy,zz,names[code]))
                e=archived['query']['entity']
                scene.append('<DrawItem x="%s" y="%s" z="%s" type="log"/>'%tuple(math.floor(s[k]+e['d'+k]) for k in ('x','y','z')))
                return [handlers.DrawingDecorator(''.join(scene))]
            ground='<DrawCuboid x1="-24" y1="3" z1="-24" x2="24" y2="3" z2="24" type="grass"/>'
            if case=='pickup':
                # Item on a one-block step, with a head-height log blocking
                # direct approach. Left/right corridors remain open.
                scene='<DrawBlock x="0" y="4" z="2" type="dirt"/><DrawBlock x="0" y="6" z="2" type="log"/><DrawItem x="0" y="5" z="2" type="log"/>'
            else:
                # A normal moving Zombie, visible at night. Lighting makes
                # the current image interpretable without brightening pixels.
                scene='<DrawEntity x="2" y="4" z="4" type="Zombie"/><DrawBlock x="-3" y="3" z="0" type="glowstone"/><DrawBlock x="3" y="3" z="0" type="glowstone"/>'
            if case=='night_obstacle':
                scene+='<DrawCuboid x1="-1" y1="4" z1="-4" x2="1" y2="6" z2="-4" type="dirt"/>'
            return [handlers.DrawingDecorator(ground+scene)]
    spec=Fixture(world_seed=92022001,resolution=(64,64))
    import minerl
    from pathlib import Path
    from lxml import etree
    schema=etree.XMLSchema(etree.parse(str(Path(minerl.__file__).parent/'Malmo/Schemas/Mission.xsd')))
    schema.assertValid(etree.fromstring(spec.to_xml().encode()))
    if validate_only:return spec
    return SurviveDayWrapper(spec.make(),action_repeat=1,strip_reward=True,max_episode_steps=4000)
