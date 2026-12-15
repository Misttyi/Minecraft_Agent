from plan import *
import threading,traceback
def checkpoint(p,sha):
    from mc_rl.models import load_checkpoint
    assert digest(p)==sha
    return load_checkpoint(p,"cpu")[0]
def entries():
    with sqlite3.connect(LEDGER) as db:
        rows=db.execute('select metadata, decisions,episodes,pending,crashes,stop_reason from training_runs').fetchall()
    return [(json.loads(r[0]),*r[1:]) for r in rows]
def check():
    rows=entries()
    assert sum(r[1] for r in rows)<=100000 and sum(r[2]+r[3] for r in rows)<=100
    assert not any(r[3] or not r[5] for r in rows)
    return [r[0]["phase"] for r in rows]
def train():
    import torch
    from mc_rl.vec_env import SubprocVecEnv
    from mc_rl.imitation import run_dagger
    from mc_rl.ppo import train_ppo
    torch.set_num_threads(4)
    assert LEDGER.exists() and not (D/"freeze.json").exists()
    assert check()==["bc_offline"]
    model=checkpoint(D/"bc.pt",read("bc.json")["sha256"])
    with sqlite3.connect(LEDGER) as db:
        print(db.execute("pragma journal_mode=wal").fetchone())
    weights=dict(zip(TASKS,[9,2,2,1,1,1,2,2,2,2]))
    cfg=dict(rounds=3,steps=3100,beta0=0.50,beta_decay=0.50,
             max_decisions=25000,max_episodes=25,epochs=5,balance=0.55,
             lr=0.00018,deterministic=True)
    info=dict(environment="mock",seeds=seeds("dagger"),init_sha256=digest(D/"bc.pt"),config=cfg)
    write("dagger_config.json",info)
    event("dagger",message="独立训练种子，开始在线聚合")
    torch.manual_seed(34190)
    vec=SubprocVecEnv(2,{"kind":"mock","expert":True,"action_repeat":8})
    try:
        run_dagger(vec,model,tasks=TASKS,seeds=seeds("dagger"),run_dir=D/"dagger",device="cpu",
                   demo_paths=[D/"demo.npz"],budget_path=LEDGER,budget_metadata=info,
                   task_weights=weights,validation_data=load("valid"),log_fn=lambda line:event("dagger",message=line),**cfg)
    finally:
        vec.close()
    assert check()==["bc_offline","dagger"]
    path=D/"dagger/bc.pt"
    init=digest(path)
    write("dagger_done.json",dict(sha256=init,init_sha256=info["init_sha256"]))
    event("dagger_complete",sha256=init)
    dapg()
def dapg():
    import torch
    from mc_rl.vec_env import SubprocVecEnv
    from mc_rl.ppo import train_ppo
    torch.set_num_threads(4)
    assert not (D/"freeze.json").exists() and check()==["bc_offline","dagger"]
    init=read("dagger_done.json")["sha256"]
    model=checkpoint(D/"dagger/bc.pt",init)
    config=dict(phase="dapg",environment="mock",init_sha256=init,budget_path=str(LEDGER),
                total_steps=75000,max_episodes=75,num_envs=3,staged=False,
                tasks=",".join(TASKS),initial_tasks=["survive_day","nightfall","shelter"],
                task_weights=dict(zip(TASKS,[10,2,2,0.7,1,1,2,2,2,2])),seed=34201,
                train_seeds="24000-24199",rollout_steps=192,epochs=2,minibatch=144,
                lr=0.000065,replay_every=0,save_every=4,ent_coef=0.002,critic_warmup=1,
                bc_coef=1.8,bc_decay=0.99,bc_min=0.9,target_kl=0.015)
    from mc_rl.ppo import parse_seeds
    assert list(parse_seeds(config["train_seeds"]))==seeds("dapg")
    event("dapg",message="加载 DAgger 权重，开始 PPO 和持续模仿更新")
    vec=SubprocVecEnv(3,{"kind":"mock","expert":True,"action_repeat":8})
    try:
        train_ppo(vec,config,D/"dapg",init=model,device="cpu",log_fn=lambda line:event("dapg",message=line))
    finally:
        vec.close()
    assert check()==["bc_offline","dagger","dapg"]
    event("dapg_complete",sha256=digest(D/"dapg/last.pt"))
def monitor(stop):
    while not stop.wait(15):
        try: print("Training metrics saved",flush=True)
        except Exception: traceback.print_exc()
if __name__=="__main__":
    stop=threading.Event()
    t=threading.Thread(target=monitor,args=(stop,),daemon=True)
    t.start()
    try:
        if sys.argv[1]=="train": train()
        elif sys.argv[1]=="dapg": dapg()
    except Exception as e:
        event("error",message=str(e)[:300])
        raise
    finally:
        stop.set()
        t.join()
        print("Training metrics saved",flush=True)

