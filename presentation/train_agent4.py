"""从项目根目录运行。输入其他成员已使用预算，禁止自动把每次运行当成新预算。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--init', default='runs/dagger/bc.pt')
    p.add_argument('--mode', choices=['dapg', 'ablation'], default='dapg')
    p.add_argument('--run', required=True)
    p.add_argument('--used-decisions', type=int, required=True)
    p.add_argument('--used-episodes', type=int, required=True)
    p.add_argument('--decision-budget', type=int, required=True)
    p.add_argument('--episode-budget', type=int, required=True)
    p.add_argument('--env', choices=['minerl', 'mock'], default='minerl')
    p.add_argument('--num-envs', type=int, default=2)
    p.add_argument('--device', default='cpu')
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--backend', choices=['native', 'wsl'], default='native')
    p.add_argument('--start-stage', type=int, default=0)
    p.add_argument('--check-only', action='store_true')
    p.add_argument('--export', action='store_true', help='训练有合格best.pt后导出weights/best.pt，仅DAPG允许')
    args = p.parse_args()
    if args.export and args.env != 'minerl':
        p.error('mock诊断权重禁止导出为正式weights/best.pt')
    if min(args.used_decisions, args.used_episodes) < 0 or min(args.decision_budget, args.episode_budget) < 1:
        p.error('预算参数必须合法；used参数不得为负')
    if args.used_decisions + args.decision_budget > 100000 or args.used_episodes + args.episode_budget > 100:
        p.error('本次申请加上既有消耗超出10万决策步/100局；先核对小组预算台账')
    checkpoint = ROOT / args.init
    if not checkpoint.is_file():
        p.error('缺少3号DAgger检查点：' + str(checkpoint))
    from mc_rl.models import load_checkpoint
    model, extra = load_checkpoint(str(checkpoint), args.device, upgrade=True)
    if model.arch != 'cnn':
        p.error('主方案约定CNN，请3号提供CNN检查点，不要随机替换网络')
    from mc_rl.ppo import DEFAULTS, train_ppo
    from mc_rl.vec_env import SubprocVecEnv
    cfg = dict(DEFAULTS, total_ticks=args.decision_budget, max_episodes=args.episode_budget,
               num_envs=args.num_envs, seed=args.seed, lr=1e-4, bc_decay=.98,
               start_stage=args.start_stage, save_every=1,
               bc_coef=.5 if args.mode == 'dapg' else 0.)
    manifest = dict(mode=args.mode, env=args.env, backend=args.backend, init=str(checkpoint),
                    init_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                    prior_decisions=args.used_decisions, prior_episodes=args.used_episodes,
                    config=cfg, upstream_extra=extra)
    print(json.dumps(manifest, ensure_ascii=False, indent=2, default=str))
    if args.check_only:
        return
    run = ROOT / args.run
    if run.exists() and any(run.iterdir()):
        p.error('run目录已有内容，请使用新目录，避免混合日志或复用旧best.pt')
    run.mkdir(parents=True, exist_ok=True)
    (run / 'input_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
    if args.env == 'minerl' and args.backend == 'native':
        from mc_rl.display import ensure_display
        ensure_display()
    spec = dict(kind=args.env, privileged=True, expert=True,
                         action_repeat=8, display=os.environ.get('DISPLAY'),
                         launch_stagger=3. if args.env == 'minerl' else 0.)
    if args.backend == 'wsl':
        from wsl_vec_env import WSLVecEnv
        vec = WSLVecEnv(args.num_envs, spec, run)
    else:
        vec = SubprocVecEnv(args.num_envs, spec)
    try:
        with (run / 'log.txt').open('a', encoding='utf-8') as log_file:
            def log(message):
                print(message, flush=True)
                log_file.write(message + '\n')
                log_file.flush()
            train_ppo(vec, cfg, str(run), init=model, device=args.device, log_fn=log)
    finally:
        vec.close()
    if args.mode == 'ablation' and args.env == 'minerl':
        import subprocess
        post = subprocess.run([sys.executable, str(ROOT / 'presentation/finalize_agent4.py')], cwd=ROOT)
        if post.returncode:
            print('训练已结束，但交接包生成失败；保留全部训练产物，需单独复跑finalize_agent4.py', flush=True)
    if args.export:
        if args.mode != 'dapg' or not (run / 'best.pt').is_file():
            raise RuntimeError('没有可导出的DAPG最佳权重；保留last.pt诊断，不冒充最终best.pt')
        load_checkpoint(str(run / 'best.pt'), 'cpu')
        dest = ROOT / 'weights/best.pt'
        if dest.exists():
            raise FileExistsError('已有weights/best.pt，请先人工核对版本：' + str(dest))
        dest.parent.mkdir(exist_ok=True)
        shutil.copy2(run / 'best.pt', dest)


if __name__ == '__main__':
    main()
