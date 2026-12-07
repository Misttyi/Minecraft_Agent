"""模仿学习：专家示范采集、行为克隆（BC）和 DAgger。

示范只存学生能看到的东西（vec、pov、mask）和专家标签。DAgger 第 k 轮以概率 beta
让专家执行、否则让学生执行，但所有状态都用专家打标签，修正学生自己走偏后的分布。
"""

import hashlib
import json
import os
import sqlite3
import time
from collections import defaultdict
from contextlib import closing
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from mc_rl.macros import MACROS, NUM_MACROS
from mc_rl.models import ActorCritic, load_checkpoint, save_checkpoint, to_tensors
from mc_rl.ppo import Curriculum, parse_seeds
from mc_rl.render import save_replay
from mc_rl.task_env import as_batch
from mc_rl.tasks import TASKS


def collect(vec, policy, steps, tasks, seeds, beta=1.0, device="cpu", seed=0, out_path=None,
            run_dir=None, log_fn=print, record_first=True, task_weights=None, save_every=600):
    """每个环境跑 steps 个决策步（异步：谁先回来先给谁发动作），返回数据字典和逐局汇总。

    以概率 beta 执行专家动作，否则执行学生动作；标签永远是专家动作。每 save_every 步落盘一次。
    """
    rng = np.random.default_rng(seed)
    curriculum = Curriculum(tasks, seed=seed, fixed=task_weights or {t: 1.0 for t in tasks})
    n_env = vec.num_envs
    cur_tasks = [curriculum.sample() for _ in range(n_env)]
    records = [record_first] + [False] * (n_env - 1)
    obs_list, labels = vec.reset(cur_tasks, [int(rng.choice(seeds)) for _ in range(n_env)], records)
    obs_list = list(obs_list)
    labels = list(labels)
    data = defaultdict(list)
    episodes = []
    counts = np.zeros(n_env, dtype=np.int64)
    record_left = 3 if record_first else 0
    start = time.time()
    total = 0

    def act(indices):
        batch = as_batch([obs_list[i] for i in indices])
        lab = np.array([labels[i] for i in indices])
        use_expert = rng.random(len(indices)) < beta
        if policy is not None and not use_expert.all():
            with torch.no_grad():
                student, _, _ = policy.act(to_tensors(batch, device))
            student = student.cpu().numpy()
        else:
            student = lab
        actions = np.where(use_expert & (lab >= 0), lab, student)
        for j, i in enumerate(indices):
            data["vec"].append(batch["vec"][j])
            data["pov"].append(batch["pov"][j])
            data["mask"].append(batch["mask"][j])
            data["labels"].append(lab[j])
            vec.step_one(i, actions[j], curriculum.sample(), int(rng.choice(seeds)), i < 2 and rng.random() < 0.15)

    def dump():
        if not out_path or not data["labels"]:
            return
        os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
        np.savez_compressed(out_path, **{key: np.stack(value) for key, value in data.items()})
        with open(os.path.splitext(out_path)[0] + "_episodes.jsonl", "w") as handle:
            for ep in episodes:
                handle.write(json.dumps(ep, ensure_ascii=False) + "\n")

    waiting = set(range(n_env))
    act(list(range(n_env)))
    while waiting:
        ready = vec.poll(waiting)
        again = []
        for i, (obs, _reward, done, info, label) in ready:
            waiting.discard(i)
            counts[i] += 1
            total += 1
            obs_list[i], labels[i] = obs, label
            if done and info.get("episode"):
                ep = info["episode"]
                episodes.append(ep)
                if run_dir and "replay" in info:
                    save_replay(run_dir, f"demo_{len(episodes):04d}_{ep['task']}_{int(ep['score'])}", info["replay"])
                log_fn(f"  局 {len(episodes):4d} {ep['task']:12s} 分 {ep['score']:5.1f} 成功 {ep['success']} "
                       f"存活 {ep['survival_steps']} 死因 {ep['death_cause']}")
            if counts[i] < steps:
                again.append(i)
            if total % 1000 == 0:
                log_fn(f"  采样 {total}/{steps * n_env} 步，{time.time() - start:.0f}s，"
                       f"{total / max(time.time() - start, 1e-6):.1f} 步/s")
            if save_every and total % (save_every * n_env) == 0:
                dump()
        if again:
            act(again)
            waiting.update(again)
    out = {key: np.stack(value) for key, value in data.items()}
    dump()
    return out, episodes


def load_demos(paths, drop_tasks=(), drop_from=()):
    """合并示范。drop_from 里的文件去掉 drop_tasks 这些任务的样本（例如旧专家在生存任务上的冒险策略）。
    任务由向量里的任务 one-hot 识别（features.task_of_vectors，兼容新旧两种向量长度）。"""
    from mc_rl.features import task_of_vectors
    from mc_rl.tasks import TASK_INDEX

    drop_idx = [TASK_INDEX[t] for t in drop_tasks]
    drop_from = {os.path.abspath(p) for p in drop_from}
    parts = defaultdict(list)
    for path in paths:
        with np.load(path) as data:
            keep = np.ones(len(data["labels"]), dtype=bool)
            if drop_idx and os.path.abspath(path) in drop_from:
                keep = ~np.isin(task_of_vectors(data["vec"]), drop_idx)
            for key in ("vec", "pov", "mask", "labels"):
                parts[key].append(data[key][keep])
    # 旧版本的示范向量更短、动作更少：在末尾补 0 / False（新增特征和动作都追加在末尾）
    from mc_rl.features import vector_size
    from mc_rl.macros import NUM_MACROS

    width = {"vec": max([vector_size()] + [a.shape[1] for a in parts["vec"]]),
             "mask": max([NUM_MACROS] + [a.shape[1] for a in parts["mask"]])}
    for key, fill in (("vec", 0.0), ("mask", False)):
        parts[key] = [np.concatenate([a, np.full((a.shape[0], width[key] - a.shape[1]), fill, dtype=a.dtype)], 1)
                      if a.shape[1] < width[key] else a for a in parts[key]]
    return {key: np.concatenate(value) for key, value in parts.items()}


def train_bc(data, model=None, arch="cnn", epochs=20, batch_size=256, lr=3e-4, device="cuda",
             balance=0.5, log_fn=print, val_frac=0.05, seed=0, validation=None, on_epoch=None):
    """带类别重加权的交叉熵。balance=0 不加权，1 完全按类别频率倒数加权。"""
    from mc_rl.features import vector_size

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    keep = data["labels"] >= 0
    data = {key: value[keep] for key, value in data.items()}
    n = len(data["labels"])
    if not n or epochs < 1 or batch_size < 1:
        raise ValueError("BC requires labeled training data and positive epochs/batch_size")
    if model is None:
        model = ActorCritic(vector_size(len(TASKS)), NUM_MACROS, arch=arch)
    model = model.to(device)
    if validation is None:
        # 兼容只有单个示范集合的调用方。按连续块隔离相邻帧。
        validation = data
        block = 256 if n >= 256 * 20 else max(1, n // 20)
        starts = np.arange(0, n, block)
        period = max(2, int(round(1.0 / max(val_frac, 1e-3))))
        is_val = (np.arange(len(starts)) % period) == period // 2
        if not is_val.any():
            is_val[0] = True
        val_idx = np.concatenate([np.arange(s, min(s + block, n)) for s in starts[is_val]])
        train_idx = np.setdiff1d(np.arange(n), val_idx) if (~is_val).any() else val_idx.copy()
    else:
        train_idx = np.arange(n)
        val_idx = np.flatnonzero(validation["labels"] >= 0)
        if not len(val_idx):
            raise ValueError("BC requires labeled validation data")
    counts = np.bincount(data["labels"][train_idx], minlength=NUM_MACROS).astype(np.float64)
    freq = counts / max(counts.sum(), 1)
    weights = np.where(counts > 0, (1.0 / np.maximum(freq, 1e-6)) ** balance, 0.0)
    weights = weights / max((weights * freq).sum(), 1e-8)
    class_w = torch.as_tensor(weights, dtype=torch.float32, device=device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    best_score, best_state = -1.0, None
    for epoch in range(epochs):
        model.train()
        rng.shuffle(train_idx)
        losses = []
        for start in range(0, len(train_idx), batch_size):
            mb = train_idx[start:start + batch_size]
            obs = to_tensors({k: data[k][mb] for k in ("vec", "pov", "mask")}, device)
            labels = torch.as_tensor(data["labels"][mb], device=device)
            losses.append(bc_step(model, optimizer, obs, labels, class_w))
        if not np.isfinite(losses).all():
            raise FloatingPointError(f"Non-finite BC loss at epoch {epoch + 1}")
        acc = evaluate_bc(model, validation, val_idx, device, train_counts=counts)
        history.append({"epoch": epoch + 1, "loss": float(np.mean(losses)),
                        "updates": len(losses), "draws": len(train_idx), **acc})
        log_fn(f"  BC epoch {epoch + 1:3d} loss {np.mean(losses):.3f} val_acc {acc['val_acc']:.3f} "
               f"rare_acc {acc['val_rare_acc']:.3f}")
        # 稀有动作（合成、放置、进食……）才是技能的关键，和总体准确率一起作为选模型的依据
        score = acc["val_acc"] + acc["val_rare_acc"]
        if score > best_score:
            best_score = score
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            history[-1]["best"] = True
        if on_epoch is not None:
            on_epoch(model, history[-1])
    if best_state is not None:
        model.load_state_dict(best_state)
        best = max((h for h in history if h.get("best")), key=lambda h: h["epoch"])
        log_fn(f"  BC 选用第 {best['epoch']} 轮（val_acc {best['val_acc']:.3f} rare_acc {best['val_rare_acc']:.3f}）")
    return model, history


def bc_step(model, optimizer, obs, labels, class_w, max_grad_norm=1.0):
    """行为克隆的一步：带类别权重的交叉熵（logits 已按动作掩码处理），梯度裁剪，返回损失值。"""
    optimizer.zero_grad(set_to_none=True)
    logits = model(obs)[0]
    loss = F.cross_entropy(logits, labels.long(), weight=class_w)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm, error_if_nonfinite=True)
    optimizer.step()
    return float(loss.item())


@torch.no_grad()
def evaluate_bc(model, data, idx, device, batch_size=256, train_counts=None):
    from mc_rl.features import task_of_vectors
    from mc_rl.tasks import ALL_TASK_NAMES

    was_training = model.training
    model.eval()
    preds = []
    for start in range(0, len(idx), batch_size):
        mb = idx[start:start + batch_size]
        logits, _ = model(to_tensors({k: data[k][mb] for k in ("vec", "pov", "mask")}, device))
        preds.append(logits.argmax(-1).cpu().numpy())
    model.train(was_training)
    pred = np.concatenate(preds) if preds else np.zeros(0, dtype=np.int64)
    labels = data["labels"][idx]
    counts = (np.bincount(data["labels"], minlength=NUM_MACROS)
              if train_counts is None else train_counts)
    rare = (counts[labels] > 0) & (counts[labels] < 0.02 * counts.sum())
    correct = pred == labels
    per_class = {}
    for cls in np.unique(labels):
        sel = labels == cls
        per_class[MACROS[cls]] = float(correct[sel].mean())
    tasks = task_of_vectors(data["vec"][idx])
    per_task = {}
    for task in np.unique(tasks):
        sel = tasks == task
        per_task[ALL_TASK_NAMES[task]] = {"samples": int(sel.sum()), "accuracy": float(correct[sel].mean())}
    return {
        "val_acc": float(correct.mean()) if len(labels) else 0.0,
        "val_rare_acc": float(correct[rare].mean()) if rare.any() else 0.0,
        "val_rare_count": int(rare.sum()),
        "val_unseen_count": int((counts[labels] == 0).sum()),
        "per_class": per_class,
        "per_class_count": {MACROS[cls]: int((labels == cls).sum()) for cls in np.unique(labels)},
        "per_task": per_task,
    }


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_fresh_demos(manifest):
    """读取 2 号按世界种子划分的清单，并在进入学生网络前校验每份示范。"""
    from mc_rl.features import task_of_vectors, vector_size
    from mc_rl.tasks import TASK_INDEX
    from survive_day.constants import EVAL_SEEDS

    manifest = Path(manifest)
    root = Path.cwd()
    manifest_root = manifest.resolve()
    index_path = manifest / "samples.jsonl"
    metadata = [json.loads(line) for line in index_path.read_text(encoding="utf-8").splitlines() if line]
    index = {row["path"]: row for row in metadata}
    if len(index) != len(metadata):
        raise ValueError("Duplicate paths in samples.jsonl")
    seen = set()
    splits = {}
    for split in ("train", "validation"):
        seeds = set()
        parts = defaultdict(list)
        entries = []
        list_path = manifest / f"{split}.txt"
        for name in list_path.read_text(encoding="utf-8").splitlines():
            name = name.strip()
            if not name:
                continue
            row = index[name]
            path = (root / name).resolve()
            if (manifest_root not in path.parents or path in seen or
                    row["split"] != split or row["seed"] in EVAL_SEEDS or
                    sha256_file(path) != row["sha256"]):
                raise ValueError(f"Invalid manifest entry: {name}")
            with np.load(path, allow_pickle=False) as demo:
                n = row["decisions"]
                labels = demo["labels"]
                mask, vec, pov = demo["mask"], demo["vec"], demo["pov"]
                if (n <= 0 or set(demo.files) != {"vec", "pov", "mask", "labels"} or
                        vec.shape != (n, vector_size()) or not np.isfinite(vec).all() or
                        pov.shape != (n, 64, 64, 3) or pov.dtype != np.uint8 or
                        mask.shape != (n, NUM_MACROS) or mask.dtype != np.bool_ or
                        labels.shape != (n,) or labels.dtype.kind not in "iu" or
                        np.any(labels < 0) or np.any(labels >= NUM_MACROS) or
                        not mask[np.arange(n), labels].all() or
                        not (task_of_vectors(vec) == TASK_INDEX[row["task"]]).all()):
                    raise ValueError(f"Invalid observations or expert labels: {name}")
                for key in demo.files:
                    parts[key].append(demo[key])
            seen.add(path)
            seeds.add(row["seed"])
            entries.append(row)
        if not entries:
            raise ValueError(f"Empty {split} manifest")
        splits[split] = ({k: np.concatenate(chunks) for k, chunks in parts.items()}, {
            "list": str(list_path), "list_sha256": sha256_file(list_path), "seeds": sorted(seeds),
            "files": len(entries), "decisions": sum(row["decisions"] for row in entries),
            "complete_survive_day": sum(row["task"] == "survive_day" and row["selection"] == "complete"
                                        for row in entries),
        })
    if set(splits["train"][1]["seeds"]) & set(splits["validation"][1]["seeds"]):
        raise ValueError("A world seed occurs in both demonstration splits")
    return splits["train"][0], splits["validation"][0], {
        "index": str(index_path), "index_sha256": sha256_file(index_path),
        **{split: info for split, (_data, info) in splits.items()},
    }


def _write_json(path, data):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def train_fresh_bc(manifest, run_dir, *, device="cpu", epochs=20, batch_size=128, seed=3303,
                   balance=0.5, lr=3e-4, log_fn=print):
    data, validation, source = load_fresh_demos(manifest)
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "config.json").exists():
        raise FileExistsError(f"BC run already exists: {run_dir}")
    config = {"source": source, "arch": "cnn", "epochs": epochs, "batch_size": batch_size,
              "balance": balance, "lr": lr, "seed": seed, "initialization": "random"}
    _write_json(run_dir / "config.json", config)
    log_fn(f"BC: {len(data['labels'])} train, {len(validation['labels'])} validation")

    def save_candidate(model, row):
        if row.get("best"):
            save_checkpoint(run_dir / "heldout_best.pt", model, {"bc": row, "config": config})
        if row["epoch"] == epochs:
            save_checkpoint(run_dir / "last.pt", model, {"bc": row, "config": config})

    model, history = train_bc(data, validation=validation, device=device, epochs=epochs,
                              batch_size=batch_size, seed=seed, balance=balance, lr=lr,
                              log_fn=log_fn, on_epoch=save_candidate)
    _write_json(run_dir / "bc_history.json", history)
    return model, history


@torch.no_grad()
def _frozen_episode(job):
    from mc_rl.render import render_replay
    from mc_rl.task_env import TaskEnv, make_base_factory

    checkpoint, kind, task, seed, out_dir = job
    model, _ = load_checkpoint(checkpoint)
    model.eval()
    env = TaskEnv(make_base_factory(kind, privileged=False, action_repeat=8),
                  action_repeat=8, record=True, record_every=4)
    try:
        obs = env.reset(task, seed)
        done = False
        while not done:
            batch = to_tensors(as_batch([obs]), "cpu")
            action = model(batch)[0].argmax(-1).item()
            obs, _, done, info = env.step(action)
        episode = info["episode"]
        episode["first_events"] = {}
        for frame in env.trace:
            for event in frame["newly"]:
                episode["first_events"].setdefault(event, int(frame["ticks"]))
        if task == "survive_day":
            episode["success"] = episode["survival_steps"] >= 23800
        replay = save_replay(out_dir, f"{task}_{seed}", {
            "frames": np.stack(env.frames), "trace": env.trace, "episode": episode, "seed": seed,
        })
        episode["replay"] = str(render_replay(replay))
        return episode
    finally:
        env.close()


def evaluate_frozen(checkpoint, manifest, run_dir, jobs, *, kind="minerl", workers=1):
    import multiprocessing as mp

    from survive_day.constants import EVAL_SEEDS

    metadata = (Path(manifest) / "samples.jsonl").read_text(encoding="utf-8").splitlines()
    forbidden = set(EVAL_SEEDS) | {json.loads(line)["seed"] for line in metadata if line}
    if not jobs or any(seed in forbidden for _, seed in jobs):
        raise ValueError("Use independent development seeds for frozen evaluation")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    report = {"environment": kind, "action_repeat": 8, "checkpoint": str(checkpoint),
              "checkpoint_sha256": sha256_file(checkpoint), "updates": 0, "episodes": []}
    work = [(str(checkpoint), kind, task, seed, str(run_dir)) for task, seed in jobs]
    with mp.get_context("spawn").Pool(min(workers, len(work))) as pool:
        for ep in pool.imap_unordered(_frozen_episode, work):
            report["episodes"].append(ep)
            report["episodes"].sort(key=lambda row: (row["task"], row["seed"]))
            report["decisions"] = sum(row["decisions"] for row in report["episodes"])
            _write_json(run_dir / "development.json", report)
            print(f"Frozen {Path(checkpoint).stem}: {ep['task']} {ep['seed']} "
                  f"{ep['survival_steps']} ticks, score {ep['score']}, cause {ep['death_cause']}", flush=True)
    return report


def select_frozen_bc(run_dir, kind="minerl"):
    run_dir = Path(run_dir)
    reports = {name: json.loads((run_dir / name / "development.json").read_text(encoding="utf-8"))
               for name in ("heldout_best", "last")}
    protocols = [{(row["task"], row["seed"]) for row in report["episodes"]} for report in reports.values()]
    if not protocols[0] or protocols[0] != protocols[1] or any(
            report["environment"] != kind or report["checkpoint_sha256"] != sha256_file(run_dir / f"{name}.pt")
            for name, report in reports.items()):
        raise ValueError("BC candidate evaluations must have matching protocols and checkpoint hashes")

    def rank(report):
        day = [row for row in report["episodes"] if row["task"] == "survive_day"]
        first_shelter = [row["first_events"].get("shelter", 24000) for row in day]
        return (
            sum(row["success"] for row in day),
            sum(row["score"] for row in report["episodes"] if row["task"] != "survive_day"),
            sum(key in row["first_events"] for row in day for key in ("log1", "table")),
            -sum(tick < 10800 for tick in first_shelter),
            np.median([min(row["survival_steps"], 23800) for row in day]),
        )

    if not any(t == "survive_day" for t, _ in protocols[0]):
        raise ValueError("BC candidate evaluation must cover survive_day")
    chosen = max(reports, key=lambda name: rank(reports[name]))
    model, extra = load_checkpoint(run_dir / f"{chosen}.pt")
    save_checkpoint(run_dir / "bc.pt", model, {**extra, "frozen_selection": chosen})
    _write_json(run_dir / "selection.json", {
        "candidate": chosen, "candidate_sha256": reports[chosen]["checkpoint_sha256"],
        "checkpoint_sha256": sha256_file(run_dir / "bc.pt"),
        "rank_fields": ["successful_survive_day", "skill_task_scores", "daytime_log_and_table",
                        "negative_early_shelters", "median_ticks_capped_at_23800"],
        "rank": {name: [float(value) for value in rank(report)] for name, report in reports.items()},
    })
    print(f"Selected BC candidate: {chosen}", flush=True)


def _budget_counts(db, round_id=None):
    query = "" if round_id is None else " WHERE round = ?"
    args = () if round_id is None else (round_id,)
    return (db.execute("SELECT COUNT(*) FROM actions" + query, args).fetchone()[0],
            db.execute("SELECT COUNT(*) FROM episodes" + query, args).fetchone()[0])


def _collect_bounded(vec, model, db, round_id, tasks, seeds, beta, ceilings, window, device, run_dir):
    """每次发出前持久化决策。每个已开启但未结算的回合预留一局。"""
    decisions, episodes = _budget_counts(db)
    round_decisions, round_episodes = _budget_counts(db, round_id)
    decision_room = min(ceilings[0] - decisions, window[0] - round_decisions)
    episode_room = min(ceilings[1] - episodes, window[1] - round_episodes)
    if min(decision_room, episode_room) <= 0:
        return
    worker_count = min(vec.num_envs, decision_room, episode_room)
    if worker_count != vec.num_envs:
        raise ValueError("Create only as many environments as the remaining budget can reserve")
    rng = np.random.default_rng(5100 + round_id * 10000 + round_decisions)
    torch.manual_seed(5200 + round_id * 10000 + round_decisions)
    jobs = [(task, seed) for seed in seeds for task in tasks]
    next_job = round_episodes
    current = [jobs[(next_job + i) % len(jobs)] for i in range(worker_count)]
    next_job += worker_count
    next_jobs = [None] * worker_count
    active = {}
    pending = {}
    obs, labels = vec.reset([t for t, _ in current], [s for _, s in current], [True] * worker_count)
    obs, labels = list(obs), list(labels)
    skills = {i for i, name in enumerate(MACROS) if name.startswith(
        ("craft_", "equip_", "place_", "dig_", "seal_", "mine_")) or name in ("eat", "chop")}
    model.eval()

    def dispatch(i):
        nonlocal round_decisions, decisions, round_episodes, episodes, next_job
        if decisions >= ceilings[0] or round_decisions >= window[0]:
            return
        if i not in active and (episodes >= ceilings[1] or round_episodes >= window[1]):
            return
        batch = as_batch([obs[i]])
        label = int(labels[i])
        if not 0 <= label < NUM_MACROS or not batch["mask"][0, label]:
            raise ValueError(f"Invalid teacher action {label} for {current[i]}")
        with torch.no_grad():
            student = int(model.act(to_tensors(batch, device))[0].item())
        student_turn = bool(rng.random() >= beta)
        action = student if student_turn else label
        keep = (student_turn and student != label) or label in skills
        sample = [batch[k][0].tobytes() for k in ("vec", "pov", "mask")] if keep else [None] * 3
        with db:
            if i not in active:
                active[i] = db.execute("INSERT INTO episodes(round, task, seed, status) VALUES(?, ?, ?, 'active')",
                                       (round_id, *current[i])).lastrowid
                episodes += 1
                round_episodes += 1
            dispatch_id = db.execute(
                "INSERT INTO actions(round, episode, label, student, chosen, student_turn, status, vec, pov, mask) "
                "VALUES(?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?)",
                (round_id, active[i], label, student, action, student_turn, *sample)).lastrowid
        if next_jobs[i] is None:
            next_jobs[i] = jobs[next_job % len(jobs)]
            next_job += 1
        vec.step_one(i, action, *next_jobs[i], True)
        pending[i] = dispatch_id
        decisions += 1
        round_decisions += 1

    for i in range(worker_count):
        dispatch(i)
    while pending:
        results = vec.poll(set(pending), timeout=240)
        if not results:
            raise TimeoutError("No DAgger worker returned within 240 seconds")
        for i, (next_obs, _, done, info, next_label) in results:
            obs[i], labels[i] = next_obs, next_label
            dispatch_id = pending.pop(i)
            status = "crash" if info.get("crash") else "ok"
            summary = info.get("episode")
            with db:
                db.execute("UPDATE actions SET status = ? WHERE id = ?", (status, dispatch_id))
                if done:
                    episode_id = active.pop(i)
                    db.execute("UPDATE episodes SET status = ?, summary = ? WHERE id = ?",
                               ("completed" if summary else "crash", json.dumps(summary), episode_id))
            if done:
                current[i], next_jobs[i] = next_jobs[i], None
                if "replay" in info:
                    save_replay(run_dir, f"dagger_r{round_id:02d}_ep{episode_id:03d}", info["replay"])
                print(f"DAgger round {round_id + 1}: episode {episode_id} {status}, {summary}", flush=True)
        for i, _ in results:
            dispatch(i)
        if round_decisions % 100 < len(results):
            print(f"DAgger round {round_id + 1}: {round_decisions}/{window[0]} decisions", flush=True)
    with db:
        db.execute("UPDATE episodes SET status = 'cutoff' WHERE status = 'active'")


def _round_data(db, round_id):
    from mc_rl.features import vector_size

    rows = db.execute("SELECT label, vec, pov, mask FROM actions "
                      "WHERE round = ? AND status = 'ok' AND vec IS NOT NULL ORDER BY id", (round_id,)).fetchall()
    if not rows:
        return None
    labels, vec, pov, mask = zip(*rows)
    return {"labels": np.array(labels, dtype=np.int64),
            "vec": np.frombuffer(b"".join(vec), dtype=np.float32).reshape(-1, vector_size()),
            "pov": np.frombuffer(b"".join(pov), dtype=np.uint8).reshape(-1, 64, 64, 3),
            "mask": np.frombuffer(b"".join(mask), dtype=np.bool_).reshape(-1, NUM_MACROS)}


def _budget_report(db, config, stop_reason):
    rounds = []
    for i, window in enumerate(config["windows"]):
        decision_count, episode_count = _budget_counts(db, i)
        completed, sent, missing, students, disagree = db.execute(
            """SELECT COUNT(CASE WHEN status = 'ok' THEN 1 END),
               COUNT(CASE WHEN status IN ('ok', 'crash') THEN 1 END),
               COUNT(CASE WHEN status IN ('pending', 'unknown') THEN 1 END),
               COALESCE(SUM(CASE WHEN status = 'ok' THEN student_turn END), 0),
               COUNT(CASE WHEN status = 'ok' AND label != student THEN 1 END)
               FROM actions WHERE round = ?""", (i,)).fetchone()
        episode_status = dict(db.execute("SELECT status, COUNT(*) FROM episodes WHERE round = ? GROUP BY status", (i,)))
        case = db.execute("""SELECT e.task, e.seed, a.student, a.label, COUNT(*) AS total
                           FROM actions a JOIN episodes e ON a.episode = e.id
                           WHERE a.round = ? AND a.status = 'ok' AND a.student_turn = 1 AND a.student != a.label
                           GROUP BY e.task, e.seed, a.student, a.label ORDER BY total DESC, e.task, e.seed, a.student
                           LIMIT 1""", (i,)).fetchone()
        rounds.append({"round": i + 1, "beta": 0.5 ** (i + 1), "window": window,
                       "decisions": decision_count, "episodes": episode_count, "episode_status": episode_status,
                       "confirmed_sent": sent, "uncertain_charged": missing, "observed": completed,
                       "student_fraction": students / max(1, completed),
                       "disagreement": disagree / max(1, completed),
                       "new_samples": db.execute("SELECT COUNT(*) FROM actions "
                                                 "WHERE round=? AND status='ok' AND vec IS NOT NULL", (i,)).fetchone()[0],
                       "common_correction": dict(task=case[0], seed=case[1], student=MACROS[case[2]],
                                                 teacher=MACROS[case[3]], count=case[4]) if case else None})
    used = _budget_counts(db)
    return {"run": config, "used": dict(zip(("decisions", "episodes"), used)),
            "remaining": dict(zip(("decisions", "episodes"), (lim - n for lim, n in zip(config["ceilings"], used)))),
            "stop_reason": stop_reason, "rounds": rounds}


def run_bounded_dagger(manifest, checkpoint, run_dir, *, tasks, seeds, windows, ceilings,
                       kind="minerl", workers=2, epochs=3, device="cpu"):
    from mc_rl.tasks import TASK_INDEX
    from mc_rl.vec_env import SubprocVecEnv
    from survive_day.constants import EVAL_SEEDS

    data, validation, source = load_fresh_demos(manifest)
    forbidden = set(EVAL_SEEDS) | set(source["train"]["seeds"]) | set(source["validation"]["seeds"])
    if (not seeds or forbidden.intersection(seeds) or not tasks or not windows or
            len(ceilings) != 2 or any(n < 1 for n in ceilings) or
            len(tasks) != len(windows) or any(not row or set(row) - TASK_INDEX.keys() for row in tasks) or
            any(len(window) != 2 or min(window) < 1 for window in windows) or min(workers, epochs) < 1):
        raise ValueError("Invalid DAgger seed, task or budget configuration")
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    config = {"run_id": str(run_dir), "environment": kind, "initial_checkpoint": str(checkpoint),
              "initial_sha256": sha256_file(checkpoint), "teacher_sha256": sha256_file(Path(__file__).with_name("expert.py")),
              "source": source, "seeds": list(seeds), "ceilings": list(ceilings), "epochs": epochs,
              "windows": [list(window) for window in windows], "tasks": [list(row) for row in tasks],
              "workers": workers, "action_repeat": 8, "updates_parameters": True,
              "log": str(run_dir / "train.log")}
    config_path = run_dir / "config.json"
    history_path = run_dir / "dagger_history.json"
    ledger_path = run_dir / "budget.json"
    with closing(sqlite3.connect(str(run_dir / "budget.sqlite"), timeout=1)) as db:
        db.execute("PRAGMA locking_mode=EXCLUSIVE")
        db.execute("BEGIN EXCLUSIVE")
        if config_path.exists() and json.loads(config_path.read_text(encoding="utf-8")) != config:
            raise ValueError("Resume requires the same initialization, environment, datasets and joint ceilings")
        _write_json(config_path, config)
        db.execute("""CREATE TABLE IF NOT EXISTS actions(id INTEGER PRIMARY KEY, round INTEGER, episode INTEGER,
                   label INTEGER, student INTEGER, chosen INTEGER, student_turn INTEGER, status TEXT,
                   vec BLOB, pov BLOB, mask BLOB)""")
        db.execute("""CREATE TABLE IF NOT EXISTS episodes(id INTEGER PRIMARY KEY, round INTEGER, task TEXT, seed INTEGER,
                   status TEXT, summary TEXT)""")
        db.execute("UPDATE actions SET status = 'unknown' WHERE status = 'pending'")
        db.execute("UPDATE episodes SET status = 'interrupted' WHERE status = 'active'")
        db.commit()
        history = json.loads(history_path.read_text(encoding="utf-8")) if history_path.exists() else []
        model, _ = load_checkpoint(run_dir / f"round_{len(history) - 1:02d}.pt" if history else checkpoint, device)
        stop_reason = "interrupted"
        try:
            for i in range(len(history), len(windows)):
                current = _budget_counts(db)
                used_round = _budget_counts(db, i)
                if not used_round[0] and any(used >= limit for used, limit in zip(current, ceilings)):
                    stop_reason = "decision_cap" if current[0] >= ceilings[0] else "episode_cap"
                    break
                available = [min(limit - used, local - spent) for limit, used, local, spent
                             in zip(ceilings, current, windows[i], used_round)]
                count = min(workers, *available)
                if count > 0:
                    vec = SubprocVecEnv(count, {"kind": kind, "action_repeat": 8, "launch_stagger": 1.5,
                                                "privileged": True, "expert": True, "record_every": 4})
                    try:
                        _collect_bounded(vec, model, db, i, tasks[i], seeds, 0.5 ** (i + 1),
                                         ceilings, windows[i], device, run_dir)
                    finally:
                        vec.close()
                current_data = _round_data(db, i)
                if current_data is not None:
                    np.savez_compressed(run_dir / f"dagger_{i:02d}.npz", **current_data)
                    aggregate = [_round_data(db, j) for j in range(i)] + [current_data]
                    merged = {key: np.concatenate([data[key]] + [batch[key] for batch in aggregate if batch is not None])
                              for key in data}
                    model, bc = train_bc(merged, validation=validation, model=model, device=device,
                                         epochs=epochs, lr=1e-4, batch_size=128, seed=5300 + i)
                else:
                    bc = []
                save_checkpoint(run_dir / f"round_{i:02d}.pt", model,
                                {"dagger_round": i, "initial_sha256": config["initial_sha256"], "environment": kind})
                stats = _budget_report(db, config, "running")["rounds"][i]
                history.append({**stats, "bc": bc})
                _write_json(history_path, history)
                _write_json(ledger_path, _budget_report(db, config, "running"))
                used_decisions, used_episodes = _budget_counts(db)
                if used_decisions >= ceilings[0] or used_episodes >= ceilings[1]:
                    stop_reason = "decision_cap" if used_decisions >= ceilings[0] else "episode_cap"
                    break
            else:
                stop_reason = "planned_windows_complete"
        finally:
            with db:
                db.execute("UPDATE actions SET status = 'unknown' WHERE status = 'pending'")
                db.execute("UPDATE episodes SET status = 'interrupted' WHERE status = 'active'")
            _write_json(ledger_path, _budget_report(db, config, stop_reason))
        if history and any(row["bc"] for row in history):
            save_checkpoint(run_dir / "bc.pt", model, {"initial_sha256": config["initial_sha256"],
                                                       "environment": kind, "budget": _budget_counts(db)})
        return model, history


def run_dagger(vec, model, rounds, steps, tasks, seeds, run_dir, device="cuda", epochs=10,
               beta0=1.0, beta_decay=0.5, demo_paths=(), log_fn=print, task_weights=None, lr=3e-4):
    """第 0 轮纯专家，之后 beta 每轮乘 beta_decay。数据集累积。"""
    os.makedirs(run_dir, exist_ok=True)
    paths = list(demo_paths)
    beta = beta0
    history = []
    for k in range(rounds):
        path = os.path.join(run_dir, f"dagger_{k:02d}.npz")
        log_fn(f"DAgger 第 {k} 轮：beta={beta:.2f}，每环境 {steps} 步")
        _, episodes = collect(vec, model, steps, tasks, seeds, beta=beta,
                              device=device, seed=k, out_path=path, run_dir=run_dir, log_fn=log_fn,
                              task_weights=task_weights)
        paths.append(path)
        data = load_demos(paths)
        model, bc_hist = train_bc(data, model=model, epochs=epochs, device=device, log_fn=log_fn, lr=lr)
        summary = summarize_episodes(episodes)
        history.append({"round": k, "beta": beta, "samples": int(len(data["labels"])), "episodes": summary,
                        "bc": next((h for h in reversed(bc_hist) if h.get("best")), bc_hist[-1])})
        with open(os.path.join(run_dir, "dagger_history.json"), "w") as handle:
            json.dump(history, handle, indent=2, ensure_ascii=False)
        torch.save({"config": model.config(), "state_dict": model.state_dict(), "extra": {"dagger_round": k}},
                   os.path.join(run_dir, "bc.pt"))
        beta *= beta_decay
    return model, history


def summarize_episodes(episodes):
    out = defaultdict(lambda: {"n": 0, "score": 0.0, "success": 0.0, "survival": 0.0})
    for ep in episodes:
        row = out[ep["task"]]
        row["n"] += 1
        row["score"] += ep["score"]
        row["success"] += float(ep["success"])
        row["survival"] += ep["survival_steps"]
    for row in out.values():
        for key in ("score", "success", "survival"):
            row[key] /= max(row["n"], 1)
    return dict(out)
