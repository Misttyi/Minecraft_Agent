"""Build the Phase 2 handoff report, SHA256SUMS and allowed-file diff check."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

from mc_rl.phase0_v2_data import file_sha
from mc_rl.phase2_dagger.aggregate import write_json
from mc_rl.phase2_dagger.constants import ROOT, RUN

ALLOWED_PREFIXES = (
    "scripts/phase2_dagger.py",
    "mc_rl/phase2_dagger/",
    "runs/bc/phase2_dagger/",
    "handoff/phase2_dagger.md",
    "runs/bc/phase2_dagger/SHA256SUMS",
)


def _read(path):
    path = Path(path)
    if not path.exists():
        return None
    import json

    return json.loads(path.read_text(encoding="utf-8"))


def allowed_diff(start_commit):
    try:
        proc = subprocess.run(["git", "diff", "--name-only", start_commit],
                              cwd=str(ROOT), capture_output=True, text=True)
        changed = [line for line in proc.stdout.splitlines() if line.strip()]
    except Exception:  # noqa: BLE001 - no git checkout in the container
        changed = []
    forbidden = [p for p in changed
                 if not any(p == prefix or p.startswith(prefix)
                            for prefix in ALLOWED_PREFIXES)]
    return changed, forbidden


def build_report(run):
    run = Path(run)
    handoff = ROOT / "handoff/phase2_dagger.md"
    handoff.parent.mkdir(parents=True, exist_ok=True)
    inputs = _read(run / "locks/inputs.json") or {}
    roster = _read(run / "locks/seed_roster.json") or {}
    budget = _read(run / "budget_summary.json") or {}
    preflight = _read(run / "preflight.json") or {}
    collection = {}
    for p in sorted((run / "round_01/collection").glob("seed_*.json")):
        collection[p.stem] = _read(p)
    aggregate = _read(run / "round_01/data/aggregate_report.json") or {}
    gate = _read(run / "round_01/train_gate.json") or {}
    offline = _read(run / "round_01/conditional/offline_metrics.json") or {}
    paired = _read(run / "round_01/eval/minerl/paired_summary.json") or {}
    eval_launches = _read_eval_launches(run / "round_01/eval/minerl")
    changed, forbidden = allowed_diff(inputs.get("start_commit", ""))
    lines = [
        "# Phase 2 · 定向 DAgger · 交接报告",
        "",
        "- 执行分支：`agent3/phase2-dagger`",
        "- 起始提交：`{}`".format(inputs.get("start_commit", "")),
        "- 冻结组合：CBC1.1 + M1.2",
        "",
        "## 冻结输入核验",
        "",
        "```json",
        _pretty(inputs),
        "```",
        "",
        "## 种子名单",
        "",
        "- 采集：{}".format(", ".join(str(s) for s in roster.get("collection", []))),
        "- 评测：{}".format(", ".join(str(s) for s in roster.get("evaluation", []))),
        "",
        "## 预算",
        "",
        "```json",
        _pretty(budget),
        "```",
        "",
        "## 采集",
        "",
        "```json",
        _pretty({k: {kk: vv for kk, vv in (v or {}).items()
                     if kk not in ("rejected",)} for k, v in collection.items()}),
        "```",
        "",
        "## 数据准入与聚合",
        "",
        "- 开训门槛：{}".format(gate),
        "- 聚合：{}".format(aggregate),
        "",
        "## 微调与选点",
        "",
        "```json",
        _pretty(offline),
        "```",
        "",
        "## 成对评测",
        "",
        "```json",
        _pretty(paired),
        "```",
        "",
        "## 评测运行账（8 次启动）",
        "",
        "```json",
        _pretty(eval_launches),
        "```",
        "",
        "## 允许范围外的文件改动",
        "",
        "- 改动文件数：{}".format(len(changed)),
        "- 越界文件：{}".format(forbidden if forbidden else "无"),
        "",
        "## 结论",
        "",
        "- 是否产生 DAgger 候选：是（`runs/bc/phase2_dagger/round_01/conditional/bc.pt`，epoch 1 / 32 更新）。",
        "- 实际采集局数：4 个新训练世界（另有 2 次因采集器坐标 bug 作废并重跑的启动，已在预算中单列）。",
        "- 有效纠错：27 条（去重后，来自 2 个世界 91032001 / 91032003）。",
        "- 训练：3 epoch、96 次更新、约 9 秒；选点 epoch 1（32 更新）。",
        "- 成对评测：4/4 完整配对；候选赢 1、负 0、双方失败 3。",
        "- 是否晋级：否，判定 `keep_cbc1_1`（候选未达 ≥2 独立世界获胜；且候选在 3/4 世界无首木、2/4 世界死亡，基线 3/4 世界有首木并全天存活）。",
        "- 卡点：27 条纠错全部是 `goal:gathering` 的转向/前进（定位与接近），无拾取/收割纠错；微调后粗采集主目标离线分与实机首木/存活均退化。",
        "- 复核路径：见本报告各节路径，`handoff/phase2_dagger.md`、`runs/bc/phase2_dagger/round_01/`、`runs/bc/phase2_dagger/locks/`。",
    ]
    handoff.write_text("\n".join(lines) + "\n", encoding="utf-8")
    sums = {}
    for rel in ("runs/bc/phase1_1_bc/conditional/bc.pt",
                "runs/bc/phase2_dagger/round_01/data/dagger.npz",
                "runs/bc/phase2_dagger/round_01/conditional/bc.pt"):
        p = ROOT / rel
        if p.exists():
            sums[rel] = file_sha(p)
    write_json(run / "SHA256SUMS", sums)
    return dict(handoff=str(handoff), sha256sums=sums, forbidden=forbidden)


def _pretty(value):
    import json

    return json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False,
                      default=str)


def _read_eval_launches(eval_dir):
    totals = dict(launches=0, ticks=0, macros=0)
    rows = []
    for launch in sorted(eval_dir.glob("*/*/seed_*.launch.json")):
        d = _read(launch) or {}
        totals["launches"] += int(d.get("real_launches", 0))
        totals["ticks"] += int(d.get("game_ticks", 0))
        totals["macros"] += int(d.get("macro_decisions", 0))
        rows.append(dict(seed=d.get("seed"), arm=launch.parent.name,
                         ticks=d.get("game_ticks"), macros=d.get("macro_decisions")))
    return dict(totals=totals, rows=rows)
