# Phase 2 · 定向 DAgger · 交接报告

- 执行分支：`agent3/phase2-dagger`
- 起始提交：`c90ae947f3d24f8e6b641338e8f6456f1fa072a2`
- 冻结组合：CBC1.1 + M1.2

## 冻结输入核验

```json
{
  "checks": {
    "m12_binding": true,
    "m12_lock_sha256": true,
    "phase0_package": true,
    "reserved_seeds": [
      11,
      23,
      47,
      83,
      149,
      211,
      307,
      401,
      503,
      607,
      2600,
      2601,
      2602,
      2603,
      2604,
      2605,
      2611,
      2702,
      2703,
      3100,
      3101,
      3102,
      3110,
      3112,
      3120,
      3122,
      3131,
      3132,
      3140,
      3142,
      3160,
      3316,
      3317,
      3342,
      3412,
      3500,
      3502,
      3511,
      3512,
      3520,
      3522,
      3531,
      3600,
      3601,
      3602,
      3603,
      3604,
      3650,
      3651,
      3652,
      3653,
      3654,
      3665,
      3670,
      3671,
      3673,
      3702,
      3811,
      3812,
      3813,
      3840,
      3841,
      3842,
      3860,
      3861,
      3862,
      3863,
      3864,
      3865,
      3866,
      3867,
      3868,
      3876,
      3884,
      3885,
      3886,
      3920,
      3921,
      3922,
      3923,
      3924,
      3926,
      3931,
      3950,
      3951,
      3953,
      3955,
      3956,
      3957,
      3958,
      3962,
      3964,
      3965,
      3970,
      3972,
      4110,
      4111,
      4112,
      61240,
      61241,
      61242,
      61243,
      61245,
      61246,
      61247,
      720100,
      720101,
      720102,
      720104,
      720105,
      720106,
      720107,
      720108,
      720109,
      720112,
      720113,
      720114,
      720115,
      720117,
      720118,
      720120,
      720121,
      720122,
      720123
    ],
    "teacher_sha256": true,
    "weights_sha256": true
  },
  "m12_lock_sha256": "c5e1354149437148f9025f3a84bc3eb092311b47e4f7d27028a0f89e9c2c9843",
  "phase0_package_sha256": "5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e",
  "start_commit": "c90ae947f3d24f8e6b641338e8f6456f1fa072a2",
  "teacher_file": "mc_rl/phase2_dagger/teacher_controller.py",
  "teacher_sha256": "a545816430ecab8b65dcd9aa25b35e76b83d4488d04d0665a8de395c76265d24",
  "weights": "runs/bc/phase1_1_bc/conditional/bc.pt",
  "weights_sha256": "0f19ffd6f94b7934ae78c51531cacb10844158184dc48b57d221051af6ee53b6"
}
```

## 种子名单

- 采集：91032001, 91032002, 91032003, 91032004
- 评测：91032101, 91032102, 91032103, 91032104

## 预算

```json
{
  "collection": {
    "decisions": 0,
    "expert_decisions": 0,
    "launches": 6,
    "macros": 11256,
    "queries": 0,
    "ticks": 117444,
    "wall_seconds": 2384.0503902590062
  },
  "collection_cap": {
    "first_batch_worlds": 2,
    "intervention_gap_bc_boundaries": 8,
    "max_expert_macros": 64,
    "max_expert_macros_per_world": 16,
    "max_macros": 12000,
    "max_macros_per_world": 3000,
    "max_starts": 4,
    "max_ticks": 95200,
    "max_worlds": 4,
    "ticks_per_world": 23800,
    "wall_seconds": 4800
  },
  "evaluation": {
    "decisions": 0,
    "expert_decisions": 0,
    "launches": 0,
    "macros": 0,
    "queries": 0,
    "ticks": 0,
    "wall_seconds": 0
  },
  "evaluation_cap": {
    "max_macros": 24000,
    "max_macros_per_world": 3000,
    "max_starts": 8,
    "max_ticks": 190400,
    "max_worlds": 4,
    "min_complete_pairs": 3,
    "ticks_per_world": 23800,
    "wall_seconds": 7200
  },
  "global_training_cap": {
    "decisions": 100000,
    "episodes": 100
  }
}
```

## 采集

```json
{
  "seed_91032001": {
    "bc_boundaries": 636,
    "error": null,
    "expert_macros": 14,
    "in_scope_boundaries": 626,
    "macros": 2471,
    "queries": 514,
    "seed": 91032001,
    "status": "completed",
    "ticks": 23800,
    "wall_seconds": 552.9626275020055
  },
  "seed_91032002": {
    "bc_boundaries": 1927,
    "error": null,
    "expert_macros": 0,
    "in_scope_boundaries": 443,
    "macros": 2171,
    "queries": 443,
    "seed": 91032002,
    "status": "completed",
    "ticks": 23800,
    "wall_seconds": 459.7125214340049
  },
  "seed_91032003": {
    "bc_boundaries": 1080,
    "error": null,
    "expert_macros": 16,
    "in_scope_boundaries": 1074,
    "macros": 2159,
    "queries": 215,
    "seed": 91032003,
    "status": "completed",
    "ticks": 22244,
    "wall_seconds": 410.1273792619977
  },
  "seed_91032004": {
    "bc_boundaries": 1743,
    "error": null,
    "expert_macros": 0,
    "in_scope_boundaries": 356,
    "macros": 2096,
    "queries": 356,
    "seed": 91032004,
    "status": "completed",
    "ticks": 22712,
    "wall_seconds": 437.6365000349979
  }
}
```

## 数据准入与聚合

- 开训门槛：{'eligible': 27, 'min_rows': 16, 'min_worlds': 2, 'passed': True, 'student_only_worlds': ['91032001', '91032003'], 'worlds': ['91032001', '91032003']}
- 聚合：{'eligible': 27, 'eligible_after_dedup': 27, 'eligible_before_dedup': 27, 'executed': 30, 'filter_reasons': {'outcome_unverified': 3}, 'rejections': {'condition': 49, 'expert_unsupported': 1303, 'no_disagreement': 146}, 'worlds': ['91032001', '91032003']}

## 微调与选点

```json
{
  "baseline_primary": 0.07311025517573423,
  "completed_epochs": 3,
  "retained": true,
  "selected": 1,
  "selected_primary": 0.062421762156957154,
  "selected_updates": 32,
  "selection": "qualified",
  "updates": 96
}
```

## 成对评测

```json
{
  "baseline_wins": 0,
  "candidate_wins": 1,
  "complete_pairs": 4,
  "decision": "keep_cbc1_1",
  "outcomes": {
    "both_failed": 3,
    "candidate": 1
  },
  "pairs": 4,
  "promote": false
}
```

## 评测运行账（8 次启动）

```json
{
  "rows": [
    {
      "arm": "seed_91032101",
      "macros": 2404,
      "seed": 91032101,
      "ticks": 23800
    },
    {
      "arm": "seed_91032102",
      "macros": 2800,
      "seed": 91032102,
      "ticks": 23800
    },
    {
      "arm": "seed_91032103",
      "macros": 2413,
      "seed": 91032103,
      "ticks": 23800
    },
    {
      "arm": "seed_91032104",
      "macros": 2491,
      "seed": 91032104,
      "ticks": 23800
    },
    {
      "arm": "seed_91032101",
      "macros": 2713,
      "seed": 91032101,
      "ticks": 23800
    },
    {
      "arm": "seed_91032102",
      "macros": 2938,
      "seed": 91032102,
      "ticks": 23800
    },
    {
      "arm": "seed_91032103",
      "macros": 1086,
      "seed": 91032103,
      "ticks": 12589
    },
    {
      "arm": "seed_91032104",
      "macros": 1327,
      "seed": 91032104,
      "ticks": 16336
    }
  ],
  "totals": {
    "launches": 8,
    "macros": 18172,
    "ticks": 171725
  }
}
```

## 允许范围外的文件改动

- 改动文件数：0
- 越界文件：无

## 结论

- 是否产生 DAgger 候选：是（`runs/bc/phase2_dagger/round_01/conditional/bc.pt`，epoch 1 / 32 更新）。
- 实际采集局数：4 个新训练世界（另有 2 次因采集器坐标 bug 作废并重跑的启动，已在预算中单列）。
- 有效纠错：27 条（去重后，来自 2 个世界 91032001 / 91032003）。
- 训练：3 epoch、96 次更新、约 9 秒；选点 epoch 1（32 更新）。
- 成对评测：4/4 完整配对；候选赢 1、负 0、双方失败 3。
- 是否晋级：否，判定 `keep_cbc1_1`（候选未达 ≥2 独立世界获胜；且候选在 3/4 世界无首木、2/4 世界死亡，基线 3/4 世界有首木并全天存活）。
- 卡点：27 条纠错全部是 `goal:gathering` 的转向/前进（定位与接近），无拾取/收割纠错；微调后粗采集主目标离线分与实机首木/存活均退化。
- 复核路径：见本报告各节路径，`handoff/phase2_dagger.md`、`runs/bc/phase2_dagger/round_01/`、`runs/bc/phase2_dagger/locks/`。
