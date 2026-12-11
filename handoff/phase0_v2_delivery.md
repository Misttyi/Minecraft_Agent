# Phase 0 V2 冻结交付与 Phase 1 开工回执

**结论 `ready_with_gaps`。** 按任务书 `2afa10450c272c0fddbfaf07b21f6a8506f9cecb`，冻结包两侧均有合格数据。旧完整链 1 个训练世界、4 个验证世界保留为覆盖事实。这项缺口限制上线范围，Phase 1 可按冻结清单启动离线 BC。

| 拆分 | 窗口 | 动作行 | 世界 | V1 迁移 | V2 原生 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 训练 | 673 | 12,832 | 44 | 11,857 | 975 |
| 验证 | 132 | 5,454 | 28 | 5,267 | 187 |

- 数据包 SHA-256 `5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e`。
- Dispatch SHA-256 `5bb36236770abf8a746347a9c460cbd6d38c512c59846e714958e9336d4be5d5`。运行时 `bc_pairs=[]`、`hunt_windows=[]`，食物动物攻击和敌对迎击均关闭。离线 `training_pairs` 有 28 个配对，其中 27 个双侧有行。
- 基线 `3add573f62ec1aad576012ef38c02cc73bac0edb`。V1 来源 `2f82e0e`、包 SHA-256 `21a71dcd484bdae933e0d4a5372f35ab6a0625044700bca8149a69ef45359089`。V2 收据 `1f39de9`、负载 `5c4c88e`、原包 SHA-256 `6aac3f4ec334dce6ece5d22816ab2ca76ea4925d6b8d42c02c7fcbb74968e2fb`。2 号对 `ae1911d` 的反向审阅及旧时段、肉类兼容异议已记入来源。[发布收据](https://github.com/Misttyi/Minecraft_Agent/blob/1f39de9/handoff/agent2_phase0_v2.md) · [反向审阅](https://github.com/Misttyi/Minecraft_Agent/blob/1f39de9/evidence/agent2/phase0_v2_supplement/manager_review.md)

## 复标、迁移与限制

- V2 复标新增 12 行，训练 8、验证 4。V1 的两个历史牛猪近距挥击另行通过前帧复核，各侧 1 行。720107 的中断仍记录为恢复链。720121 的两条被复审的跟踪前帧继续记为 `uncertain`。入选的短窗以原动作序号连续分段。
- V1 保留有名 61 维前缀。已知新肉字段按原值编码，缺失字段尾补零，同时以原前 mask 与全部相关 V2 兼容 mask 求交，未经证明的动作位关闭。旧挖掘和封顶按技能意图和原版标识留存，新版效果看 V2 原回放。[复标登记](../runs/bc/phase0_manager_v2/relabel_reviews.jsonl) · [隔离记录](../runs/demo/phase0_v2/exclusions_rows.jsonl)
- 狩猎阶段 `find/track/approach/strike/pickup` 的冻结训练行依次为 **324/2/2/4/1**，验证为 **150/1/0/2/2**。其余未证实前 POV 的阶段、真机感知和缺肉类继续留缺口。V2 原回放已见新增肉类实际进食和新版封顶。[支持表](../runs/bc/phase0_manager_v2/support.csv) · [局部技能与事实链](../runs/bc/phase0_manager_v2/local_coverage.csv) · [进食覆盖](../runs/bc/phase0_manager_v2/meal_coverage.csv)
- 113 次新版全天低饱食无肉尝试中，22 次在 9,000 刻前，91 次在该分界及之后，后者涉及训练 9 个、验证 4 个世界。按当前 Manager 的黄昏改算，**28 次**位于分界后但仍属白天，26 次在黄昏、37 次在夜间。旧规则会在启动时错过前一组的白天机会，也会在续跑时截断 720117（8,608 刻启动、9,016 刻攻击）。720109 在 11,376 刻触发已过当前黄昏门槛。实际开放要分别验证新启动和续跑时窗。当前空窗口保留，测试确认黄昏优先级阻断跨黄昏追猎。[狩猎时段分箱](../runs/bc/phase0_manager_v2/hunt_ticks.csv)

## Phase 1 输入与复验

冻结输入位于 [runs/demo/phase0_v2](../runs/demo/phase0_v2/)，含 67 维 schema、两份清单、三份索引、805 个四键 NPZ 和包清单。按 `(path,row)` 接技能阶段。训练读取离线 `training_pairs` 与冻结数据，课程运行时仍按 `bc_pairs` 和 `hunt_windows` 控制。原记录的教师字段、种子、结果和原因码留在旁路。[派发与训练范围](../runs/bc/phase0_manager_v2/dispatch.json)

```bash
python -B scripts/phase0_v2.py build --legacy LEGACY_CHECKOUT --supplement SUPPLEMENT_DATA
python -B scripts/phase0_v2.py verify --data runs/demo/phase0_v2
python -B -m unittest discover -s runs/bc/phase0_manager_v2/tests -p 'test_*.py' -v
```

构建、全量 verify、单测与项目实际 `load_demos` 均退出 0。[发布验收日志](../runs/bc/phase0_manager_v2/release_validation.log) 保留实测输出。新增补采、实机启动、学习交互和优化器更新均为 0。
