# 配对实测

两个比较分别检验候选老师和正式在线接管。每个数字是接手至最后观察的游戏刻。匹配指前缀、接手刻、姿态、五项库存、空气、生命、准星和局部网格相同。独立重置仍可能有实体和画面差异，像素差记在 pairs.jsonl。

| 世界 | 比较 / 触发 | 对照 | 干预 | 配对结果 |
|---|---|---|---|---|
| 3955 | ab / miss | [达标 · 528](trials/ab_3955_miss_old.npz) | [达标 · 240](trials/ab_3955_miss_candidate.npz) | 双方达标 |
| 3955 | ab / normal | [达标 · 152](trials/ab_3955_normal_old.npz) | [达标 · 664](trials/ab_3955_normal_candidate.npz) | 双方达标 |
| 3958 | ab / miss | [达标 · 224](trials/ab_3958_miss_old.npz) | [达标 · 208](trials/ab_3958_miss_candidate.npz) | 双方达标 |
| 3958 | ab / normal | [达标 · 96](trials/ab_3958_normal_old.npz) | [达标 · 200](trials/ab_3958_normal_candidate.npz) | 双方达标 |
| 4110 | bc / miss | [达标 · 1408](trials/bc_4110_bc_student.npz) | [失败 · 1600](trials/bc_4110_bc_expert.npz) | 仅对照达标 |
| 4111 | bc / 未触发 | [未触发 · —](trials/bc_4111_bc_student.npz) | 无接管 | 未触发 |
| 4112 | bc / miss | [失败 · 1600](trials/bc_4112_bc_student.npz) | [达标 · 296](trials/bc_4112_bc_expert.npz) | 仅干预达标 |
| 4110 | bc_again / 未触发 | [未触发 · —](trials/bc_again_4110_bc_student.npz) | 无接管 | 未触发 |
| 4112 | bc_live / first_log | [达标 · 216](trials/bc_near_4112_bc_student.npz) | [达标 · 120](trials/bc_live_4112_bc_expert.npz) | 未匹配 |
| 4110 | bc_near / 未触发 | [未触发 · —](trials/bc_near_4110_bc_student.npz) | 无接管 | 未触发 |
| 4112 | bc_near / first_log | [达标 · 216](trials/bc_near_4112_bc_student.npz) | [未触发 · 112](trials/bc_near_4112_bc_expert.npz) | 未匹配 |
| 4110 | bc_prefix / 未触发 | [未匹配 · —](trials/bc_prefix_4110_bc_student.npz) | 无接管 | 未匹配 |
| 3955 | gated / miss | [达标 · 528](trials/ab_3955_miss_old.npz) | [达标 · 240](trials/gated_3955_miss_gated.npz) | 双方达标 |
| 3955 | gated / normal | [达标 · 152](trials/ab_3955_normal_old.npz) | [达标 · 368](trials/gated_3955_normal_gated.npz) | 双方达标 |
| 3958 | gated / miss | [达标 · 224](trials/ab_3958_miss_old.npz) | [达标 · 208](trials/gated_3958_miss_gated.npz) | 双方达标 |
| 3958 | gated / normal | [达标 · 96](trials/ab_3958_normal_old.npz) | [达标 · 328](trials/gated_3958_normal_gated.npz) | 双方达标 |

### 自然出生的 BC 接管

| 触发类别 | 完整配对 | BC 自行恢复 | 在线老师恢复 | 双方均失败 | 仅老师恢复世界 | 未匹配 | 证据不足 |
|---|---:|---:|---:|---:|---:|---:|---:|
| miss | 2 | 1 | 1 | 0 | 1 | 0 | 0 |
| first_log | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

首次拾木专项的重复自然开局、历史前缀重放及近树诊断起点均在上表逐行列出，单独解释。开放窗口到时记失败，未触发不入恢复率分母。

共保留 23 条实际动作轨迹、1184 次决策。为定位出生姿态而额外执行的重置不算动作轨迹。训练更新 0。触发水下空气下降的轨迹 0 条，有工作台点击的轨迹 0 条。
