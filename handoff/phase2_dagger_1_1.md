# DAgger1.1 真实执行与 DAPG 交接

**交付决定为 `keep_cbc1_1`。冻结交付组合为 CBC1.1 + M1.2。** DAgger1.1 真实采集执行完整，未达到既定开训门槛。训练为 0 epochs、0 次优化器更新，成对评测为 0 对。本轮执行了 CBC1.1 + M1.3 的真实基线回归。

本轮基于 `7ea3b3c479846f3313b09dd82f7bac7c2a6ae88c` 继续。初始离线集成、冻结输入及原结算见[前一提交的交接](https://github.com/Misttyi/Minecraft_Agent/blob/7ea3b3c479846f3313b09dd82f7bac7c2a6ae88c/handoff/phase2_dagger_1_1.md)。本轮修改了预算继承、剩余两局的定位干预配额，以及无候选时的基线评测入口。CBC1.1、M1.3、Agent 2 专家实现、冻结模型输入及训练准入标准沿用交接版本。新增预算门控回归通过。

## 冻结交付接口

- CBC1.1 使用 `runs/bc/phase1_1_bc/conditional/bc.pt`，SHA‑256 为 `0f19ffd6f94b7934ae78c51531cacb10844158184dc48b57d221051af6ee53b6`。
- M1.2 的已验收实现固定在 `phase1-2/joint-eval` 的 `c90ae947f3d24f8e6b641338e8f6456f1fa072a2`，运行时用 `scripts.phase1_2_joint_eval.load_joint_agent()`。M1.3 由本分支的 `mc_rl.phase2_dagger.evaluate.load_baseline()` 加载，经之前离线结算及本轮真实基线回归。
- 条件词汇来自 `runs/bc/phase1_1_bc/condition_map.json`，分派来自同目录的 `dispatch.json`，路由来自 `runs/bc/phase1_2_manager/routes.json`。课程掩码使用 `mc_rl.macros.action_mask`，运行时由 `SkillAgent` 叠加路由约束。
- 学生接口 `policy(obs, condition)` 接收 `uint8[64,64,3]` 的 POV、`float32[67]` 的向量、`bool[33]` 的掩码和 39 个冻结条件之一。输出 33 个动作分数。[冻结输入](../runs/bc/phase2_dagger_1_1/locks/inputs.json)

## 真实定向采集

| 采集世界 | 决策步 | 游戏刻 | 专家查询 | 执行干预 |
| --- | ---: | ---: | ---: | ---: |
| 91032201 | 2,438 | 23,800 | 270 | 16 |
| 91032202 | 2,311 | 23,800 | 225 | 14 |
| 91032203 | 2,755 | 23,800 | 786 | 8 |
| 91032204 | 2,527 | 23,800 | 659 | 0 |

前两局后聚合纳入 16 条新纠错，其中 11 条主目标纠错，0 个合格纯学生来源世界。两局首次干预都缺乏清晰的公开目标证据。末两局分别保留 8 次以外的干预空间供收割或拾取，继续使用原 16 次单局干预硬上限。

4 局共执行 38 次干预，37 条录得进展。逐帧复核和聚合保留 20 条新纠错及 1 条历史 Agent 2 自然纠错。新主目标纠错 13 条，含 1 条可见原木掉落物的直接对准纠错。接受的纯学生边界仅来自 `91032203`。开训要求至少 16 条新主目标纠错和 2 个具有合格纯学生边界的世界，同时要覆盖收割或拾取。3 条受控纠错继续留作诊断。实际训练采样比例不适用。[准入判定](../runs/bc/phase2_dagger_1_1/round_01/data/train_gate.json) · [逐帧复核](../runs/bc/phase2_dagger_1_1/round_01/data/pov_review.json)

## 真实基线回归

同一基线使用预先冻结的开发评测种子。没有通过开训门槛的候选，因此无成对指标。表中首木单位为游戏刻。

| 开发评测种子 | 首木 | 完整合成链 | 封顶 | 全天存活 | 实证恢复事件 | shelter_relocate 宏 |
| --- | ---: | --- | --- | --- | ---: | ---: |
| 91032301 | 10976 | 否 | 是 | 是 | 5 | 0 |
| 91032302 | 未获得 | 否 | 否 | 否 | 0 | 0 |
| 91032303 | 未获得 | 否 | 否 | 是 | 47 | 0 |

本轮未取得 M1.3 在实机中完成有界退出的验证证据。 M1.3 的独立回归未达交付线，包括有界退出实证、完整合成链覆盖、首木覆盖。 [基线回归结果](../runs/bc/phase2_dagger_1_1/round_01/eval/minerl/m13_regression.json) · [M1.2 已有真实验收](../runs/bc/phase1_2_joint_eval/eval/minerl/summary.json)

## 有效路线预算与历史记录

| 账目 | 决策步 | 局数 |
| --- | ---: | ---: |
| 继承的 CBC1.1 与 M1.3 应计训练交互 | 0 | 0 |
| DAgger1.1 真实采集 | 10,031 | 4 |
| 当前有效路线累计训练 | 10,031 | 4 |
| DAPG 剩余内部训练额度 | 89,969 | 96 |
| 本轮独立真实基线评测 | 5,167 | 3 |

100,000 决策步或 100 局先到即停。独立真实评测单列。CBC1.1 是离线训练，M1.3 集成前没有新的实机策略训练交互。[当前预算口径](../runs/bc/phase2_dagger_1_1/locks/training_route_budget.json) · [完整本轮结算](../runs/bc/phase2_dagger_1_1/result.json)

- 旧 Agent 4 联合训练账记载 77,261 决策和 99 局，已含当时上游 DAgger。旧分支的主训练和无 BC 运行仍可追溯。[Agent 4 旧账](https://github.com/Misttyi/Minecraft_Agent/blob/758e29ab33d9e6ba5ae0b36b9ab59bec0134c195/handoff/agent4.md)
- 废弃的 DAgger1.0 采集为 11,256 决策、6 次启动，其中 4 局完成。旧成对评测为 18,172 决策、8 次启动。[DAgger1.0 历史报告](phase2_dagger.md)
- 早期 Route 3 两份经去重的训练记录包含 6,399 决策、20 局。继续保留其原账。旧汇总有可能涵盖同批记录，各历史数字分别列出。[早期历史索引](../runs/bc/phase2_dagger/locks/budget.json) · [原项目口径结算](../runs/bc/phase2_dagger_1_1/locks/shared_training_budget.json)
- Agent 2 Phase 2 专家侧历史开销为 4,145 决策、22 次启动，沿用其原结算。[Agent 2 历史结算](../evidence/agent2/phase2_completion/budget_closeout.json)
