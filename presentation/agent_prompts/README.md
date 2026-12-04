# 四人提示词与改动对照

这组提示词从 `agent3-rework-v4` 的原交付状态复现当前工作区。评测端把原 DAPG 网络和新增候选并排保留。候选的行为片段分给 2、3、4 号，由 1 号统一集成到原有评测入口。四人按原分工交付源码、证据、报告和展示。

## 对比起点

v4 离线训练的初始结果在 [`b7908df`](https://github.com/Misttyi/Minecraft_Agent/commit/b7908df)。随后 [`9699a8c`](https://github.com/Misttyi/Minecraft_Agent/commit/9699a8c) 记录真实技能诊断，[`4e7665c`](https://github.com/Misttyi/Minecraft_Agent/commit/4e7665c) 汇齐权重和交接，[`7d65dba`](https://github.com/Misttyi/Minecraft_Agent/commit/7d65dba) 补充环境说明。上述三个后续提交均未修改 `mc_rl/agents.py` 和 `submission.py`，因此两处策略差异对应同一初始源码。执行时以材料齐全的 `7d65dba` 作为交接起点。 [v4 交付索引](../../handoff/agent3_delivery_v4.md)

当前工作区没有 Git 元数据。对比采用远端源码与本地对应文件的非空行核对，并复查本轮已产生的证据文件。结果确认 `mc_rl/agents.py` 和 `submission.py` 存在本轮候选相关改动。已核对的 `mc_rl/expert.py`、`mc_rl/imitation.py`、`mc_rl/ppo.py`、`tests/test_mc_rl.py` 和 `handoff/agent1.md` 与基线内容一致。 [基线策略代码](https://github.com/Misttyi/Minecraft_Agent/blob/7d65dba/mc_rl/agents.py) · [基线提交入口](https://github.com/Misttyi/Minecraft_Agent/blob/7d65dba/submission.py)

## 提示词

| Agent | 负责交付 | 提示词 |
| --- | --- | --- |
| 1 号 xky | 候选集成、双评测入口、原权重对照、正式十种子与打包 | [给 1 号](agent1.md) |
| 2 号 lwy | 避水与低氧脱险、采木和狩猎搜索、留证与老师示范 | [给 2 号](agent2.md) |
| 3 号 lqr | 资源门槛、合成顺序、备肉进食及工作区回返、报告与看板 | [给 3 号](agent3.md) |
| 4 号 hyw | 优先级、日落三格庇护、宏动作及时结束、训练记录、验收与答辩 | [给 4 号](agent4.md) |

## 当前改动与负责人

| 改动或沿用的基线能力 | 负责完成 | 验收产物 |
| --- | --- | --- |
| v4 基线已有白天脚本、普通 `PolicyAgent` 和模块级 `agent` | 1 号沿用 | 三基线及原 DAPG 的真实对照 |
| 提取 `_choose_masked`，新增 `SurvivalPolicyAgent`，导出共享同一 CPU 权重的 `candidate_agent` | 1 号集成 | `mc_rl/agents.py`、`submission.py`、导入与跨局回归 |
| 标准画面疑似水面、低氧绕回最近干地、找树与停滞恢复、找猎物与拾肉 | 2 号实现相应片段，1 号合入 | 前进避水、跳游、采木和持剑追猎的测试及真实回放核验 |
| 探索满 32 格、采木后留 3 根、从工作台到木制工具、工作区 24 格/8 格回返 | 3 号实现相应片段，1 号合入 | 原木保护、合成顺序、工具完成和回返用例 |
| 白天备肉至少 2 份、午后目标 5 份、饥饿 ≤17 才自动进食且每次留至少 1 份 | 3 号实现门槛，2 号提供狩猎动作，1 号合入 | 实际拾肉、进食及库存流水 |
| 只在 `[10800,12000)` 启动庇护，三格才封顶、超过深度及时停挖 | 4 号实现相应片段，1 号合入 | 开挖、深度和封顶时刻，三格回归 |
| 肉减少后结束本次宏动作并松键，队列截断后校正时钟 | 4 号交付执行规范，1 号实现调用与状态管理 | 动作重复 1 和 8 的回归，连续按键仍保留一份肉 |
| v4 基线已有 PPO 两项数学作业、老师策略、BC/DAgger，现用实现经复验 | 2、3、4 号分别验证自己模块 | 原测试与必要专属回归 |
| 恢复原 DAPG 与关闭持续 BC 的完整日志、配置、预算和对照统计 | 4 号 | `runs/dapg/main/`、`runs/dapg/no_bc/`、[对照汇总](../../runs/dapg/training_comparison.json)、[4 号交接](../../handoff/agent4.md) |
| DAgger 初始化 mock PPO、原 DAPG 与消融的 mock 导入诊断及候选各阶段复验 | 4 号复验，1 号复核入口 | `runs/dapg/mock_dagger_init/`、15 项 [候选回归用例](../test_survival_candidate.py) 和下方逐局结果 |
| 正式评测、技能回放、看板、报告、展示和打包 | 1 号评测与打包，2 号核实技能，3 号报告与看板，4 号选型和展示 | 正式 JSON 和回放、报告、看板、`pre.pptx`、答辩记录与课程提交包 |

## 证据文件

| 阶段 | 当前结果与来源 |
| --- | --- |
| v4 原交付 | v3 和 v4 在 2800、2801 两开发种子上分别测试工具、狩猎和进食。两模型各任务均为 0/2，v4 有一局工具任务拿到 10 分。见 [v4 阶段报告](../../deliverables/report_agent3_rework_v4.md) |
| 原 DAPG 与初版候选 | 团队格式原 DAPG 权重相同。固定十种子 mock 达标从 0/10 到 10/10，存活中位数从 13,902.5 到 24,000 刻。见 [原 DAPG](../../runs/dapg/candidate_mock_agent.json) · [初版候选](../../runs/dapg/candidate_mock_candidate_agent.json) |
| 初版技能计分 | 全天任务 90，狩猎和进食 0，局末饥饿 0。见 [初版逐局分数](../../runs/dapg/candidate_mock_milestones.json) |
| 加入备肉与自动进食 | 同协议复跑，每局采得 4 份、吃 3 留 1，局末饥饿 14。狩猎 100、进食 80、全天 100，庇护仍是两格和 80 分。见 [进食版逐局分数](../../runs/dapg/candidate_meat_mock_milestones.json) |
| 当前三格标准场景 | 原版 mock 每局四只动物。十局均活到 24,000 刻，三格封顶且庇护 100，饥饿 14、进食 80、全天 100。见 [当前标准场景](../../runs/dapg/candidate_depth3_standard_mock.json) |
| 当前三格额外猎物场景 | 测试夹具单独多放 1 只牛，每局由候选实际打到 5 份肉、吃 4 留 1、局末饥饿 19。十局均活过一天且三格封顶，进食、庇护和全天均 100。见 [补给场景](../../runs/dapg/candidate_depth3_extra_prey_mock.json) |

当前候选策略参考 [完整实现](../../mc_rl/agents.py) 和 [入口](../../submission.py)。分发提示词时一并提供这两个文件、回归用例和日志。早期版本仅作为对照，最终复现以三格版、17 点进食阈值、午后 5 份肉目标及保留 1 份库存为准。

## 合并和交接顺序

1. 2、3、4 号分别完成分配到的行为片段并附用例。1 号统一合并候选源码和提交入口。团队锁定文件继续使用基线。
2. 4 号复验原训练与 mock，1 号在可用的 MineRL 环境跑同权重真实配对。锁定正式种子与协议并保存权重哈希。2 号逐种子核对回放和里程碑。
3. 3 号完成报告和看板，4 号用正式证据定稿展示和答辩。1、4 号共同冻结选型，1 号验证助教入口并最终打包。

正式真实十种子、最终权重及展示仍待交付。圆石、煤、合成火把、放置照明在当前候选仍未完成，提示词中给出接续分工。该四项的待改进工作与本轮已实现的候选行为分别记账。
