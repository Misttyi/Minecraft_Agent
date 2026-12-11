# Phase 1 V2 · 3 号任务书 · 技能条件化 BC 与 Survival Manager 联调

用正式签收的 V2 数据从随机初始化训练技能条件化 BC，并接入课程 v1.2.0 上已验收的 Survival Manager。交付可以在真实环境运行、能分辨任务选择和低层动作失败的冻结学生策略。用同一 V2 数据和 Manager 做无条件 BC 消融，旧 `bc0` 成绩作为历史参考。[Phase 0 适配与接口](../phase-0/agent-3.md) · [任务索引](../README.md)

## 1. 开工条件、版本及权限

- 在独立 checkout 从 `handoff/phase0_v2_delivery.md` 指定的实际集成提交创建 `agent3/phase1-skill-bc-v2`。该提交须基于 `integration/course-v1.2.0@3add573f62ec1aad576012ef38c02cc73bac0edb`，按修订后的 Phase 0 验收通过 `ready` 或 `ready_with_gaps`。完整狩猎链数量、个别技能或时段缺口仅限制对应部署，BC 按冻结清单训练。提交须绑定 2 号签收、原包与规范化包的 SHA-256、Manager 配置和测试结果。留存 git HEAD、worktree、Python/NumPy/PyTorch 和 MineRL 版本。待签收时可以准备模型结构和测试夹具，正式训练使用已冻结 V2 输入。
- 读取 `runs/demo/phase0_v2/{schema.json,package_manifest.json,train.txt,validation.txt,trajectories.jsonl,windows.jsonl,annotations.jsonl}`、`runs/bc/phase0_manager_v2/{dispatch.json,support.csv,hunt_coverage.csv,meal_coverage.csv}` 及同版 Manager。数据和运行时条件使用同一词表和特征/动作指纹。以前的 61 维包、词表设计和历史回放仍可追溯。[旧联合交付](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/handoff/phase0_delivery.md)
- 可写 `mc_rl/skill_bc.py`、`mc_rl/skill_agent.py` 中的模型桥接、`scripts/phase1_skill_bc.py`、`runs/bc/phase1_skill_bc_v2/` 和 `handoff/agent3_phase1_v2.md`。如发现新版 Manager 或数据契约缺陷，回到 Phase 0 V2 适配路径修复并重跑受影响验收，重新锁定版本。课设任务、`survive_day/`、原基础观测/动作表、教师原件、历史权重、正式 `submission.py` 由原规范与负责人管理。现有官方 `bc_step` 是模板 TODO，本任务的新入口实现条件化训练，传统 CLI 和 `ActorCritic` 权重加载保持兼容。[官方模型](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/mc_rl/models.py) · [新版评测入口](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/survive_day/eval.py)

## 2. 分步实施

1. **锁数据和部署范围。** 在最终 V2 提交执行 Phase 0 验证器，写入数据/代码/配置散列。按清单读取 `uint8[N,64,64,3]`、`float32[N,67]`、`bool[N,33]` 和 `int64[N]`，用 `(path,row)` 查唯一技能/阶段。两种条件输入均为 `int64[N]`，保证配对合法。学生只接收标准观测、前 mask 和阶段条件，成功/失败、教师特权、世界标识及时间戳只作元数据。核对新版原生和 61→67 迁移子集的来源标记，所有验证行保持原世界拆分。训练从真实入选标签读取 `training_pairs`，不以 `dispatch.json` 的在线 `bc_pairs` 过滤合格离线行。运行时按冻结的 `bc_pairs` 与 `hunt_windows` 约束低饱食搜猎的物种、条件和阶段，缺依据可保持关闭。
2. **实现并训练匹配对照。** 复用 v1.2.0 `PovEncoder`（保持输入 64×64）和状态 MLP 尺寸。拼接技能和全局技能/阶段 embedding，输出 33 个 logits，在交叉熵和贪心推理前屏蔽非法动作。保存两个模型，`conditional` 用实际条件，`unconditioned` 将同宽条件通道置零，其余网络、初始化种子、训练行、抽样次序、优化器和学习率一致。两组均随机初始化。训练按阶段、世界与窗口分层抽样，限制长时间蹲守/等待权重，保留动作稀有切片。可从 CPU、seed 3303、batch 128、Adam lr=3e-4、10 轮作为首版固定配置，最终按实际 V2 行数登记抽样与优化步数。验证按真实行和世界分布遍历一次。筛选指标和训练轮次在运行前锁定，不根据留出结果改阈值或选权重。
3. **连到新版 Manager。** 用 Phase 0 V2 的单边界适配和 `make_agent(checkpoint_path, device="cpu")` 提供 `agent(observation, env)`，并声明 POV 64×64。复用官方 `MacroAgent` 展开，保持 `action_repeat=1/8`、跨局重置、合法动作和正式环境视图测试。食物动物攻击和敌对迎击各有独立开关；食物动物仅在 `dispatch.json` 允许且实际 POV/历史满足条件时启用。缺乏支持时用已验收的合法装备/进食、有限搜索、安全撤离或备庇护等回退。七个零样本阶段及任何训练未覆盖的组合禁止调用模型。调度原因、模型请求和实际执行的技能/动作分别落日志，分开量化 Manager、BC 与兜底的贡献。
4. **离线对照与 mock。** 使用同一 V2 验证行报告 NLL、top-1、按支持阶段的宏平均、稀有动作及按世界/任务/原生或迁移来源的分母。检查低饱食搜猎五阶段及肉类选择、装备、进食、采木、合成、真实离水和封顶片段。用实际验证集确认条件 BC 相对等预算消融的效果。零支持和只靠脚本的结果单列。运行不更新参数的 mock，验证动作边界、掩码、假阳性、失败回退和两个开关。
5. **新版配对冻结评测。** 开跑前登记开发和留出 `(seed,task,实测截止刻)`、种子排除表、启用路由及额度。建议开发 3 个不同世界覆盖全天开局、黄昏及食物条件；用两策略 `conditional+Manager`、`unconditioned+Manager` 同设定自然出生各跑一次。开发完成锁定权重和配置，在另外 3 个预留全天种子配对冻结。验证、训练、旧开发/冻结、其他保留和正式十种子不得重复用来开发或留出。若任务机会未出现写分母 0，保留出生点、游戏刻和未完成原因。评测用装好的 Linux/WSL2、新版原环境、默认正式 repeat=1、64×64、确定性出手，两个对比只改变模型是否使用技能条件。实际最长 24,000 刻；按课程 `survival_steps >= 23800` 且仍存活记录 `completed_day`。旧 `bc0` 从历史 JSON/回放引用，标明环境、协议、不参与新版头对头比较和晋级阈值，无重测工作项。[历史权重与结果](https://github.com/Misttyi/Minecraft_Agent/blob/1753e849406dee2c1184d347b387875cb6ec98be/handoff/agent3_initialization.md)
6. **报告下一阶段可修的失败。** 保存标准观察引用、实际前掩码、决策序号/前后刻、请求/实际 `skill_id/phase_id`、动作来源和 ID、理由、进展、终态及回放。配方机会区分未分派、已分派未选、已执行无效果。对低饱食狩猎分别统计有效触发、找回、近距、出击、拾取、未判定。标清是否属于 Manager 决策问题、低层动作失败或证据不足。Phase 2 按交接中的可复核失败另行安排。

## 3. 预算与通过标准

**预算按最终采用路线端到端计算。** 正式训练总账累积该路线所有现阶段及后续阶段的训练用环境交互，`decision_steps <= 100000` 且 `episodes <= 100`，任一到顶立即停止发训练动作。每次宏动作选择记一次决策，底层 `ticks` 单列。后续选入路线的 DAgger/PPO/DAPG 在线训练、训练型冒烟、失败与重试中实际消耗的决策及局数均计账。沿用同一总账，复用在线学生数据时带回其来源待计成本，避免重复计或漏计。旧 `bc0` 和其他历史路线仅作参考，从新路线总账剔除。

本 Phase 1 为离线 BC，学生训练交互记 0/0；optimizer updates、数据行、耗时和 GPU/CPU 用量独立登记。课程总账没有 optimizer updates 上限，原 2,128 次的实验限制撤销。2 号纯老师示范、无更新 mock、冻结评测和消融评测单列实际规模。设置真实冻结评测前的运行队列和墙钟/启动上限以保护环境资源，按当前获分配的机器额度执行。无额外付费、下载、依赖安装与历史权重改写。正式课程口径见[新版作业第七节](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/Homework2-Minecraft.md)。

- **硬性门槛。** 全量数据及掩码校验通过、无非法宏动作、无教师字段输入、67 维模型训练/保存/加载可复现、零样本无模型调用、repeat=1/8 及跨局重置测试通过。训练与冻结评测分账，冻结前后权重与配置哈希一致。
- **有效条件收益。** 条件 BC 的部署支持阶段宏平均 top-1 不低于无条件消融，并在至少一个有训练/验证支持的核心动作切片出现净新增命中。支持很少的切片列实际分母，无法证明收益可完成诊断并记 `no_promotion`。
- **真实晋级。** 条件 BC+Manager 在至少 2 个独立真实世界合计确认 2 条不同核心技能链，其中至少一条为实际制台并放台或实际封顶。与新版无条件消融的相同留出协议相比，全天达标世界数和 6,000 刻内首木世界数不下降，存活中位数至少达到对照的 90%。各链报告机会数、世界数、动作来源和成功数。有效进食与拾肉凭实际事件，确认封顶或离水需要可核验画面/证据；只有代理或缺机会时保留未知。仪表指标未通过或无相应真实环境时提交冻结候选及 `no_promotion/blocked` 结论。

## 4. 执行入口与交付路径

以下为本任务应提供的 CLI，`--run` 缺省 `runs/bc/phase1_skill_bc_v2`。训练、测试和冻结实机命令均从 repo 根执行。

```bash
python -B scripts/phase0_v2.py verify --data runs/demo/phase0_v2
python -B scripts/phase1_skill_bc.py preflight --data runs/demo/phase0_v2
python -B -m unittest discover -s runs/bc/phase1_skill_bc_v2/tests -p 'test_*.py' -v
python -B scripts/phase1_skill_bc.py train --variant conditional
python -B scripts/phase1_skill_bc.py train --variant unconditioned
python -B scripts/phase1_skill_bc.py compare-offline
python -B scripts/phase1_skill_bc.py eval --env mock --split smoke
xvfb-run -a python -B scripts/phase1_skill_bc.py eval --env minerl --split development
python -B scripts/phase1_skill_bc.py lock
xvfb-run -a python -B scripts/phase1_skill_bc.py eval --env minerl --split holdout
```

| 路径 | 必交 |
| --- | --- |
| `runs/bc/phase1_skill_bc_v2/` | `config.json`、`protocol.json`、`lock.json`、冻结的数据/Manager/支持表版本、`preflight.log`、`tests/`、`tests.log`、`compare_offline.json`。 |
| `runs/bc/phase1_skill_bc_v2/{conditional,unconditioned}/` | `bc.pt`、`train.jsonl`、`offline_metrics.json`。检查点写 67 维接口、POV、词表和动作映射指纹、数据/config 哈希、训练采样与实际更新数。 |
| `runs/bc/phase1_skill_bc_v2/eval/` | `smoke/`、`development/`、`holdout/` 的逐局结果、trace 与回放索引，`budget.jsonl` 分类记录训练/离线/评测。大回放提供已有共享存储定位、复现路径和 SHA-256。 |
| `handoff/agent3_phase1_v2.md` | 给项目负责人、1 号、4 号的自包含执行报告：V2 签收、命令与退出码、两个新版学生的指标、历史 `bc0` 参考、实际预算、晋级结论以及可复核的下一阶段失败窗口。既有 DAPG 只接受 `ActorCritic` 权重，新条件化模型的加载衔接另行安排。 |
