# Phase 1 · 3 号 Agent 任务书 · 技能条件化 BC 与 Survival Manager 接线

> **执行状态**　项目已迁移到课程 v1.2.0。本文记录原 61 维基线的方案，训练入口和发布条件等待新补采与集成负责人统一定版。当前工作安排以[新版迁移说明](../course-v1.2-migration.md)为准。

在 Phase 0 的真实示范上从随机初始化训练技能条件化 BC，把它接到只读学生标准观测的 Survival Manager，交付一套可冻结、复现和追踪失败的学生策略。用相同数据和调度比较无条件 BC，再与历史 `bc0` 做实机对照。项目范围、后续阶段和责任人见[任务索引](../README.md)。

## 1. 启动判定与分工

技术结论为 **核心数据足以进入 Phase 1，无需整体返工**。冻结数据有训练 97 窗 / 13,514 动作 / 33 世界、验证 44 窗 / 6,252 动作 / 21 世界。采木与放台、命中拾肉、实际吃下、出水后取资源、三格封顶和夜间维持均有两侧独立证据。审阅复核了全部 559 个文件的散列、清单行和动作前掩码，重跑 36 个规则测试。真实链路和项目加载器的全量验收见[联合验收日志](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/evidence/agent3/phase0/validation.log)。

- **开工门槛。** 冻结 [Phase 0 联合交付](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/handoff/phase0_delivery.md) 的合同状态仍为 `blocked`。2 号只需对 `ae1911ddc8b14e4c5551777c4812644acf266bb7` 的词表、可标注事件及教师专用证据边界给出反向签收。把签收链接、版本和结论登记在 `handoff/agent3_phase1.md`；遇到实体问题记录差异。3 号可并行准备接口、读取器和静态测试，签收完成且关键路径测试通过后启动离线训练和真实冻结评测。签收后的 Phase 0 覆盖等级为 `ready_with_gaps`。
- **2 号配合。** 除签收外，只复核 3 号提出的具体标签或回放疑点。若能用现有真实回放补齐承诺上线的条件，给出原区间、标注与分组，在独立版本中提交；由项目协调人批准后纳入新包。冻结 `phase0_v1` 及散列继续作为可复现基线。
- **1 号与 4 号。** 1 号核验候选的课程入口形态并继续负责正式评分与打包。4 号接收版本、预算和兼容性说明。技能条件模型使用自己的加载器，既有 DAPG 的 `--init` 接受原 `ActorCritic` 检查点，条件化初始化的衔接另行安排。

## 2. 工作目录、输入及改动范围

从 `integration/phase0@2f82e0ed8ff485ff19081d4973f09d4f7074b762` 在独立 checkout 创建 `agent3/phase1-skill-bc`。路径与命令均从该 repo 根解析。执行前保存 `git rev-parse HEAD`、`git status --short --branch`、`git worktree list` 与 Python/PyTorch/NumPy 版本；保留原始换行以核验文件散列。实现和基线验证使用各自的 checkout 或同快照的可核验副本。

| 输入 | 路径与固定值 |
| --- | --- |
| 接口 | [Phase 0 共享接口 v1](../phase-0/contract.md)，词表 9 个技能、35 个合法技能/阶段组合。 |
| 数据 | [`runs/demo/phase0_v1/`](https://github.com/Misttyi/Minecraft_Agent/tree/2f82e0ed8ff485ff19081d4973f09d4f7074b762/runs/demo/phase0_v1)，含 `train.txt`、`validation.txt`、`trajectories.jsonl`、`windows.jsonl`、`annotations.jsonl`。包 SHA-256 `21a71dcd484bdae933e0d4a5372f35ab6a0625044700bca8149a69ef45359089`。 |
| 规则 | [`runs/bc/phase0_manager/reference.py`](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/runs/bc/phase0_manager/reference.py)、[`config.json`](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/runs/bc/phase0_manager/config.json)、[`cases.jsonl`](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/runs/bc/phase0_manager/cases.jsonl)，规则提交 `ae1911d`。 |
| 冻结对照 | [`1753e849:runs/bc/route3_fresh/bc.pt`](https://github.com/Misttyi/Minecraft_Agent/blob/1753e849406dee2c1184d347b387875cb6ec98be/runs/bc/route3_fresh/bc.pt)，SHA-256 `88cc9b17e10f88d98c2ca33dc3d8c27db64fa979718ea3d28bf6e794fcd21ccc`。从该提交按原字节提取到新目录的 `inputs/bc0.pt`，由既有 `mc_rl.models.load_checkpoint` 只读。 |
| 工程入口 | [`mc_rl/models.py`](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/mc_rl/models.py) 的 `PovEncoder/to_tensors`、[`mc_rl/agents.py`](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/mc_rl/agents.py) 的 `MacroAgent`、[`mc_rl/features.py`](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/mc_rl/features.py)、[`mc_rl/macros.py`](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/mc_rl/macros.py)。当前集成基线的 `mc_rl.imitation.bc_step` 仍是 TODO，旧 CLI 也没有技能条件加载入口。用本任务的新训练与评测入口，保留课程旧调用。 |

**允许写入** `mc_rl/skill_bc.py`（数据读取、模型与检查点）、`mc_rl/survival_manager.py`（从参考实现移植和修正的规则）、`mc_rl/skill_agent.py`（宏动作边界适配）、`scripts/phase1_skill_bc.py`、`runs/bc/phase1_skill_bc/` 与 `handoff/agent3_phase1.md`。允许在新模块复用现有类和函数。测试放在新运行目录的 `tests/`。`survive_day/`、`mc_rl/tasks.py`、现有观测与宏动作、教师、公共 CLI、`submission.py`、历史数据与权重均只读。变更共享接口、扩大采集或执行预算、安装依赖、下载客户端或模型，由协调人先确认。

## 3. 启动检查与线上支持范围

1. 在冻结 Phase 0 checkout 运行以下检查。包清单覆盖 `mc_rl/` 的文件集，加入 Phase 1 模块后的 checkout 用新读取器核验读入成员的原散列；原整包复验继续在冻结 checkout 执行。

   ```bash
   python -B -m evidence.agent2.phase0.manifest
   python -B -m evidence.agent2.phase0.verify --root runs/demo/phase0_v1
   python -B -m evidence.agent3.phase0.audit_joint
   python -B -m unittest discover -s runs/bc/phase0_manager -p 'test_*.py' -v
   ```

2. 用新入口写 `support.csv`。按拆分、任务、技能/阶段、预定运行条件（至少白天/黄昏、受伤、空气、饱食、持有资源、配方前掩码）记录样本数、动作数、窗口与独立世界数。将规则实读的输入和规则回退写入 `dispatch.json`。在保留原观测任务 one-hot 的前提下对照运行任务，不能把 `hunt/eat` 原数据重写为 `survive_day` 来增加覆盖。条件标签和支持表的稳定顺序都写入冻结元数据。
3. 执行以下默认路由。**模型调用前**由测试断言路由支持表中的条件，至少两侧均有可定位样本；此外以实际触发切片验证。达不到时采用表中的控制路径，单列范围与失败。

| 风险 | Phase 1 必做处置 |
| --- | --- |
| 七个阶段在训练和验证均为零 | `navigation/avoid`、`navigation/reacquire`、`gathering/locate` 交给有界搜索/绕行；需木材时用可验证的 `navigation/search`，可在 `harvest` 支持条件内做短探查。若无可信目标读数，记录为探查，保持发现状态未知。`recovery/reorient` 用掩码合法的有限抬视角、转向或换站位动作。`survival/plan_dusk`、`survival/resume_day` 是控制层转移，在同一决策内更新计划/记忆并选下游动作，无额外环境步。`combat/assess` 和显式视觉迎击关闭，遇已知危险或生命信号采用撤离/庇护。`decide` 每个宏动作边界只结算一次。 |
| 搜猎的训练分布与全天触发错位 | `hunting/find` 训练 148 行和验证 17 行全部 food=20，训练来自 `hunt`，验证来自 `hunt/eat`，`survive_day` 两侧均零。原规则在 food≤15、缺肉时进此阶段。默认关闭全天低饱食的搜猎头，走限时探索与安全切换；记录缺肉与触发机会。离线照常报告有标签条件的指标。阈值调整或放开搜猎须有对应任务、前态与世界的证据并在验证协议冻结前确认。找回同一猎物、主动命中等仍只在有真实证据且有线上可用判据时启用。 |
| 进食稀疏、欠配准 | `food/consume` 只有 7 训练、3 验证动作。训练仅 1 个前态 food≤15，验证均为 19，食物≤5 无对应样本；满饱食 `food/prepare` 在独立 `eat` 任务占 1,736 / 910 行。保留这些行做离线指标。运行时满饱食继续其他任务，用标准库存、主手与 mask 实现合法 `equip_meat`/`eat` 的有界安全兜底，按肉量减少且 food 上升确认实际进食，单独计入控制层贡献。 |
| 真离水、顶格、黑暗和夜间安全 | 3972 的回放在 16 刻满空气、96 刻才证实干岸；3142 在未封顶时已有天空不可见。未知视觉项保持 `null`，空气回升只证明呼吸恢复，扣材料和遮蔽只形成封顶代理。通过有限超时退出。未获得可信图像证据的 `roof_verified`、`dry_confirmed`、`enemy_hit` 不计成功。`hold_night` 和 `shelter/verify` 的长等待单独测量，不能抬高其他技能分数。 |
| 配方与技能边界 | 对每次合法配方记录：未进入对应技能（Manager）、进入却未选预期动作（BC）、动作已发但材料/产物无变化（环境或动作执行）。在放台失败后允许有限换位置再试；缺料时采集、料齐再返台。三格未封与封顶失败分开。历史证据见[合成与封顶诊断](https://github.com/Misttyi/Minecraft_Agent/blob/a14b0bf/runs/bc/route3_zero_budget/demo_gaps.md)。 |

## 4. 实施顺序与接口

1. **读入与最小复现。** 新读取器以清单顺序打开四键 NPZ，用 `(path,row)` 连接标注并核对 `step=start+row`、原散列和前掩码。数组契约为 `uint8[N,64,64,3]`、`float32[N,61]`、`bool[N,33]`、`int64[N]`。准备条件 ID `int64[N]`，校验每个技能与阶段配对在词表内。禁止将 `progress/success/failure`、回放特权字段、原因码、种子或事后结果送入策略；这些字段可用于可追溯的统计。`load_demos` 用作兼容性对照，训练读取器独立连接标注。
2. **实现有条件模型和匹配对照。** 重用 `PovEncoder` 的 uint8→浮点图像预处理与 61 维状态 MLP。拼接技能 embedding（默认 8 维）及全局技能/阶段对 embedding（默认 16 维），融合后输出 33 个 logits，非法动作在交叉熵和推理前屏蔽。前向接口接受 `obs, skill_idx, phase_idx`；`obs` 三键仍走现有标准观测预处理。非法配对、未知 ID、全假或错形掩码明确报错。无条件消融用相同模型宽度，把条件通道置零，其他超参、初始化种子、抽样序列和配置相同。两者均随机初始化。只用训练侧按阶段、世界、轨迹分配抽样，限制长等待片段权重；用同一个已冻结采样定义和无放回的全验证报告，分开列自然频率、逐阶段支持、稀有动作及世界分母。记录有放回抽样的重采次数和有效独立世界。
3. **运行时接线。** 将 Phase 0 决策逻辑移植进新模块，通过 `MacroAgent` 子类在底层队列清空时从 `snapshot`、`EpisodeMemory`、当前 `obs.mask` 和实际上一宏动作构造 `context`。用 Python `bool` 规范化观测中有定义的 `alive/sky/table_near` 等标志（Phase 0 用 `is True/False`）；确实未知保留 `None`。只在真实选择边界调用一次，单局使用一种游戏刻时钟，状态结算只消费已执行动作。明确记录规则请求、实际阶段、策略或控制动作和触发原因，防止控制路由把没执行的提案当作已执行结果。每次 reset 清除队列和 Manager 记忆；已有环境复用时显式 reset，用现有 `expand` 和 `MacroAgent._emit` 语义支持 repeat=1 与 8。终止可结算最后动作且无后继动作。暴露 `make_agent(checkpoint_path, device="cpu")`，返回 `agent(observation, env)`；不修改课程正式提交文件。校验两款新模型与历史 `bc0` 在相同标准观测入口均可加载。
4. **固定训练，先离线验收。** 默认 CPU、seed=3303、Adam、lr=3e-4、batch=128、10 epochs，每轮两组用同一确定性抽样序列各抽 13,514 行，尾批照常更新；最大 1,060 次更新/组，冒烟共最多 8 次更新。记录读取器、采样方式、阶段条件和明确的整体验收指标。离线固定轮次末检查点；验证按真实 `(skill, phase)` 条件、固定验证行一次遍历，单独报告按部署路由的可达性、动作和成对差异。验证日志不足的情况放入报告，指标不能由数据重采或重复挑时点抬高。
5. **短局与配对冻结。** 先在无训练 mock 证明队列和各适配，再运行真实协议。用现有无特权 `make_env(..., action_repeat=1, strip_reward=True)` 和独立评测 harness，按 `info["survival_steps"]` 截止。候选与消融使用同一 Manager 和路由；`bc0` 走原 `PolicyAgent` 贪心。开发计划先锁三组 `(种子,条件,截止游戏刻)`，建议 `61410/survive_day/13500`、`61411/survive_day/9000`、`61412/eat/7200`，每组走三策略，共 9 局。锁定数据、检查点、Manager 配置、扣账和指标后，建议 `61420–61422` 独立全天种子对跑 `bc0` 与条件 BC+Manager，共 6 局。候选种子须预先与正式、训练、验证、历史开发/冻结及其他阶段保留种子查重，首次开局前固定。种子相同的配对同设置、自然出生、空背包，保留实际出生点和随机差异。无触发机会记分母 0。用 POV、标准库存/生命/时间和回放记录成果；纯代理与不确定事件单列。留出结果进入报告，后续任何调整重新锁协议，原留出继续保留。

## 5. 预算、可执行验收及停止条件

- 学生**计费训练交互 0 决策 / 0 局**，训练只读示范，全部更新总上限 **2,128 次**。冻结模型评测、无更新 mock 测试分别记账。现有可用环境与团队已有数据和模型用于本阶段，新增付费、教师补采、下载和依赖安装额度均为 0。真实冻结建议上限 **16 次启动尝试、30,000 次宏决策、6 小时墙钟时间、单实例**，先到即停，失败启动和重试纳入；启动前登记上限，动作发出前预扣，权重和配置在每次比较前后核对散列。额外用量或变更协议由协调人确认。
- 冻结模型的离线指标包括总体 NLL / top-1，训练支持阶段的宏平均 top-1，按稀有动作、按世界及按实际参与任务拆分。报每项命中/机会，并覆盖原木入包、制板/棍/台、实际放台、返台制具、实质进食、缺氧恢复、三格与封顶。在相同验证集上，条件对照的部署支持阶段宏平均 top-1 至少与无条件对照持平，且至少一个核心动作切片有净新增命中，才可宣称条件带来离线收益。所有结论保留样本极少的分母，低于门槛保留验证结果和原因。
- **硬性通过条件**为两份数据切分及连接全量通过、零非法动作、零特权信号进模型、所有可请求阶段有显式路由、所有样例可复现、权重前后 SHA 一致。mock/静态须通过重复 reset、单边界、repeat=1/8、低地非水、空气满仍未知、食物稀疏兜底、零样本阶段不调用模型、掩码边界、失败重试、缺料返台、合成与黄昏抢占。按冻结日志统计 Manager/BC/环境三类错误。
- **晋级为 Phase 2 起点**须通过硬性检查和离线条件收益门槛，并在至少两个真实独立世界合计确认两项不同的技能链，其中至少一项是实际制作并放台或实际封顶。比较 `bc0` 的配对留出，要求全天达标数不下降，存活中位数至少为 `bc0` 的 90%，且早期首木（6,000 刻）达成世界数不下降。核心指标报实际成功数和分母，全天按 `survival_steps >= 23800`。只有被实际触发、可区分低层执行失败的技能可列为将来定向 DAgger 候选。若缺签收、依赖、额度、核心链证据或有限样本无法通过晋级门槛，标记相应检查 `blocked` 或候选 `no_promotion`，保留可测候选及复现路径。
- **失败上下文**须保留 `episode_id,seed,task,macro_step,tick_before,tick_after,clock,requested_skill,requested_phase,executed_skill,executed_phase,action_id,action_source,reason,progress,success,failure`、合法掩码、标准观测引用和回放窗口。只将可观测结果标真/假，事后特权与未来帧仍只作诊断。标明是没选对任务、任务内动作失败、环境无响应还是未观察到证据，不执行 Phase 2 采样或参数更新。

## 6. 保存位置与验收命令

以下为本任务应提供的 CLI，`--run` 缺省指向 `runs/bc/phase1_skill_bc`。真实命令使用已配置的 Linux/WSL2 环境和 `xvfb-run`。

```bash
python -B scripts/phase1_skill_bc.py preflight --data runs/demo/phase0_v1
python -B -m unittest discover -s runs/bc/phase1_skill_bc/tests -p 'test_*.py' -v
python -B scripts/phase1_skill_bc.py train --variant conditional
python -B scripts/phase1_skill_bc.py train --variant unconditioned
python -B scripts/phase1_skill_bc.py compare-offline
python -B scripts/phase1_skill_bc.py eval --env mock --split smoke
xvfb-run -a python -B scripts/phase1_skill_bc.py eval --env minerl --split development
python -B scripts/phase1_skill_bc.py lock
xvfb-run -a python -B scripts/phase1_skill_bc.py eval --env minerl --split holdout
```

| 路径 | 必交内容 |
| --- | --- |
| `runs/bc/phase1_skill_bc/` | `config.json`、`dispatch.json`、`support.csv`、`protocol.json`、`lock.json`、`preflight.log`、`tests/` 与 `tests.log`；精确加入应版本化的 JSON 文件。 |
| `runs/bc/phase1_skill_bc/{conditional,unconditioned}/` | `bc.pt`、`train.jsonl`、`offline_metrics.json`；检查点记录 schema、词表和映射、权重格式、数据/配置散列以及训练次数，交付 `compare_offline.json`。 |
| `runs/bc/phase1_skill_bc/eval/` | `smoke/`、`development/`、`holdout/` 的逐局结果、宏边界 trace、回放索引及 `eval/budget.jsonl`。大回放可用团队既有存储，加可访问位置和 SHA-256。 |
| `handoff/agent3_phase1.md` | 给协调人、1 号、4 号的报告，汇总基线和签收版本、复验命令和退出码、候选与消融成绩、动作来源、预算、晋级状态及阶段限制。列后续可复核的低层失败窗口。 |
