# Phase 2 · 定向 DAgger · 3 号执行任务书

## 1. 目标与交付决定

执行人是原 Phase 1 的 3 号 Agent。固定 **CBC1.1 + M1.2**，完成一轮 `round_01`，优先改善学生在真实世界中的木材定位、接近和拾取。用同一 M1.2 在独立世界成对验收，达到第 8 节门槛才推荐 **DAgger1.0 + M1.2**。数据或评测证据不足时，交付实现、已验证证据和停止原因，当前组合继续使用 CBC1.1 + M1.2。

本轮由 3 号在学生访问的状态上调用现有专家，完成有限真机采样、一次微调及一次成对评测。Phase 0 保持封存，2 号无新增任务。BC0、Unconditioned BC、Manager Only、DAPG、独立视觉识别器、第二轮采样或训练均在本任务范围之外。

## 2. 工作树、冻结输入与改动边界

从已核验的联合交付提交 `c90ae947f3d24f8e6b641338e8f6456f1fa072a2` 创建独立分支 `agent3/phase2-dagger`。`docs/agent-task-plans` 只存放任务安排。首次在 Windows 现有仓库执行。若执行分支已创建，检查起始提交、工作树和运行账后续接。

~~~powershell
git fetch origin phase1-2/joint-eval agent2/phase0-v2-supplement
git worktree list
git worktree add -b agent3/phase2-dagger "$env:USERPROFILE/.codex/worktrees/phase2-dagger/Minecraft_Agent" c90ae947f3d24f8e6b641338e8f6456f1fa072a2
Set-Location "$env:USERPROFILE/.codex/worktrees/phase2-dagger/Minecraft_Agent"
git rev-parse HEAD
git status --short --branch
~~~

| 只读输入 | 固定版本或核验方式 |
| --- | --- |
| CBC1.1 | `runs/bc/phase1_1_bc/conditional/bc.pt`，SHA-256 `0f19ffd6f94b7934ae78c51531cacb10844158184dc48b57d221051af6ee53b6`。从该文件严格加载 `ConditionalBC` 与条件字典。 |
| M1.2 | 交付提交 `aa73eabfb927416712356f8be0e42630f6b9de4d`，分支 `phase1-2/manager-fix`。`runs/bc/phase1_2_manager/lock.json` SHA-256 `c5e1354149437148f9025f3a84bc3eb092311b47e4f7d27028a0f89e9c2c9843`。按锁逐文件校验，含 `mc_rl/survival_manager.py`、`mc_rl/skill_agent.py` 及路由。 |
| 条件与 dispatch | `runs/bc/phase1_1_bc/{condition_map,dispatch}.json`，按 M1.2 锁及 `scripts/phase1_2_manager.py` 的 `material()` 校验名称、整数 ID、状态与宏表。训练条件以实际调用 CBC 的 `actual_condition` 为准。 |
| 原始专家数据 | `runs/demo/phase0_v2/`，包 SHA-256 `5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e`。用 `mc_rl.skill_bc.FrozenData` 核对 `package_manifest.json`、`train.txt`、`validation.txt` 及切片。沿用 Phase 1.1 B 的训练条件映射与冻结验证读法，禁止覆盖或重切包。 |
| 真机证据 | `handoff/phase1_2_joint_eval.md`、`runs/bc/phase1_2_joint_eval/eval/minerl/` 的 `summary.json`、`budget.json`、各局 `*.macros.jsonl.gz`、`*.observations.jsonl.gz`、`*.pov.npz`、`*.steps.jsonl.gz`。配合 `handoff/phase1_1_bc.md` 和 `runs/bc/phase1_1_bc/manager_feedback.md` 复核旧诊断。 |
| 教师候选 | `agent2/phase0-v2-supplement@1f39de9b8449d0ad011ceedf4ce53141da6719c0` 的 `evidence/agent2/phase0_v2_supplement/controller.py`。在 preflight 登记 blob 与文件 SHA-256。教师文件仅挂载到采集器，部署包和评测进程不加载。 |

允许新增或修改 `scripts/phase2_dagger.py`、`mc_rl/phase2_dagger/` 内文件、`runs/bc/phase2_dagger/` 内文件及 `handoff/phase2_dagger.md`。采集器可以使用局部适配器或派生类。原 Manager、`SkillAgent`、`macros.py`、`features.py`、旧任务脚本、旧模型、旧数据、课程入口和历史总账均只读。可以决定日志分片方式和从已排除名单之外选种子。变更合同、追加预算、安装新依赖、下载环境或权重、修改专家行为需先报负责人。

## 3. 从联合评测确定采集范围

联合真机三局均取得原木，两局取得木剑，一局实际封顶，两局活到 23,800 刻。`91031537`、`91031551`、`91031611` 的首木时间分别为 8,536、1,920、448 刻。Phase 1.1 B 冻结验证中，粗采集接近为 17/134、拾取为 3/155、收割为 314/388。把木材接近和拾取作为主目标，并保留有效挥砍和生产链。

| 优先顺序 | 已有证据与执行要求 |
| --- | --- |
| 主目标：`goal:gathering` | 采公开 POV 可辨识的树干或掉落物前态，覆盖空挥前该转向或抬视角、接近可见树干、丢失后重新定位、接近并拾取。进展用前后 POV 的目标对准或接近、可归因的方块移除、原木实际入包证明。单独的挥砍、向前位移或隐藏网格原木记录不足以认定成功。 |
| 可选：`combat/retreat` | `91031611` 于 17,697 刻死亡。原始宏记录有 15 个 `source=bc` 且 `actual_condition=combat/retreat` 的 `forward_jump`。查前后 POV、伤害、地形和气量。前视及公开状态缺有效威胁或脱困线索、危险抢占、教师向敌方靠近或纠正无进展时，仅记录缺口。 |
| 可选：导航、恢复、庇护选址 | `91031537` 的井深超限发生于 11,688 刻。13,008 刻后的重复 `shelter_site_rule` 宏为 `source=controller`，该窗口不进入训练。前段若存在 `actual_condition=goal:shelter` 的选址错误，或真实 BC 导航、脱困连续无进展，逐条验证后可入选。挖井、封顶、规则退场及冷却问题交给 Manager 诊断。 |
| 可选：跨技能误动作 | `91031551` 在 1,024–1,072 刻有 `goal:navigation` 下的 `place_table`。核对 requested → executed → actual condition、宏索引和两层 mask，再用冻结合同判定是合法但偏离目标的 BC 选择，还是合同问题。只有前者且有可验证替代动作时进入训练。 |

用历史失败窗口定位触发器、做离线回归及说明归因。联合脚本在 BC 调用时已缓存实际 67 维向量和有效 mask，`RecordedAgent` 把它们和实际条件写进 observation 记录，POV 以边界索引关联。原生 `SkillAgent.boundaries` 没有完整向量，档案也没有可供同态查询的引擎状态和连续教师状态。默认从新世界进行同态现场查询；离线回放若要声称复现了查询前态，须核验引擎状态、前态张量、条件、两层 mask、公开历史及专家所需上下文都一致。联合评测种子始终留出，精确复现也只用于诊断。

## 4. 同一前态的采集、执行和准入合同

实现独立采集入口，使用 `make_privileged_env(world_seed, action_repeat=1, strip_reward=True, resolution=(64,64))`。同一环境前态分发给两方。学生包装器只透传课程公开字段，并提供与冻结 `SkillAgent` 相同的公开 env 属性。教师 sidecar 单独调用 `mc_rl.privileged.extract(raw)`。网格、实体、射线、全物体坐标及其派生教师信号禁止进入学生向量、mask、条件、Manager、部署入口或聚合 NPZ。真实评测使用非特权正式环境。

1. **先确定学生动作。** 参考 `scripts/phase1_2_joint_eval.py::load_joint_agent` 和 `scripts/phase1_1_bc.py::RecordedAgent`，在实际 CBC 选宏后、`pending`、宏计数和展开队列写入之前捕获前态。纯学生与影子模式应复现冻结 greedy 路由。只在宏边界尝试纠错，保留 M1.2 危险抢占、预算门控和规则优先级。禁止重复调用学生、先执行学生首刻再询问，或在环境层私自替换原生键指令。
2. **同态查询专家。** 原控制器 `Expert.act(state, priv, mem, tracker)` 返回宏；`SupplementTeacher.act` 带内部状态和阶段意图。记录实际调用方法、技能和用途。教师使用单独的 `EpisodeMemory` / `TaskTracker`，按实际执行历史更新并记录重置方式；隔离影子查询的副作用。优先核对 `chop_toward` 和与目标一致的现有导航原语。默认 `act(survive_day)` 会自行调度；`SupplementTeacher` 的遇敌行为会使用隐藏敌位并可能先转向敌人；`privileged.py` 的 `nearest_drop` 目前只归纳肉类掉落。教师无法为木材拾取或撤退给出可靠、可公开解释且在当前意图下合法的动作时，记录缺口。现有原语要先实际核验才能用。
3. **有界执行。** 仅在 BC 实际提供合法动作、专家宏不同、两层 mask 都允许、局部目标一致、公开证据充分且无抢占时，在原宏选择点执行**一个**专家宏。用原 `expand` 和动作队列，`pending`、后续状态机、动作日志都反映已执行动作。之后立即还给冻结学生，下次干预须与本次相隔至少 8 个 BC 选宏且证据窗口不重叠。首次干预前前缀标 `student_only`，其后标 `mixed` 并保留上次干预 ID。混合轨迹的查询前态仍须由学生实际抵达，不收专家执行中的中间帧和连续示范。只查未执行、抢占或截断留作诊断。
4. **验证结果。** 保存宏后态和最多 160 刻的公开证据窗口，期间不插入下一次干预。目标切换、终止或安全抢占时如实结算。接近或对准需连续 POV 与位移朝向支持，拾取需原木库存增加与窗口衔接，撤退需公开可解释的离险路径、脱障位移及窗口存活且无持续伤害，恢复需实际脱困或空气恢复。仅在纠正宏对目标进展有可观察贡献时标成功。要有前缀中的已发生失败或当前画面可审阅的明确动作错误；一条同态纠错只证明已执行动作在该前态有进展。
5. **筛选和去重。** 只有 `eligibility=eligible`、实际执行专家宏、结果明确且当前模型输入（单帧 POV + vec + mask + condition）足以学习的行才准入。公开历史可以用来判断错误和进展，若专家决策必须依赖模型未接收的历史，该行留诊断。重复 ID、同状态近邻、同一次入包事件只保留一条可证实的纠正。失配原因用 `manager`、`mask`、`condition`、`environment`、`expert_unsupported`、`public_evidence_missing` 或 `outcome_unverified` 登记和计数。

### 采集记录与训练分片

| 层 | 必填字段与类型 |
| --- | --- |
| 定位 | `row_id` 字符串，由冻结采集配置、`world_id`、`episode_id`、`step` 稳定生成；`world_id`、`episode_id` 为字符串，`seed`、`step`、`tick_before`、`tick_after` 为非负整数。另存前后公开观察索引及前态 SHA-256。 |
| 模型输入 | `pov:uint8[64,64,3]`、`vec:float32[67]`（全有限）、`course_mask:bool[33]`、`effective_mask:bool[33]`，后者为前者子集且对应实际推理。原始任务 one-hot 保持 `survive_day`。记录 `requested_skill`、`requested_phase`、`executed_skill`、`executed_phase` 及 `actual_condition`（冻结字典的字符串或规则行的 `null`）。 |
| 动作及来源 | `student_action`、`expert_action`、`executed_action` 为宏索引 `0..32` 或未产生时 `null`。另存 `bc_called:bool`、`action_source`（冻结运行时原值）、`executed_source`（相同或 `expert`）、`rollin`、`last_intervention_id`、`label_basis`（方法、公开证据索引）、`eligibility`（`eligible/diagnostic/unresolved`）与拒绝理由。 |
| 结果与版本 | `progress` 含指标名、值、证据索引和时间边界；`success:bool`、`failure_reason:str/null`、终止/抢占原因。记录 `checkpoint_sha256`、`manager_commit`、`manager_lock_sha256`、`phase0_package_sha256`、`config_sha256`、`teacher_sha256`、采集代码提交与环境版本。 |
| 聚合输入 | NPZ 键 `pov,vec,mask,labels,conditions`。`mask` 是 effective mask，`labels` 为专家宏索引，`conditions` 为冻结条件 ID，后两者使用 `int64[N]`。清单用 `source_path,source_row,row_id,world_id,skill,phase,actual_condition` 连接事件记录。 |

## 5. 预算、运行环境与继续条件

使用既有本机 Docker Desktop 容器 `minecraft-agent3-route3-runtime`。联合评测环境记录 MineRL `0.4.4+local.1`、Python `3.8.20`、Java 8，详见 `runs/bc/phase1_2_joint_eval/environment_check.json`。执行 checkout 在容器目录 `/phase2-dagger` 单独挂载或复制代码/输入，冻结输入只读，运行目录回传宿主机。记录实际 image ID、解释器、运行版本、world generator、Xvfb 与命令；每次只能一个实例。共享及课程总账对账完成前只做离线准备。

- 读取原仓库 `runs/dagger/route3_fresh/{budget.sqlite,smoke/budget.sqlite}`、历史 worktree `Minecraft_Agent_agent3_dagger01/runs/dagger/route3_dagger0_1/training/budget.sqlite`，以及其他 Phase 的交付和预算 JSON。读 SQLite 用只读方式，按 run ID、SHA 和种子去重，特别是跨 worktree 复制的 SQLite。工作区在编制时核见旧 `route3_fresh` 为 2,101 条动作记录/9 局，`route3_dagger0_1` 为 4,298 条动作记录/11 局；两者属于历史证据，需结合所选路线和记录语义归账，不直接据此推算余额。smoke 单列并查真实环境模式。
- 保留已用累计与历史路线，按采用路线端到端计算训练预算（100,000 次决策或 100 局，先到即停）。Phase 1.2 联合评测为 3 局、65,297 刻、6,460 宏、0 次在线训练决策。三次 Xvfb 前失败启动保留为零交互启动。新采集为策略训练用途，**每个普通学生、规则或专家实际执行的宏都计一次**，专家查询单列，专家替换宏不双计。另记真实启动、引擎刻、BC 调用、专家干预、离线更新、冻结评测。冻结评测有独立额度。共享余额、历史路径归属、运行配额或环境尚未确认时禁止启动真机。
- 下表是本任务的**技术上限**，不提供新增授权。实跑取技术上限与现有明确授权余额的较小值。启动及宏先在新账预扣再调用环境，逐次结算实际刻数，记录失败和待决预扣；续跑累计原上限，并在命令入口检查阶段锁、余额、已用计数及单实例锁。没有足够成对预算时先交已有离线结果。

| 用途 | 硬上限 |
| --- | --- |
| 定向训练采集 | 最多 4 个新世界/4 次启动，先 2 局再按有效纠错或明确缺口决定是否使用剩余上限。每局 23,800 刻且最多 3,000 宏，总计 ≤95,200 刻、≤12,000 宏、≤4,800 秒；每局最多 16 次、全程最多 64 次执行专家宏。前两局均无法获得有效或可修正的专家支持时停止该目标。 |
| 离线微调 | 1 套配置，最多 3 epoch、96 次 optimizer update、1,800 秒；前向/导出和测试不动真机。 |
| 冻结配对评测 | 预选 4 个种子，基线和候选各 1 次，≤8 次真实启动、≤190,400 刻、≤24,000 宏、≤7,200 秒。每臂每世界 ≤23,800 刻且 ≤3,000 宏。额度不足以覆盖至少 3 完整配对时不开始评测；失败启动也占本阶段启动额度，按锁定名单继续，禁止补种子。 |

采集与评测种子在第一局前写入 `locks/seed_roster.json` 并冻结。可从 `91032001..91032004`（采集）、`91032101..91032104`（评测）开始逐一查重。排除课程 `survive_day/constants.py::EVAL_SEEDS`、Phase 0 全部原始及保留世界、旧 BC/DAgger/DAPG 所用世界、历史训练/开发/评测名单，以及两组相互重叠。照录排除名单的来源和 SHA；预先查不明才可更换，开跑后不替换。

## 6. 实施顺序与可执行入口

下面的 `phase2_dagger.py` 子命令是本任务需交付的入口。每步在独立运行目录以原子方式写出报告，命令遇到前置未达成返回非零并给出停点。Windows 负责 Git 和证据同步，以下命令在已核验容器 checkout 执行。真机两条命令仅在预算锁通过后执行。

~~~bash
cd /phase2-dagger
/venv/bin/python -B scripts/phase2_dagger.py preflight --run runs/bc/phase2_dagger --offline
/venv/bin/python -B -m unittest discover -s runs/bc/phase2_dagger/tests -p 'test_*.py' -v
/venv/bin/python -B -m unittest discover -s runs/bc/phase1_2_manager/tests -p 'test_*.py' -v
/venv/bin/python -B scripts/phase2_dagger.py budget --run runs/bc/phase2_dagger --verify
xvfb-run -a /venv/bin/python -B scripts/phase2_dagger.py collect --run runs/bc/phase2_dagger --round round_01 --env minerl
/venv/bin/python -B scripts/phase2_dagger.py aggregate --run runs/bc/phase2_dagger --round round_01
/venv/bin/python -B scripts/phase2_dagger.py train --run runs/bc/phase2_dagger --round round_01
xvfb-run -a /venv/bin/python -B scripts/phase2_dagger.py eval --run runs/bc/phase2_dagger --round round_01 --env minerl
/venv/bin/python -B scripts/phase2_dagger.py report --run runs/bc/phase2_dagger
~~~

1. **Preflight** 冻结输入 SHA、复核历史切片、建立采集/评测种子协议和专家能力表。运行无 MineRL 的固定前向与路由快照；与冻结版本比对同输入输出，含 67/33 维及实际条件。
2. **实现并测试采集器**。用 mock/固定记录证明包契约、同一前态单次调用、学生路径与专家侧隔离、专家被拒时运行与冻结版本一致；允许纠正时检查实际宏、`pending`、队列、前后 POV/snapshot、课程 mask 和有效 mask，含抢占及终止。对公开输入相同且隐藏网格/实体改动的 fixture，学生条件、logits、mask、纯学生动作均一致。检查错条件、两种非法 mask、缺后态、重复、留出世界和用尽额度全被拒；读回 NPZ 校验逐行与 manifest 一一对应。用模拟 crash/续跑验证启动预扣不回零。Mock 日志隔离于真机与训练清单。
3. **Budget / collect** 对账并锁定，再运行 2 局有效训练世界。逐世界报告触发、查询、干预、确认有效和拒绝数量，依据第 5 节决定是否续跑。超过边界、环境或合同异常立即停相关真机流程，保留当时账本和最后一条一致的记录。
4. **Aggregate / train** 执行第 7 节。显式交付漏标或待确认清单；缺数据用证据定位到条件、动作和前态，优先收敛现有回放及专家可用部分。冻结候选再进入真实评测。
5. **Eval / report** 运行第 8 节。保存逐局证据、结论、未解决问题和 SHA。用 `git diff --name-only c90ae94` 核实允许文件范围，再提交交付分支。

## 7. 聚合、微调与选点

- **开训门槛**：木材主目标至少 16 条去重、已验证且同态的有效纠错，来自 ≥2 个不同训练世界，且每个世界至少 1 条于首次干预前抵达。未达门槛应先复核拒绝原因、教师接口和剩余额度，再给出 `no_train_evidence` 及具体缺口。可选技能只有取得该技能 ≥6 条来自 ≥2 世界的有效行才混入训练，且合计至多占纠错采样的 25%。无机会的狩猎、进食、煤炭、火把留待数据。
- 旧数据只读取被冻结的 train；使用 Phase 1.1 B 的 `FrozenData`、`validation_rows`、原技能分层与原行 cap。新行按条件→世界→前态窗口排序并固定种子打散，同一物理源行每 epoch 最多 2 次，单一世界最多占新样本采样的一半（奇数向上取整），支持不足就减少新行份额。将 DAgger 抽样控制在每轮 **至多 20%**，按实际支持取样；剩余额度回到冻结专家数据，每轮报告实际比例、阶段、世界、动作和每行次数。旧包与验证集保持原样；种子和物理源行双重隔离，不从历史评测抽代表窗口作训练。
- 达到开训门槛后一次性冻结 `locks/train_config.json`。默认 seed=3303，CPU，Adam，学习率 `3e-5`，batch=128，4,096 条/epoch、3 epoch 最多 96 次更新，masked cross-entropy，保持 CBC1.1 的模型结构及条件 ID。由 CBC1.1 加载整个模型并新建 optimizer，不覆盖原权重、不改动作表、不重训架构。存每轮模型、optimizer、随机状态、采样索引、日志和累计更新数。原配置仅在未开训且已记录原因和批准时可调整；恢复同一配置和预算。
- 先重算冻结 CBC1.1 在固定验证集的基准，使用同一 M1.2 路由与验证切片。选点以**粗采集 approach 与 pickup 的等权 macro top‑1**为主，同时报告各自分母、masked loss 和原冻结关键组。保留线为细收割、粗收割、放台、进食和守夜各组最多下降 1 个正确样本；若旧交付已有更严格保留线（细收割 ≥378/388、放台 ≥30/32等）同时满足；若实际分母与交付有差异，先根据冻结输入核对原因，不直接比较不同切片。无非法训练样本，所有前向有限。合格 checkpoint 中取主目标分最高，同分取这两组 masked loss 更低，再同分取更早一轮。目标分无需在离线提前证明实机收益；无人过保留线或达到预算仍不可用时不开展真机候选评测。

## 8. 真实评测、晋级及停止条件

同一组留出种子成对比较 **CBC1.1 + M1.2** 与 **DAgger 候选 + M1.2**。使用课程真机非特权环境、相同 M1.2 锁、条件和两层 mask、POV 64、`detector=None`、`action_repeat=1`、greedy、统一宏预算。每种子两次独立 reset，配对顺序于评测锁中交替固定。每臂记录环境退出码、判定死亡原因、允许的终止理由与实际跑完的刻数，全部结果写入报告。禁止跳过不利世界、用真机中途数据再选 checkpoint 或把 mock 成绩计入。

- **主指标**：同一世界双方都在零原木时出现第一次实际的 `goal:gathering` BC 宏即为一组可比机会。用该宏起算，首次实际入包且 ≤1,200 刻为机会成功。候选单方成功计胜；双方成功时，候选达成延迟至少少 160 刻且降幅 ≥20% 计胜，反向同标准计负，其余计平。未触发和被基础设施截断单列；实际游戏死亡是有效结果，机会已触发但未取得原木计失败。首次原木实际刻数、所有采集机会、接近/拾取证据和重复动作也逐局报告。
- **保留与范围**：≥3 个完整真机配对，主指标 ≥2 个独立世界获胜且负场 < 胜场。候选首木完成、实际放台、木制工具链、实际封顶及全天存活的配对世界计数逐项不得低于基线，且配对存活刻数中位数 ≥基线 90%。宏及掩码契约异常为 0，必须能看到目标技能的 BC 实际调用。封顶要求真实放置和相应遮蔽/消耗证据，不能以 `seal_above` 发出或站在井底代替。撤退和脱困按机会数及公开后态报告，零机会标 `not_observed`。小样本结论限于锁定世界和实际支持技能。
- **结果枚举**：`promote` 表示发布 DAgger1.0 候选；`keep_cbc1_1` 表示训练和评测完成但收益/保留条件未达；`no_train_evidence` 表示专家/同态训练支持不足；`blocked` 表示预算、版本、硬合同或真机完整证据缺失。失败不重开采集、训练、换种子或调整门槛。若机会不足，保存候选作研究产物，保留 CBC1.1 为运行权重。条件和 Manager/环境问题单独向负责人交接复现窗口。

## 9. 交付路径

| 产物 | 位置 |
| --- | --- |
| 入口和实现 | `scripts/phase2_dagger.py`、`mc_rl/phase2_dagger/` |
| 版本、预算及配置 | `runs/bc/phase2_dagger/locks/{inputs,budget,seed_roster,train_config,evaluation}.json`、`budget.sqlite`、`budget_summary.json` |
| 逐局证据与数据 | `runs/bc/phase2_dagger/round_01/collection/`（标准 observations/POV、宏与前后态、查询记录、拒绝和归因）；原始特权证据单独放 `teacher_diagnostics/`。训练切片、聚合清单与 `coverage.json` 在 `round_01/data/`。 |
| 模型及复跑证据 | `runs/bc/phase2_dagger/round_01/conditional/{bc.pt,epoch_*.pt,train.jsonl,offline_metrics.json}`，`round_01/sampling/epoch_*.npy`，`round_01/eval/minerl/{baseline,candidate}/`、`paired_summary.json`。未生成的产物附原因及已生成路径。 |
| 验收与交接 | `runs/bc/phase2_dagger/tests/`、`tests.log`、`SHA256SUMS`、`handoff/phase2_dagger.md`。提交交接、配置、代码、测试、运行账与可审阅清单；体积超限的分片/权重逐项登记已获准的实际存储位置、字节数、SHA 和复验命令。 |

交接按执行分支和提交、基线核验、行准入与拒绝计数、预算分项、同种子成绩、是否晋级、未解决问题给出可点验证的路径。准确复用已存档的失败证据，无需为写报告再开游戏。

[Phase 1.2 联合交付](https://github.com/Misttyi/Minecraft_Agent/blob/c90ae947f3d24f8e6b641338e8f6456f1fa072a2/handoff/phase1_2_joint_eval.md) · [Phase 1.1 B 训练与失败归因](https://github.com/Misttyi/Minecraft_Agent/blob/c90ae947f3d24f8e6b641338e8f6456f1fa072a2/handoff/phase1_1_bc.md) · [2 号专家代码](https://github.com/Misttyi/Minecraft_Agent/blob/1f39de9/evidence/agent2/phase0_v2_supplement/controller.py) · [课程规格](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/Homework2-Minecraft.md)
