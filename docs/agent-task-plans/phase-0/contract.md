# Phase 0 共享接口 v1

2 号用本定义标注真实示范，3 号用同一词表设计 Manager 和 BC 条件。数据和规则报告都写 `schema_version = "phase0.v1"`。本文定义项目接口；课程口径见[作业](../../../大作业2-Minecraft.md)。

## 1. 固定的技能与阶段

ID 是区分大小写的字符串。表内阶段合法且只属于所在技能。编号和 embedding 由后续 BC 实现从已冻结词表建立。课程任务 `task` 仍用 `mc_rl.tasks.TASK_INDEX` 的原名称，保存实际采集任务，一局可连续包含多项技能。

| `skill_id` | 合法 `phase_id` | 主要进展与成功证据 |
| --- | --- | --- |
| `navigation` | `search`, `approach`, `avoid`, `reacquire` | POV 中目标出现、重新入画或保持锁定并接近；绕障后沿可通行方向实际移动。课程探索里程碑另列。 |
| `gathering` | `locate`, `harvest`, `pickup` | 找到目标资源、开始有效开采、实际入包。结束条件为取得本次请求资源；原木、圆石、煤可区分记录。 |
| `hunting` | `find`, `track`, `approach`, `strike`, `pickup` | 追踪或追丢后的主动找回、接近、可核验命中、实际肉量增加。攻击动作本身只是尝试。 |
| `food` | `prepare`, `equip`, `consume` | 有肉时准备到可进食（包含持肉满饱食等待）；手持肉；一次 `eat` 后肉量减少且 food 增加。打猎入包发生在 `hunting`，收集与烹制分别归相应技能。 |
| `combat` | `assess`, `engage`, `retreat` | 辨认威胁后迎击或拉开距离。有效命中或击杀需独立证据。撤退成功需观察到脱离接触并在后续决策没有继续掉血。 |
| `crafting` | `process_materials`, `make_table`, `place_table`, `return_table`, `make_tools`, `make_supplies` | 物品实际入包，放台由库存减少和回放证实，返台后进入可制具范围，火把/熟肉等实际制成。缺料回采阶段切 `gathering`，回到原台时标 `return_table`。 |
| `shelter` | `site`, `dig`, `seal`, `verify` | 换到可开挖位置、从井口相对深度增加、封顶物料扣减且顶格被盖、连续维持遮蔽。三格开挖与实际封顶必须分别确认。 |
| `recovery` | `leave_water`, `restore_air`, `unstick`, `reorient` | 真实回干地、空气回升、从连续受阻恢复有方向的位移、恢复有效视角或方向并继续任务。空气回满是呼吸恢复的证据，离水需脚部/脚下或可复核画面。主动找回猎物归 `hunting/track`。 |
| `survival` | `plan_dusk`, `hold_night`, `resume_day` | 临黄昏停止低优先事项并进入备庇护；遮蔽中安全度过一段夜间；天亮后恢复活动。日出后终止回合缺少 `resume_day` 数据时记录缺口。 |

同一动作行只给一个主技能与阶段，依据动作发出时正在推进的子目标。优先标直接的恢复或高优先动作。例如出水后首次砍树回到 `gathering/harvest`，挖坑与封顶用 `shelter`，不动等待天亮用 `survival/hold_night`。次级现象写证据；意图无法定位时在覆盖表记未确认，涉及该行的训练窗须重新裁切。

## 2. 观测与动作合同

| 逻辑字段 | 类型、来源和合法值 |
| --- | --- |
| `obs.pov` | `uint8[64,64,3]`，HWC RGB，`features.pov_array` |
| `obs.vec` | `float32[61]`，元素有限，来自 `features.vectorize`，维度用 `vector_size()` 核对。保留原采集课程任务 one-hot；技能条件作为独立字段。 |
| `obs.mask` | `bool[33]`，来自 `macros.action_mask`，长度用 `NUM_MACROS` 核对。 |
| `expert_action` | JSON 整数、NPZ 中 `int64`，`0 <= id < NUM_MACROS`，必须满足动作前 `obs.mask[id]` 为真，映射使用 `MACROS`/`MACRO_INDEX`。 |

落盘兼容现有四键 NPZ，批量形状为 `pov[N,64,64,3]`、`vec[N,61]`、`mask[N,33]`、`labels[N]`。`labels[row]` 就是 `expert_action`。读取用 `allow_pickle=False`。旧 `load_demos` 有补零兼容分支，但本数据包仅接收可追溯成当前布局的原行。历史宽度或映射不符的源先隔离并说明。文件中的课程任务索引应能用 `task_of_vectors` 解码成对应任务。`load_demos` 是本阶段兼容检查入口；它只读取四键，技能标注由旁路索引按行连接。现有 `load_fresh_demos` 针对其旧 manifest 和路径约束，保留原调用。

线上 Manager 在宏动作边界读标准观测及自有记忆。复用 `MacroAgent` → `EpisodeMemory`/`snapshot`、`pov_array`、`vectorize`、`action_mask` 这条路径。可用生命、食物、空气、亮度、天空、位置、朝向、库存、主手、自身上一宏动作、伤害/位移历史，以及从自己行为推导的工作台/封顶/时钟。`air < 300` 是缺氧线索。目标可见性、脚部是否在水、敌对实体和封顶确认若无法从标准输入判定，在线保持未知并回退到可观察的信号。老师的网格、实体 ID/血量、射线、内部搜索状态和 `TaskTracker` 证据仅放在教师诊断侧；Manager 和学生 BC 输入不读取这些字段。时钟以游戏刻为单位；`TaskEnv` 的实测刻和 `MacroAgent` 的累计刻须标明来源，决策次数单列。

## 3. 交付包与逐行标注

数据根目录为 `runs/demo/phase0_v1/`。所有清单和记录 UTF-8，路径相对 repo 根、使用 `/`。输入源可来自原有版本化路径或本次交付的 `raw/`；外置原始证据在报告记录可访问的位置、归档 SHA-256 和解包后的 repo 相对路径。记录实际可复验的文件散列。

- `train.txt`、`validation.txt` 每行一个入选 NPZ 路径，且每个文件只出现在一侧。可直接引用完整且已标注的旧四键 NPZ，子窗口生成至 `slices/`。词表不改变旧 NPZ。
- `trajectories.jsonl` 每次录制一行，字段为 `schema_version`、`world_id`、`seed`（非负整数）、`trajectory_id`、`task`、`source_path`、`source_sha256`、`replay_path`、`replay_sha256`、`source_decisions`（整数）、`split`（`train|validation|diagnostic`）、`collector_revision`、`teacher_sha256`、`setup_ranges`（原动作行半开区间数组）。诊断轨迹可以保留失败、零动作、布置和无可证实的阶段。旧版本未知的代码标识或无法取得的追溯字段允许 `null`，报告原因。入选轨迹须具备原始动作数组来源、SHA-256 和可对齐的完整回放证据。
- `world_id = "minerl:" + str(seed)`，同种子所有任务/重跑共享。先为每次原始录制确定一个权威动作源，同一录制的抽取片段沿用原录制身份。`trajectory_id = world_id + "/" + task + "/" + source_sha256`，使用完整小写 SHA-256。回放本身与动作源是两种文件时分别追溯。
- `windows.jsonl` 每个入选 NPZ 一行，必填 `schema_version,path,sha256,trajectory_id,split,start,stop`，`[start,stop)` 是原始动作行，`stop-start` 等于 NPZ 行数。若继承旧切片，沿旧索引恢复原始行偏移。相同轨迹的选中区间不重叠，已纳入整局时不能再纳入其切片。同一份录制的复制件须归回原录制。
- `annotations.jsonl` 按清单覆盖所有行。必填 `schema_version,path,row,world_id,trajectory_id,step,tick_before,tick_after,skill_id,phase_id,expert_action,progress,success,failure,evidence`。`row` 是入选 NPZ 内的 0 基行号，`step = start + row` 为原轨迹 0 基宏动作号；`tick_before`、`tick_after` 是非负实测游戏刻，入选动作须递增。`evidence` 是字符串数组，引用可定位的信号或事件，例如 `["inventory:log+1"]`；结论附原始回放索引即可复核。

在原录制中，动作 `step=i` 使用观察 `i`，结果读观察 `i+1`。原连续回放应有 `N+1` 个边界观察（可能分别存为 `frames/meta` 或 `pov/trace/final_pov`）。用前态标条件和动作，用后态核对结果。切片之后沿用原行号和游戏刻。两侧按整个世界隔离，继承历史分组，保留教学/诊断差异。正式十种子与已冻结的独立评测/开发种子从两侧剔除，参见 2 号任务书。

## 4. 进展语义与在线决策接口

- `progress`、`success`、`failure` 为 `true|false|null`，`null` 表示证据不足或尚不可判定。记录动作造成的进展、当前子技能尝试达到既定目标、以及当前子技能尝试明确终止失败（例如死亡、耗尽重试或明确放弃）。三项独立，`success` 和 `failure` 互斥。阶段推进可记 `progress=true`；只有这次子技能尝试收尾可记终态为真。一次无效尝试可记无进展，直到规则判定放弃才记终止失败。教材原任务成功及统计分母保留在逐局记录。
- 3 号设计的单步规则接口为 `decide(context, memory) -> (decision, next_memory)`。每局重置；每次选宏动作前调用一次，`context` 提供当前标准 `obs`、可用标准状态与自有记忆，上一动作和同一套 `progress/success/failure` 在线判定（首帧为 `null`）。`decision` 包含字符串 `skill_id,phase_id,reason`，`reason` 使用 3 号规则表的固定原因码。BC 的模型输入为 `obs + (skill_id, phase_id)`，输出经 mask 限制的 33 项宏动作。Manager 决定技能和阶段，动作映射继续由现有 BC 接口负责。标注的未来帧结果和理由码均不作 BC 条件。
- 3 号须给每条规则标注输入可用性、在线判据、无法确认时的回退。在线判不出的终态保留 `null`，用规则自身的有限超时、重试或可观测安全信号继续决策，不能由老师证据填补。

## 5. 会合与签收

1. 两方开工先记录本合同所在的提交。2 号先交一个符合合同的真实连续窗口、对应两种索引与逐行标注，3 号用它核对读入、原序和标签，规则设计同时继续。
2. 3 号的最终签收记录自己实际读取的 2 号交付提交或数据包 SHA-256，抽样交叉核对同一原录制多技能切换。2 号检查 3 号设计词表、可标注事件和离线专用证据标记；各自在交付报告记对方版本及结果。合同变更由协调人回写本文件并升版，发生冲突的规则和标注等确认后再发布。
3. 两项任务按各自命令通过、接口签收完成，并在两侧看到可追溯的核心链路后，Phase 0 才可标为 `ready` 或 `ready_with_gaps`。前者代表优先覆盖目标齐全；后者按 2 号任务书的硬门槛与缺口条件判定。共享字段失配、核心门槛缺失或没有交叉签收为 `blocked`，记录受影响项。Phase 1 的启动另行安排。
