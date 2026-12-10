# Phase 0 V2 · 2 号任务书 · 真实狩猎与进食补采

交付一份可由 3 号逐行动作复验的新版录制包，优先填补**全天自然低饱食、无肉时开始的完整狩猎链**，并补五种动物和生熟肉的证据。你负责采集、回放、初标与反向签收。3 号是 V2 训练接口的唯一编辑者，项目负责人确认定版。[任务索引](../README.md) · [3 号验收与适配](agent-3.md)

## 1. 基线、目录和开跑条件

- 在独立 checkout 以 `origin/integration/course-v1.2.0@3add573f62ec1aad576012ef38c02cc73bac0edb` 为基线，创建 `agent2/phase0-v2-supplement`。命令从 repo 根执行，记 HEAD、worktree、采集器、环境版本。旧包 `integration/phase0@2f82e0e` 冻结查阅；牛猪证据、已用种子与原始窗口可沿用其定位。[Phase 0 联合交付](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/handoff/phase0_delivery.md)
- 新版模板仍有生存老师 TODO。开采前由项目负责人确定新版录制入口。可在 `evidence/agent2/phase0_v2_supplement/` 复用旧采集器或增加录制专用控制器，沿用旧老师的有效恢复行为，并核对它是否仍把牛猪写死。用新版 `ANIMALS`、`MEAT_DROPS` 和标准库存。旧 `hunt_collect.py` 曾按老师实体方位转向，不能原样把这些动作当作视觉可学标签。[旧采集入口](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/evidence/agent2/phase0/hunt_collect.py) · [新版实体和掉落物](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/mc_rl/privileged.py)
- 可写目录为 `evidence/agent2/phase0_v2_supplement/`、`runs/demo/phase0_v2_supplement/` 和 `handoff/agent2_phase0_v2.md`。课程评测、宏动作和观测定义、V2 训练接口、旧数据、历史权重保持原版本。可以自行安排种子、窗口、合法行走路径和采集先后。新增依赖、数据下载、超预算和共享代码改动交项目负责人确认。
- 使用已有 MineRL 0.4.4、Java 8、Linux/WSL2，统一 64×64 RGB，采集默认 `action_repeat=8`。只采教师示范，学生训练与参数更新为 0。上轮已用完 16 次真实启动。本轮建议上限 **24 次 reset/启动尝试、48,000 次教师宏决策、8 小时墙钟、单实例**，以项目负责人登记的实际额度为准，任一先到即停。未登记前先完成 mock 与排程。真实启动、筛查 reset、失败和重试均计账；发动作前扣宏决策，游戏刻单列。

## 2. 按顺序采集

1. **冻结计划并试录。** 写 `collection_plan.jsonl`，逐世界列 `seed,world_id,split,task,priority,targets` 和预算。`world_id` 沿用 `minerl:<seed>`。新种子在运行前固定训练或验证侧，同一世界的全部任务、重跑和切片随该侧。复用历史种子时继承原侧，且独立世界数只计一次。排除课程 `EVAL_SEEDS`、旧学生冻结/开发/在线采样、旧独立评测与其他已保留世界。以旧 Phase 0 的 `evidence/agent2/phase0/common.py` 中 `forbidden()` 的登记为起点，再加上线后新增的保留种子。对新版入口做短 mock，核对新肉库存、原帧/首末边界、67 维向量、33 位前掩码、预算停止与导出。mock 单列为诊断。
2. **先补全天自然低饱食狩猎。** 在真实 `survive_day`、正常出生、空背包开局。用正常行走、跑跳、取材制具等消耗饱食；记录触发时刻和武器，禁止预设血量、库存、食物或动物。狩猎首次 `find` 的前态须满足 `food <= 15` 且十种肉总量为零。取一段从触发前至少一个边界到链路结果的连续回放，记录 `find → track → approach → strike → pickup`。即使实际命中和入包发生在同一宏动作，也记录两个事件和一个主标签；独立 `pickup` 标签数量另报。找不到、追丢、打空、未拾取、优先级抢占、超时和死亡都计入尝试。自然出现 `food <= 5` 时单列其触发、食物可用性和结果。记录游戏刻分布，特别是 9,000 刻前后、黄昏和夜间，方便检验旧 Manager 的狩猎时窗。
3. **再补动物和肉类组合。** 牛、猪先索引旧证据；羊、鸡、兔需要真实新版回放，优先借全天低饱食局同时覆盖。如果机会稀少，可以跑课程已有 `hunt` 或 `eat` 补物种/食物覆盖，单列任务和饱食，只有满足第 2 步的全天链才计入低饱食目标。进食覆盖五种生肉与对应熟肉，允许正常烹饪、使用已建的熔炉或从合规任务实际获得熟肉。利用同一自然局的多次机会，捕获首次 `equip_meat`、主手切换、`eat` 前后。正常满饱食时保留前后对照，禁止用满饱食持肉或仅按下使用键充当吃下。另留新版真实下挖与封顶窗口，沿用原课程任务和合法动作，重点记录持续时间与库存事件。
4. **复核并一次性交付。** 全量校验源文件散列、动作前掩码及时间轴。按下表生成两个覆盖矩阵和缺口，附有代表性的成功、失败、不可判定回放。连同反向签收记录打包交给 3 号。训练接口的字段映射、重算掩码、准入和版本冻结由 3 号统一执行。

| 采集对象 | 目标与实际成功依据 |
| --- | --- |
| 全天低饱食链 | 优先达到 **2 个训练世界和 1 个验证世界**均有完整链。各物种分别标记是否在同样条件、全天任务下见到和完成。初次搜索与目标丢失后找回分别计。 |
| 五种动物 | 分别列 `Cow/beef`、`Pig/porkchop`、`Sheep/mutton`、`Chicken/chicken`、`Rabbit/rabbit`。每种瞄准、确证命中、对应肉类入包分别标记。希望羊、鸡、兔各在训练、验证至少一个独立新版世界，牛猪有旧支持，必要时补同条件新例。命中要有同一对象血量变化或明确伤害事件；对象消失、挥击、地面通用 Item 可作为线索。入包以相应肉类库存增加核对，并排除同边界的烹饪产出。 |
| 十种肉的进食 | 五种生肉和 `cooked_beef/cooked_porkchop/cooked_mutton/cooked_chicken/cooked_rabbit` 各行分别计训练、验证世界及成功链。每种目标至少一条真实 `equip_meat → eat` 链，新增六种优先争取两侧。确证须有主手预期物品、对应品种库存减少、food 增加；缺分组、缺熟肉或低饱食机会稀少时报告分母与缺口。 |
| 新版挖掘/封顶 | 尽量保留训练、验证各一条真实尝试。记录井口相对深度、挖掘和封顶宏的前后刻、封顶材料扣减和顶格变化或可核对的画面。失败也保留。 |

### POV 与老师证据的判定

- 在动作发出前保存 POV，对 `find` 和 `track` 分别列出动作依据。尚未入画时，`find` 可以是只依赖 POV、标准状态、合法动作与本局公开历史的扫描/探索。老师用画面外坐标、射线或实体内部状态定向转向的行标 `teacher_only`。只因为动作执行后猎物入画，不能倒推这一行动作为学生可见。
- `track` 需要当前画面有可核对的目标，或有连续的最近可见历史和有界追丢过程。记录能定位的证据帧与原行区间。网格、实体 ID、血量和射线可用来复核命中或事实结果，只放诊断侧。分歧或画面不可判读记 `uncertain`，和 `teacher_only` 一起隔离出学生候选清单。真实失败中可观察且有意义的老师尝试可作为候选；无效布置、无依据动作或仅诊断的失败保留原件即可。

## 3. 交付路径与可执行验收

交 3 号的是**补采原始包**，它与 3 号发布的最终 V2 训练包有各自的散列。文件按 UTF-8、repo 相对路径记录；大回放可用团队已有共享存储，附链接、归档散列和解包相对路径。

| 保存位置 | 内容 |
| --- | --- |
| `runs/demo/phase0_v2_supplement/raw/` | 完整原始录制、标准前后观测/回放及末帧。单录 `N` 个动作对应 `N+1` 个边界，保存 `pov/vec/mask/labels`；原始标准库存、主手、生命、food 和每次宏动作前后实测刻至少可回读。 |
| `runs/demo/phase0_v2_supplement/` | `train.txt`、`validation.txt`（候选录制）、`collection_plan.jsonl`、`episodes.jsonl`、`windows.jsonl`、`package_manifest.json`。标明官方、采集器、老师提交、设置行、原始动作区间 `[start,stop)`、seed、task、split。每个窗口可定位到原序列和证据，诊断窗口单列。清单含逐文件字节数/散列与整包 SHA-256。整包散列对按路径排序的清单记录做 UTF-8 JSON 规范化，写明编码和序列化设置，清单自身排除。 |
| `evidence/agent2/phase0_v2_supplement/` | 录制命令、`verify.py`、`collection.log`、`validation.log`、`attempts.jsonl`、`hunt_coverage.csv`、`meal_coverage.csv`。按场景、同世界去重、动作尝试/实际接触、命中/拾取/吃下、已录但未入选分别计数。 |
| `handoff/agent2_phase0_v2.md` | 包提交和散列、已用与剩余额度、猜不出的事件与缺口、给 3 号的回放定位；对 `ae1911ddc8b14e4c5551777c4812644acf266bb7` 的词表、规则与教师证据边界写明“已审阅/有异议”的具体结论及示例。旧联合报告目前仍缺这份反向签收。 |

提供并运行 `python -B -m evidence.agent2.phase0_v2_supplement.verify --root runs/demo/phase0_v2_supplement`。全量检查文件、种子、原帧/动作/后态对齐、前 mask 合法性和切片不跨局。测试至少能拒绝跨侧同世界、标签被前掩码屏蔽、后态偏移、将 `teacher_only` 帧放入学生候选四个反例。失败或缺口留回放和日志。额度用完或环境不可用时，交已通过部分与待补项，保持总账与原件完整。
