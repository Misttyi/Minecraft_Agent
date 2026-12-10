# Phase 0 V2 · 3 号任务书 · 联合验收与新版接口适配

收到 2 号补采包后，对真实链路、数据来源和反向签收做一次验收，在官方 v1.2.0 上适配 Manager 并统一冻结 `phase0.v2` 数据接口。你是新版接口、数据迁移和 Manager 的唯一编辑者，项目负责人确认版本。2 号交证据或澄清原录制。Phase 1 从你的联合交付提交创建训练分支。[2 号采集要求](agent-2.md) · [Phase 1 任务书](../phase-1/agent-3.md)

## 1. 工作树、输入与权限

- 在独立 checkout 从 `origin/integration/course-v1.2.0@3add573f62ec1aad576012ef38c02cc73bac0edb` 建 `agent3/phase0-v2-adapt`。保存 HEAD、worktree 与 Python/NumPy/PyTorch 版本。只把所需原文件和规则作为可追溯输入带入。旧接口、老师与示范用固定 [`integration/phase0@2f82e0e`](https://github.com/Misttyi/Minecraft_Agent/blob/2f82e0ed8ff485ff19081d4973f09d4f7074b762/handoff/phase0_delivery.md) 查阅，在旧 checkout 复验旧包。
- 新输入是 `agent2/phase0-v2-supplement` 的实际提交和包 SHA-256，路径 `runs/demo/phase0_v2_supplement/`，证据和复现入口见 `handoff/agent2_phase0_v2.md`。旧 V1 包散列 `21a71dcd484bdae933e0d4a5372f35ab6a0625044700bca8149a69ef45359089`。规则源为 [`ae1911d` 的参考原型](https://github.com/Misttyi/Minecraft_Agent/blob/ae1911ddc8b14e4c5551777c4812644acf266bb7/runs/bc/phase0_manager/reference.py) 和[共享词表 v1](contract.md)。
- 可写 `mc_rl/phase0_v2_data.py`、`mc_rl/survival_manager.py`、`mc_rl/skill_agent.py` 的适配层，`scripts/phase0_v2.py`，`runs/demo/phase0_v2/`、`runs/bc/phase0_manager_v2/`、`handoff/phase0_v2_delivery.md`。可在运行目录新增配置、测试与场景。课程 `survive_day/`、`mc_rl/tasks.py`、基础特征、动作表、历史权重和数据保持原版。遇底层缺陷，先用独立适配层修复项目接口。需调整课程锁定文件时报告项目负责人。
- 阶段预算为真实新启动 0、学生学习交互 0、optimizer updates 0、付费 0。使用 2 号真回放、标准观测投影、mock 和合成边界做验收。依赖、下载和新实机经确认另行安排。适配期间可以做 67 维前向与动作队列测试。

## 2. A · Phase 0 联合验收

1. **反向签收及版本。** 确认 2 号明确审阅 Manager `ae1911ddc8b14e4c5551777c4812644acf266bb7` 的规则、词表和教师证据边界。登记实际报告提交、包散列、结论与示例；仅口头“完成”或历史待办不能作为签收。先复验 2 号原始包和旧 V1 散列，再做迁移。冲突反馈证据所有者，3 号统一改 V2 接口。
2. **隔离与对齐。** 对旧、新、诊断、历次冻结/开发、正式十种子建一份世界登记，数据按整个世界继承拆分。跨来源的一个种子只能有一个侧，重复录制同一源区间去重，存在失配的世界隔离。逐文件核对散列，逐行动作对齐 `obs[i] → action[i] → obs[i+1]`，校验 `path,row,step,world_id,trajectory_id,tick_before,tick_after`、任务 one-hot、入选边界及动作前掩码。拒绝布置、回放时间错位、伪进展和教师专用标签混入。
3. **按真实条件检查覆盖。** 生成 `hunt_coverage.csv`，五种动物各按 `survive_day + pre_find.food<=15 + meat==0` 分开统计训练/验证的尝试、在可见 POV 找到、完整链、伤害、对应肉入包和独立世界。其他任务和饱食段单列，旧牛猪可验证一般狩猎，不能把满饱食样本当作低饱食支持。自然 `food<=5` 独立分箱。生成 `meal_coverage.csv`，十种肉各列实际装备和同种库存减少、food 上升的证据；只读 mask 合法和看到生肉并不证明实际吃下。确认至少一条新版挖掘/封顶真实链或保留明确证据缺口。输出逐条件 `support.csv`，对可启用策略以训练/验证的实际运行切片计数，主动列出零侧、失败和不可判定。
4. **回放审查与信息边界。** 对拟启用的低饱食搜猎链和新肉类实际吃下至少逐侧复核代表回放，补查前态可见、后态才可见、隐藏实体驱动三类对照。使用老师身份/射线/血量核实伤害与拾取，运行时和学生张量只吃允许字段。标注中的结果、原因码、种子和包来源不进入策略。一次 `strike` 进包允许同一步同时证明命中与拾取，`pickup` 头的样本支持仍单独算。
5. **锁定验收结论。** `ready` 代表原核心覆盖与本轮低饱食五种猎物、十种肉目标和新增双侧覆盖均通过。结构/签收/接口及安全回退通过、保留旧核心链路且有两训练世界和一验证世界的新版全天低饱食完整链、两侧各有实际新增肉类进食时，个别物种、食物形式、时段或真实事件的覆盖缺口可记 `ready_with_gaps`。给出明确关闭的条件、替代和证据。签收、结构完整性、安全回退或最低新版核心链缺失记 `blocked`，只交可验证部分。采集额度到顶即报告结论，对个别缺口禁止反复加码。

## 3. B · V2 接口定版与 Manager 修改

### 数据与模型接口

- 写 `runs/demo/phase0_v2/schema.json`。整包清单固定文件相对路径、字节数及逐文件 SHA-256，使用相同顺序和规范化规则生成可复验的包散列，清单自身排除。采用 `schema_version="phase0.v2"`、固定 64×64 RGB、`pov:uint8[N,64,64,3]`、`vec:float32[N,67]`、`mask:bool[N,33]`、`labels:int64[N]`。按官方 `VECTOR_NAMES`、朝向、`VECTOR_INVENTORY_ITEMS`、`VECTOR_HAND_ITEMS`、任务顺序与扩展块生成逐列名称和缩放。第 61–66 列（零基）依次为 `mutton,chicken,cooked_mutton,cooked_chicken,rabbit,cooked_rabbit`，计算用 `log1p(count)/3`。固定技能/阶段词表的有序配对、字段及动作表指纹，保留课程 task 的 one-hot。字段含义、单位、缺失规则、动作表和跳变理由写入冻结说明。[新版特征与字段](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/mc_rl/features.py) · [课程常量](https://github.com/SeasonMist/Homework2-MC/blob/3add573f62ec1aad576012ef38c02cc73bac0edb/survive_day/constants.py)
- 旧四键 NPZ 以命名列而非宽度识别。字段映射须验证旧 61 各列语义和任务解码。能恢复标准前态时按新版重建向量和 mask，并验原标签仍允许。新增库存字段确实未记录时，只允许给已验证旧前缀按官方兼容尾补六个零，索引写来源和缺失列，训练端继续只读向量及技能条件。旧 mask 原样留下供追溯；不能证明它对新版动作合法且受影响的旧行移到诊断侧，活跃训练入口只读已重算或有等价证据的掩码。迁移副本与新版原生数据分开计数。补零历史行不能充当新肉类、罕见食物条件或新版宏动作效果的证据。
- 新原生行重算规范特征和前 mask。以 `annotations.jsonl` 的 `(path,row)` 接 `windows.jsonl`、`trajectories.jsonl`；保持 `phase0.v1` 的核心逐行语义、合法技能/阶段配对和三态结果。每个入选窗口记录原包散列、规范化版本、源路径/区间、源 mask 或映射方法及新版文件 SHA-256。用已知差异检查 `equip_meat,eat,smelt_meat,dig_down,seal_above`。模型推理输入固定为 `obs + (skill_id,phase_id)`，输出 33 项 logits；在损失和推理前遮掉非法动作。未知布局、错列顺序、非法标签和全假掩码直接报错。

### 高层规则与动作边界

1. **拆开狩猎与敌对迎击。** 旧 `hunting_rule` 引用了默认关闭的 `enable_visual_engagement`，导致近距也只能继续 `approach`。改为独立 `enable_hunt_strike` 与 `enable_hostile_engagement`。敌对迎击继续默认关闭。对食物动物，低饱食且无肉时允许进入有限 `find`，通过有根据的 `track → approach → strike → pickup` 流程。开局及失联轨迹使用标准前 POV 与公开历史。近距 `strike` 须有可信同目标近距信号、条件支持和合法动作。超时、未知距离或失联回到有界找回/撤离，库存增长结束拾取。测试两开关的独立性，也测试危险抢占。
2. **重新确定可部署狩猎的条件。** 将 2 号真实低饱食触发刻与旧 `hunt_until=9000`、危险和黄昏优先级对照，记录合法机会因窗口错位而被跳过的数量。按 V2 实测支持定时窗和相应分箱，遇未知可有界回退。构造覆盖五种动物的标准 POV 回放/用例，说明视野与距离信号由何处得到。可以使用仅基于标准图像的识别适配；禁止通过教师坐标、网格、实体状态或测试注入绕过生产观测。合成信号证明规则分支可达。要开放真实攻击，还须独立真实前 POV 支持识别和近距条件。至少两训练世界、一验证世界的匹配完整链，以及实际启用各条件的逐阶段证据才纳入 `dispatch.json`；不足的物种或阶段保持关闭或走带超时的回退。
3. **统一肉语义。** 官方新版 `MEAT_ITEMS`/`hand_type`、`snapshot` 和 `macros` 已含五种生熟肉。修复旧原型自带四种 `MEAT` 和读数适配，统一使用新版标准主手、`meat/raw_meat/cooked` 与 mask。新肉在旧 one-hot 的 `other` 槽是兼容设计，Manager 用标准主手而不是从旧槽推断肉种。首选新版合法装备和进食语义，验证满饱食、库存为空、手上旧肉已吃完且还有另一种、熟肉优先、`smelt_meat` 五种配方和实际进食的双增减。稀少条件用有界合法装备/吃下的兜底，且记动作来源。
4. **关掉零样本直通和假阳性。** 七个旧零样本阶段无需追求补齐。`navigation/avoid`、`navigation/reacquire`、`gathering/locate`、`recovery/reorient` 使用有界标准观测控制或受支持下游，`combat/assess` 使用撤离/庇护，`survival/plan_dusk`、`survival/resume_day` 做同边界的控制转移。V2 重新计算所有条件的支持，存在零样本的 pair 一律不进 BC。检查满空气仍在水、天空不可见但井未封、新版挖掘居中及封顶等待时的实测或累计游戏刻。封顶和离水运行时可保留代理与未知，记录为可确认结果需独立证据。
5. **接入新版 `MacroAgent` 生命周期。** 通过新版 `AgentEnvView` 只依赖 `action_space` 和 `action_repeat`；每个已执行宏动作在队列清空后只结算一次。保留上一实际动作、结果、请求与执行的阶段。规范化 Python 布尔与未知，支撑 repeat=1/8 的展开、放置/合成高层指令只发一次、局末无额外动作、换环境及显式 reset。明确时钟为 measured 或 accumulated，单局不混用。

## 4. 复验、发布与停止

下面后三类命令由本任务新增。原包复验用对应快照和原版解释器运行，固定 Windows checkout 原始换行。

```bash
python -B -m evidence.agent2.phase0.verify --root runs/demo/phase0_v1
python -B -m evidence.agent2.phase0_v2_supplement.verify --root runs/demo/phase0_v2_supplement
python -B scripts/phase0_v2.py audit --supplement runs/demo/phase0_v2_supplement --legacy LEGACY_CHECKOUT
python -B scripts/phase0_v2.py verify --data runs/demo/phase0_v2
python -B -m unittest discover -s runs/bc/phase0_manager_v2/tests -p 'test_*.py' -v
```

验收至少包括旧数据映射与新数据交叉读入、错序列负例、67 维图像/向量前向和 33 动作掩码、repeat=1/8、数据/标签信息边界、五种动物与十种肉、搜猎全链与未知/失联负例、两开关独立以及七个零样本阶段被触发时模型调用次数仍为零。测试将教师私有字段和后态扰动，标准输入不变时输出应一致。模拟装备/进食分支以 mock 测，真实吃下来自带前后库存与 food 的回放。用官方 67 维 CNN 或等价无更新前向夹具证明输入尺寸；技能条件模型训练留到 Phase 1。

| 路径 | 必交 |
| --- | --- |
| `runs/demo/phase0_v2/` | `schema.json`、`package_manifest.json`、两个拆分清单、三个索引、迁移副本或可复验的包链接与 SHA-256；原生/补零/隔离记录。 |
| `runs/bc/phase0_manager_v2/` | 新规则与配置、`dispatch.json`、`support.csv`、`hunt_coverage.csv`、`meal_coverage.csv`、`tests/`、`validation.log`、真实回放证据定位。 |
| `handoff/phase0_v2_delivery.md` | 唯一交付登记。含 2 号反向签收、上下游提交和散列、验证退出码、每侧分母、可启用及禁止调用的条件、最终 `ready/ready_with_gaps/blocked`。确认后由项目负责人发布集成提交供 Phase 1。 |

数据缺失、旧新字段冲突、测试未通过或超范围时停止受影响的验收或启用，保留实测日志与可独立交付的结果。
