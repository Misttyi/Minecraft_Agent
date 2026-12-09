# 2 号 lwy · 进阶 v3.1（采木低处误判修复）

## 12 月 9 日采木老师修复结果

[明确结论与全部验收项](../evidence/agent2/wood_audit/altitude_verdict.md)：安全低处被强制返家的问题已修复。两恢复世界实际拾木由 1/2 到 2/2，正常对照保持 2/2；共 4 世界、8 局、368 决策。4110 从 1,600 刻失败到 296 刻重新采木入包，4112 从 488 刻到 16 刻拾取已有掉落物。两种恢复分开报告。

可使用当前 `mc_rl.expert.Expert` 作为该缺陷的修复版。**专项通过，整份 md 尚未全部通过；采木 DAgger 仍只有一个“学生失败、老师救回”世界。** 旧训练清单、学生权重不变，本次诊断回放不进入训练。示范覆盖缺口与独立盲判继续按验收表处理。

## 12 月 9 日采木失败归因

[2 号结论与同起点对照](../evidence/agent2/wood_audit/README.md) · [按世界和切片核过的覆盖表](../evidence/agent2/wood_audit/coverage.md) · [3 号双轮盲判题](../evidence/agent2/wood_audit/blind.html) · [冻结 BC0 与在线老师接管](../evidence/agent2/wood_audit/paired.md)。本节记录上一轮 `27df62c` 的结果；老师采用上方修复版，原合并清单继续使用。这些轨迹仅用于诊断。请先交独立盲判与冻结学生分项结果，再决定是否调整学生。


## 12 月 9 日给 3 号的 DAgger 0.1 补采

这轮在 14 个新世界保留 17 局完整回放。扣除起点布置、失败点击和重复窗口后，新增训练 16 段、424 个动作，独立验证 12 段、323 个动作。 使用[当前合并训练清单](../runs/demo/route3_dagger01_lessons/train.txt)和[当前合并验证清单](../runs/demo/route3_dagger01_lessons/validation.txt)各一次，旧清单已经并入。冻结评测种子 3884–3886 没有用于示范；在线老师入口保持不变。

[五项要求与验收口径](../evidence/agent2/dagger01/README.md) · [分项成功及失败次数](../evidence/agent2/dagger01/coverage.md) · [全部逐局回放](../evidence/agent2/dagger01/logs.md)

## 12 月 8 日追加工作台连续回放

这次历史补采从“8 板、0 棍、0 台”前的采集动作录到放台，另保留一次树下首次失败后转向成功的真实尝试。每次点击都可核对低头后的准星、库存和地图坐标。当时的 BC 输入为[该版合并训练清单](../runs/demo/route3_tables/train.txt)与[该版合并验证清单](../runs/demo/route3_tables/validation.txt)各读一次。[回放与实测明细](../evidence/agent2/table_lessons/README.md)

## 12 月 8 日给 3 号的定向补采

对应 3 号的反馈提交 `a14b0bf`，请从 [合并训练清单](../runs/demo/route3_agent2_supplement/train.txt) 与 [合并验证清单](../runs/demo/route3_agent2_supplement/validation.txt) 各读取一次。新增训练 17 段、379 个动作，验证 7 段、224 个动作。包含岸坡首木、打土或低头后的首木、缺料到制具、黄昏开挖、三格封顶和水域恢复。在线老师沿用进阶 v3。[逐项反馈、起止刻与回放](../evidence/agent2/transfer/README.md)

## 进阶 v3 老师交接（补采之前）

3 号可从 `new` 使用进阶 v3 在线老师，DAgger 入口仍为 `mc_rl.expert.Expert`。离线 BC 继续读取现有训练清单和独立验证清单。已有示范和权重对应各自采集、训练时的版本。

| 教学点 | v3 的决策与证据 |
|---|---|
| 满饱食与实际进食 | 进食课持肉时沿可通行路线疾跑跳跃，饱食低于 20 即吃。全天按饱食、余粮和时段进食。两次实际执行进食且肉量、饱食均无改善时，换角度再吃。新回放分别记录肉量消耗和饱食增量。 |
| 搜寻与找回猎物 | 保留地形探索与追丢后返回目击点。近身攻击前也记住动物位置；优先拾取可识别的肉。普通掉落物只在最近目击点附近作为线索，无法刷新动物的位置和时间。 |
| 卡住后的恢复 | 准星直接命中原木时也跟踪具体方块与尝试次数，连续无收获时换树。全天、黄昏和庇护任务遇水也按可达岸线脱险。 |
| 采煤到放火把 | 优先附近有裸露面的煤。持镐瞄准煤矿后逐步检查原矿格、掉落物和煤库存。矿格已挖空才折返拾取，背包煤量单独核实。煤到手却缺木棍时补料；放置后火把数量未降时换朝向。采集回放的 `coal_contact` 记录矿格坐标、后续方块、附近普通掉落物数和煤增量。 |
| 三格停挖与封顶 | 从原井深一至两格、脚下已站稳且有连挖过头风险时，优先开侧方落脚点，从侧面挖原井剩余部分。只选不会打到落脚点或第四格的射线，原井挖通且底部有支撑后返回，落到三格才开始常规封顶。没有安全落脚点或超时会优先避险，可出现不足三格的封顶。 |

本版只做轻量决策检查，没有新增自然世界回合、训练样本或学生成绩。下文及[进阶 v2 定向复测](../evidence/agent2/v2/README.md)中的数字均保留原版本口径。

## 给 3 号

上次完整评测对应进阶 v1，Git 标签为 `agent2-advanced-v1`，老师行为固定在 `d1cb8e7`。[独立复测与已知限制](../evidence/agent2/recheck/README.md)按版本、世界和实际事件列成绩。进食等稀有阶段的正例数量有限，建议把单项学生复测与整日成功率分别记录。

从 GitHub 的 `new` 分支接续本轮 BC 和 DAgger，起点为 `new@4421a4f`。保留 `mc_rl/expert.py`，DAgger 查询老师时复用同一个 `Expert.act`。离线 BC 从随机初始化开始。仓库根目录下的文件如下。

- [训练清单](../runs/demo/route3_fresh/train.txt)与[验证清单](../runs/demo/route3_fresh/validation.txt)各按路径读取一次。每行是相对于仓库根目录的路径。
- [入选样本索引](../runs/demo/route3_fresh/samples.jsonl)有成品文件的 SHA-256、来源、起止动作和种子。
- [逐局索引](../runs/demo/route3_fresh/episodes.jsonl)同时包含诊断局。每局有 SHA-256、实测游戏刻、宏动作决策数、首次事件、回放位置及是否入选。
- [恢复片段索引](../evidence/agent2/recovery.csv)的 `[start,stop)` 是原文件中的动作行区间，行 i 连接回放观察 i 与 i+1。这些区间可定位技能切换，不需要把同一批帧追加两次。
- [动作分布](../evidence/agent2/actions.csv)、[逐局指标](../evidence/agent2/stages.csv)和[技能证据](../evidence/agent2/skill_analysis.md)可直接供报告和展示引用。

```python
from pathlib import Path
from mc_rl.imitation import load_demos

root = Path("runs/demo/route3_fresh")
train = load_demos((root / "train.txt").read_text().splitlines())
valid = load_demos((root / "validation.txt").read_text().splitlines())
print(len(train["labels"]), len(valid["labels"]))
```

学生样本只有宏动作标签、64×64 RGB、标准状态向量、合法动作掩码。回放中的物体相对位置、准星、实体身份/血量和老师记忆供复核。验证种子尾数为 2，同一世界各任务均留在同一侧，课程正式十种子单独保留。老师自己交互，示范规模单列，学生在线训练总账中本次为 0 决策、0 局。

## 本次规模

真实 63 个完整回合，共 48,581 次老师决策。

| 集合 | 文件数 | 决策数 | 入选种子 |
|---|---:|---:|---|
| train | 29 | 10,083 | 3100, 3101, 3110, 3120, 3131, 3160, 3316, 3317, 3500, 3665, 3670, 3673 |
| validation | 19 | 4,418 | 3102, 3112, 3122, 3132, 3142, 3342, 3412 |

未入选整局可保留一个已核实的连续阶段片段，包括已核对的水岸转向、取得并装备肉、同一动物实际掉血或挖到圆石。samples.jsonl 的 selection、起止行和哈希可以定位该片段。完整局与片段互斥，其余动作仅留作诊断。全天入选要求按规定时窗开挖、确证三格封顶并完成任务；独立进食要求实际吃下，独立火把要求实际放置且库存减少。各任务成功率按全部尝试为分母，见技能证据。

## 复现

从仓库根目录、在已装好 MineRL 0.4.4、Java 8 和项目依赖的环境运行。每个完整回合由原任务判定结束，成功与失败均落盘。文件名含任务与种子；在匹配的代码版本下执行。独立进程按种子分配，实际出生与动物移动受真实客户端影响。

```bash
python -m unittest discover -s tests -p test_mc_rl.py -k expert
python -m unittest evidence.agent2.test_teacher
python -m evidence.agent2.collect mock 3140 survive_day
xvfb-run -a python -m evidence.agent2.collect minerl 3100 survive_day wood hunt eat
python -m evidence.agent2.audit
python -m evidence.agent2.frames
```

默认跳过已经完整写出逐局记录的任务。`--take 名称` 可以保留另一次采集且不覆盖原回合。评测规格、宏动作表、计时、怪物、饥饿与自然资源沿用课程配置。回放用 `python scripts/mcrl.py render --npz evidence/agent2/replays/survive_day_3101.npz` 打开。

### 实际运行批次

下表的普通批次都使用 `python -m evidence.agent2.collect minerl 种子 任务...`，在 Linux 图形环境中加 `xvfb-run -a`。独立的定向补录沿用自然世界、空初始背包和原任务时限。

| 种子 | 任务或补录 |
|---|---|
| 3100 | survive_day、wood、craft、hunt、eat |
| 3101 | survive_day、tools、torch |
| 3102 | survive_day、wood、craft、tools、hunt、eat、shelter、torch |
| 3110、3112 | survive_day、shelter |
| 3120、3122 | hunt、eat、torch |
| 3130、3131、3132 | tools 的放台后补料课 |
| 3140、3142 | survive_day 的新地点开挖与封顶复核 |
| 3160、3162 | torch；3160 另用 `torch --take pickup` 复核采煤后接近掉落物 |
| 3100、3102 | `eat --take terrain` 对照满饱食后的移动 |
| 3101、3102 | `eat --take strip` 验证在开阔平地折返的老师 |

定向出生检查命令为 `python -m evidence.agent2.ore_lesson 种子列表 --task eat` 或 `--task torch`。逐个自然出生只读取课程老师的局部观测，记录每次检查；符合条件就从此次 reset 的第一帧连续采集，未入选不发动作。同一世界重跑保留各次文件。确切的接受条件、检查到的种子、实际采集数见 [证据目录](../evidence/agent2/) 中的 `*_screen_*.jsonl` 与[技能分析](../evidence/agent2/skill_analysis.md)。

## Mock 验收

课程老师测试三项通过，其中全天断言为至少 23900 刻、80 分。另有六项边界测试，覆盖留木、缺料返台、黄昏切换、封顶失败、石地换镐、饥饿与留肉。全库测试 43 项中通过 39 项、跳过 4 项。最终老师 Mock 种子 3190 的全天和七项独立课均达到 100 分，全天为 24000 刻。另在 3140 全天取得 24000 刻、100 分。复核木材、合成、工具、狩猎、进食、庇护、火把独立任务的里程碑，原始记录在 [mock](../evidence/agent2/mock/)。初版长挖动作在 Mock 挖到四格，先调准俯角后，3103 的全天与庇护课均在三格封顶。

## 行为来源与版本

参考 `test` 中的日落前转入庇护、留木、下午备肉与避水目标，以 `new` 的专家技能重新实现调度。白天先补足配方并保留原木，再放台、做木剑木镐，发现动物后接近、攻击、拾肉，丢失时返回最近目击点。危急缺氧优先出水。临近黄昏选土质地面，夜里保持遮蔽并按库存进食。火把在独立任务中先取得工具、圆石和煤，再尝试合成、放置。实际成果以逐局证据为准。[候选行为参考](https://github.com/Misttyi/Minecraft_Agent/blob/16cd36b2778c0ca3ab7f90b36d64c70446cee815/mc_rl/agents.py)

- `a428570` 采集初批 3100、3101、3102。3102 全天存活但竖井没有挖深，保留原始回放用作诊断。
- `906dc26` 对准地面后再开挖，避免起始俯角消耗部分长动作。3110 使用这一版老师。
- 第一版老师行为提交为 `4fb5a06`，整理后的同一源码见 `f6611c6`，其历史提交可用于对照改进前后的行为。
- 后续补录加入缺料补木后回台、眼前有牛猪时继续备肉、临近局末补食、无进展时更换开挖地点。新一批逐局原始记录中的 `teacher_sha256` 用于定位采集时的老师源码。

## 本轮复现

第一轮修正连通地面与上岸、开矿和短跑道。第二轮修正追猎时的长程方向与猎群位置记忆、采煤卡在斜角时的处置，以及黄昏寻址。最后仅改动独立进食课里已经持肉且饱食时的跑道。各任务冻结版本、种子和复现命令在[复测方案](../evidence/agent2/recheck/protocol.md)，成功与失败回放均可定位。第二轮独立评测种子与示范采集隔离。

从项目根目录运行 `python -m evidence.agent2.audit` 校验示范和种子划分，运行 `python -m evidence.agent2.recheck_scores` 从评测回放校验冻结版本、逐局事件和分母。独立评测包含教师专用的诊断记录，不加入学生训练清单。本轮固定世界的最终狩猎为 3/5、进食为 2/5、实际放置火把为 1/5。复跑和失败回放均保留。本轮 13 项老师边界测试通过，43 项项目测试中 39 项通过、4 项跳过。

## 最终学生证据

1 号将来交付冻结学生十种子正式 JSON 和同权重 CLI 回放后，2 号按种子复核技能、首次发生时刻和死因，补入技能分析，再由 3、4 号引用。当前训练老师与 Mock 结果均单独列出。
