# Minecraft RL IL 大作业四人分工与 Agent 执行说明

本轮按路线 3“混合 DAPG”从头完成 Minecraft 生存大作业。在 `mc_rl/expert.py` 实现手写老师，用它采集示范、纠正学生访问到的状态，并在 DAPG 中提供动作标签。提交时由训练好的学生网络根据标准观测选择动作。

先阅读第 1～4 节，再把第 5～8 节分别交给对应 Agent。文件所有权、验收及交接按本文执行。课程的接口、评分和禁止事项以原始作业为准。

## 1. 唯一规格来源

所有 Agent 开始工作前必须完整阅读仓库根目录的作业说明，重点核对第 3 节五个 TODO、第 5 节提交接口、第 6 节评分和第 7 节禁止事项。 [大作业2-Minecraft.md](大作业2-Minecraft.md)

同时检查自己负责文件中的 `TODO(学生)`、相邻函数、调用方和对应测试。不得只根据本报告猜测接口。

统一选择路线 3：

```text
新老师示范 -> 从随机初始化做行为克隆 BC -> DAgger -> PPO 微调 + 持续模仿损失 DAPG -> 冻结学生正式评测
```

路线 3 需要完成全部 5 个 TODO：

1. `mc_rl/agents.py`：白天脚本基线。
2. `mc_rl/ppo.py`：GAE。
3. `mc_rl/ppo.py`：PPO 损失。
4. `mc_rl/imitation.py`：BC 单步训练。
5. `mc_rl/expert.py`：老师的生存策略。

## 2. 总体目标与验收口径

本项目按老师给出的三个评分块准备材料：生存结果约 40 分、里程碑技能约 40 分、课堂展示约 20 分。具体阈值不预先公开，最终分数以助教评定为准；本说明的目标是覆盖每个评分关注点和提交规范，避免因缺材料、接口错误或展示不完整失分。

最终系统应完成以下闭环：

1. 三个基线均能在真实环境运行并产生 JSON：`noop`、`daytime`、`random_macro`。
2. 老师能在 mock 环境完成生存任务，并在真实环境生成包含关键技能动作的示范。
3. BC 训练损失下降，稀有动作准确率可报告。
4. DAgger 能生成修正后的策略检查点。
5. DAPG 能从 DAgger 检查点初始化并完成训练。
6. 最终 `submission.py` 可被助教的三行评测代码直接导入执行。
7. 固定 10 个种子的正式评测完整结束，并生成报告、回放和训练看板。

以下是本轮优化目标，用于教师示范、开发验证和最终报告，课程得分仍使用原始规格。

| 目标 | 观察和报告方式 |
| --- | --- |
| 稳定生存 | 尽量让十个种子都达到全天生存。报告每种子刻数、中位数、达标数和死因 |
| 白天基础 | 探索、绕开可见水面、采木、按序合成并放台、制作木剑和木镐；统计合成后原木是否仍至少 3 根 |
| 狩猎与进食 | 复现发现猎物、攻击、拾肉、装备和实际进食；有条件时备至少 2 份肉，进食后至少留 1 份，单列局末饥饿值大于 18 的种子数 |
| 庇护 | 临近日落才开始挖坑，达到 3 格后封顶；保留开挖时刻、实际深度、封顶结果及过深或提前开挖的失败 |
| 进阶 | 尝试木镐、圆石、煤、合成火把和放置照明。先用既有独立 `torch` 任务采集和验证，有条件再迁移到全天轨迹 |
| 学习贡献 | 同口径比较三基线、BC/DAgger 初始化、最终 DAPG 和消融，结合多种子回放验证学生会在适当状态切换行为 |

“活过一天”的统一判断是：

```text
survival_steps >= 23800
```

不得使用通常为 `False` 的 `survived_day` 字段判分。

最终报告必须同时展示：

- 三个零学习基线；
- 至少一个模仿学习检查点，例如 BC 或 DAgger；
- 最终 DAPG；
- 至少一个消融，例如关闭持续 BC 损失的 PPO 微调；
- 10 种子明细、存活步数中位数、成功种子数、技能出现次数和死因。

最终课堂展示必须讲清：路线选择、5 个 TODO 的关键实现、训练配置、三基线、消融、技能链、失败分析、局限性，并准备回答随访问题。

## 3. 文件所有权与禁止交叉规则

### 3.1 独占所有权

| 人员 | 独占修改范围 | 独占生成目录 |
| --- | --- | --- |
| 1号 Agent：基线、评测、提交接口与打包 | `mc_rl/agents.py`、`submission.py` | `results/`、最终压缩包、`handoff/agent1.md` |
| 2号 Agent：老师、示范与技能证据 | `mc_rl/expert.py` | `runs/demo/`、`evidence/agent2/`、`handoff/agent2.md` |
| 3号 Agent：BC、DAgger、看板与最终报告 | `mc_rl/imitation.py`、报告源文件 | `runs/bc/`、`runs/dagger/`、`deliverables/report.pdf`、`deliverables/dashboard.html`、`handoff/agent3.md` |
| 4号 Agent：PPO、DAPG、消融与课堂展示 | `mc_rl/ppo.py`、PPT 源文件 | `runs/dapg/`、`weights/best.pt`、`deliverables/pre.pptx`、`presentation/`、`handoff/agent4.md` |

任何 Agent 不得修改其他人的独占文件。需要修改时，只能在交接说明中提出，由该文件的所有者实施。

### 3.2 统一锁定文件

以下内容默认只读：

```text
survive_day/
mc_rl/tasks.py
mc_rl/macros.py
mc_rl/features.py
mc_rl/task_env.py
mc_rl/models.py
mc_rl/evaluate.py
scripts/mcrl.py
tests/
requirements.txt
```

其中 `survive_day/` 和 `mc_rl/tasks.py` 属于明确禁止修改的评测规格。其他锁定文件如果确有缺陷，由1号 Agent 记录问题并组织确认；未确认前任何人不得修改。

### 3.3 文档零交叉

最终文档也实行独占编辑：3号 Agent 是 `report.pdf` 和 `dashboard.html` 的唯一编辑者，4号 Agent 是 `pre.pptx` 和答辩提纲的唯一编辑者。1号只把已经验收的最终文件复制进提交包，不修改其内容。2号只写 `evidence/agent2/skill_analysis.md` 和自己的证据图片。所有人通过各自独立的 `handoff/agentN.md` 交付文字、数值和图表路径，不得多人同时编辑同一个报告或 PPT。

### 3.4 分支、参考与从零启动

从 `agent3-rework-v4@7d65dba` 开新工作分支，沿用已有框架和通过检查的实现。2 号先提交新老师与新示范，3 号以 2 号交付的提交为起点，4 号再接 3 号的提交及检查点。1 号的评测工作可并行，最后集成已验收的产物。各人只提交自己的文件。 [训练底座](https://github.com/Misttyi/Minecraft_Agent/tree/7d65dbab5d2a7d65ea27f495616579556d10856f)

`test@16cd36b` 的候选只提供行为参考。将其中的资源目标、狩猎、避水和日落行为落到训练老师里，保留来源并用现有专家技能实现。正式学生入口使用 `PolicyAgent`。 [候选行为参考](https://github.com/Misttyi/Minecraft_Agent/blob/16cd36b2778c0ca3ab7f90b36d64c70446cee815/mc_rl/agents.py)

本轮使用新的示范、随机初始化的学生和新的优化器状态。使用独立运行目录，例如各阶段目录下的 `route3_fresh/`。训练、验证、预算和结果以本轮实际生成的文件为准。历史实验独立保留，不纳入本轮预算和结果。

### 3.5 任务量平衡与评分责任

| Agent | 算法与工程工作 | 实验与材料工作 | 主要评分责任 |
| --- | --- | --- | --- |
| xky | 白天脚本、`submission.py`、评测兼容 | 三基线、CLI回放、正式10种子评测、最终打包 | 生存结果可复现、提交接口与目录规范 |
| lwy | 老师生存策略 | 示范采集、技能复现统计、死因与回放证据 | 里程碑技能40分的证据完整性 |
| lqr | BC单步、BC与DAgger | 训练看板、结果整合、最终项目报告 | 报告质量、曲线与消融证据表达 |
| hyw | GAE、PPO损失、DAPG | 主训练、消融、PPT | 最终学习策略、消融与展示20分 |

4号虽然负责两个数学 TODO，但二者位于同一文件和同一训练链；1号需要承担耗时的四类评测和打包，2号需要承担示范与逐回放技能核验，3号需要承担最终报告，因此四人的总体工作量按“代码难度 + 真实环境运行时间 + 材料责任”平衡，而不是按 TODO 数量机械平均。

## 4. 总体执行、交接与预算

### 本轮的联合预算

本轮从 **0 次决策、0 局**开始。按作业第 7 节，把所有计费训练合并到一套总账，**100,000 次策略决策或 100 局，先到即停**。一次策略宏动作选择记一次决策，底层游戏刻单独记录。4 号负责维护总账，3 号在每轮 DAgger 结束后回填实际用量。

- **计入**带学生策略交互的 DAgger、主 DAPG、会更新参数的 Mock 训练与集成冒烟，以及为消融重新训练的 PPO。失败、崩溃和重试中已经发出的决策都保留；按现有训练器口径，崩溃结算局也记入局数。
- **单列规模**老师独立采集的示范、只读示范的离线 BC、三基线及冻结策略评测和消融评测。记录示范决策和局数、离线样本和更新次数、冻结评测的决策和局数。只有冻结评测按评测记账，发生参数更新的交互不能按评测记账。
- 每次在线运行前先分配两个上限，实际可用额度分别取分配上限与总账余额的较小值。限制并行环境中尚未结算的动作，任何一次都不能靠下一轮再停。续跑、换种子、换目录和失败重试沿用同一总账。
- 建议预分配如下，供 3、4 号根据本轮验证结果在启动前调整。剩余额度可以保留，不要求用完。

| 阶段 | 决策预留上限 | 结算局预留上限 |
| --- | ---: | ---: |
| DAgger | 8,000 | 12 |
| DAPG 主训练 | 82,000 | 78 |
| 有界训练冒烟、必要重试或训练型消融的机动额度 | 10,000 | 10 |
| 总上限 | 100,000 | 100 |

每条预算记录包含运行 ID、环境、是否更新参数、初始化权重哈希、双上限、累计实际决策与局数、停止原因、日志路径。若任一余额已用完，停止发出计费训练动作，保留最后检查点，继续离线分析和冻结评测。 [课程第 7 节](大作业2-Minecraft.md#七禁止事项)

### 阶段 A：可以并行进行

1. 1号实现白天脚本和评测骨架。
2. 2号实现老师的生存策略，并在 mock 中验证。
3. 3号实现 BC 单步训练，并进行最小张量测试。
4. 4号实现 GAE 与 PPO 损失，并通过数学测试。

### 阶段 B：必须串行交接

```text
2号生成 runs/demo/route3_fresh/ 的新示范、清单与回放
3号从随机初始化训练 BC，再做有界 DAgger，交付 runs/dagger/route3_fresh/bc.pt 和预算流水
4号从该检查点训练 DAPG，交付 weights/best.pt、训练日志和消融候选
1号加载冻结学生，完成 CLI 回放、正式十种子评测和打包
2号只读最终评测和回放，生成技能复现与死因证据
3号汇总四人的交接材料，生成 dashboard.html 和 report.pdf
4号读取最终报告与证据，生成 pre.pptx
1号只复制已验收产物，生成最终压缩包
```

后一个 Agent 不得用口头描述代替前一个 Agent 的真实产物。文件不存在、无法读取或交接说明不完整时，应停止下游真实训练，先完成接口修复。

## 5. 1号 Agent 提示词：基线、正式评测与交付

你负责证明提交包能在课程原版发布包里跑完，并用同一协议比较学生和对照。先完成白天脚本、接口和评测准备；4 号冻结本轮学生权重后接入正式入口。

### 5.1 负责范围

1号 Agent 独占：

```text
mc_rl/agents.py
submission.py
results/
最终压缩包
handoff/agent1.md
```

不得修改 `expert.py`、`imitation.py` 或 `ppo.py`。

### 5.2 输入

- 原始作业说明；
- 4号交付的 `weights/best.pt`；
- 3号交付的 `deliverables/report.pdf` 和 `deliverables/dashboard.html`；
- 4号交付的 `deliverables/pre.pptx`；
- 2～4号的交接说明。

### 5.3 任务一：实现白天脚本

在 `DaytimeScript.choose()` 中实现作业要求的固定脚本：

1. 太阳亮度大于 0.5 且没有获得足够原木时，通过转向和挥击搜索并砍树。
2. 有原木后按库存和动作掩码依次合成木板、木棍、工作台。
3. 完成工作台后持续蹲下或保持安全空操作。
4. 该基线禁止主动进食、攻击怪物或挖洞。
5. 必须使用现有宏动作名称和 `action_mask`，不得返回不存在或非法的动作。

实现前检查 `mc_rl/macros.py` 中的宏动作表和 `MacroAgent` 的展开机制。不得另写一套底层动作队列。

### 5.4 任务二：运行三个基线

真实环境中运行：

```bash
xvfb-run -a python scripts/mcrl.py eval --agent noop --workers 10 --out runs/eval/noop.json
xvfb-run -a python scripts/mcrl.py eval --agent daytime --workers 10 --out runs/eval/daytime.json
xvfb-run -a python scripts/mcrl.py eval --agent random_macro --workers 10 --out runs/eval/random_macro.json
```

机器资源不足时可将 `--workers` 降到 2 或 4，但必须最终覆盖固定 10 个种子。不要在 16 GB 内存电脑上同时启动 8～10 个 Minecraft 实例。

固定种子只能使用：

```text
11, 23, 47, 83, 149, 211, 307, 401, 503, 607
```

### 5.5 任务三：制作 submission.py

收到 4 号交付的本轮 `weights/best.pt` 后，按课程模板连接正式学生：

```python
from pathlib import Path
from mc_rl.agents import PolicyAgent
from mc_rl.models import load_checkpoint

HERE = Path(__file__).resolve().parent
model, _ = load_checkpoint(str(HERE / "weights" / "best.pt"), device="cpu")
agent = PolicyAgent(model, device="cpu", deterministic=True)
```

要求：

- 模块级存在 callable `agent`；
- 权重路径相对 `submission.py`；
- 导入时只建网络和加载权重；
- 不启动 Minecraft、不训练、不联网；
- 学生只使用标准观测，网络决定采木、狩猎、进食、避水、挖坑和封顶。保留现有动作合法性掩码、宏动作展开与新环境状态重置。训练老师和 `test` 候选不挂入正式 `agent` 的调用链；
- 核对训练与正式评测的动作节奏、底层动作字典和跨种子重置。若实际挖深与动作边界不一致，在交接中记录复现，与 2、4 号核对训练及评测执行。冻结文件按第 3.2 节处理；
- `survive_day/` 和 `mc_rl/tasks.py` 原样保留。

### 5.6 任务四：最终评测与提交材料

先使用 CLI 进行学生自测并生成回放：

```bash
xvfb-run -a python scripts/mcrl.py eval \
  --agent policy --checkpoint weights/best.pt \
  --workers 10 --record --out runs/eval/policy.json
```

该入口用于框架自带的 `ActorCritic + PolicyAgent` 检查点和回放配图。随后再运行助教使用的正式接口：

```python
from submission import agent
from survive_day.eval import evaluate, write_report
report = evaluate(agent)
write_report(report, "policy.json")
```

正式 `evaluate(agent)` 按默认 `action_repeat=1` 串行评测固定 10 个种子，报告原始 JSON；CLI 用于回放和诊断，记录动作重复、权重及评测配置。全程可能需要约 70～200 分钟。调参使用独立开发种子，正式十种子用于冻结后的对照。

使用同一环境、种子、动作重复及成功口径比较三基线、本轮 BC/DAgger、最终 DAPG 与消融。记录每个模型的哈希、生存中位数、达标数、实际技能和死因。检查能否跨种子复现黄昏三格封顶、进食和进阶技能。

最终整理：

每组只提交一个 `组长学号.zip`，解压后的顶层目录也使用学号，内部文件名统一英文：

```text
学号/
├── submission.py
├── weights/best.pt
├── code/                 只放四人实际修改的算法文件
├── results/
│   ├── policy.json
│   ├── noop.json
│   ├── daytime.json
│   ├── random_macro.json
│   ├── dashboard.html
│   └── replay/
├── pre.pptx
└── report.pdf
```

1号不得修改3号和4号交付的 `report.pdf`、`dashboard.html`、`pre.pptx`，只负责检查文件存在、可打开并复制到最终结构。`code/` 只放四个实际修改的算法文件。不得放整个 `runs/`、数据集、Minecraft 客户端、临时 checkpoint、`__pycache__` 或 `.ipynb_checkpoints`。

### 5.7 验收标准

- `DaytimeScript` 能完整跑完 mock 环境，不抛异常。
- 三个基线 JSON 均存在且包含全部固定种子结果。
- CLI 策略评测生成 `policy.json` 和至少一局回放 HTML。
- `python -c "from submission import agent; print(callable(agent))"` 输出 `True`。
- 正式 `evaluate(agent)` 能在10个种子上完整结束。
- `report.pdf`、`pre.pptx`、`dashboard.html` 均可打开且来自对应唯一所有者。
- 最终包内没有临时 checkpoint、Minecraft 客户端、数据集或缓存目录。

### 5.8 交付物

```text
mc_rl/agents.py
submission.py
results/noop.json
results/daytime.json
results/random_macro.json
results/policy.json
results/dashboard.html
results/replay/*.html
最终压缩包
handoff/agent1.md
```

## 6. 2号 Agent 提示词：手写老师与示范采集

你负责把 `test` 中有效的生存行为写成训练老师。交付从自然出生到局末的完整示范、独立技能示范和恢复片段。先让老师做出所需行为，再让 3 号验证学生能否复现。

### 6.1 负责范围

2号 Agent 独占：

```text
mc_rl/expert.py
runs/demo/
evidence/agent2/
handoff/agent2.md
```

不得修改 `agents.py`、`imitation.py` 或 `ppo.py`。

### 6.2 输入

- 原始作业说明；
- `mc_rl/expert.py` 中已实现的基础技能及第 3.4 节给出的 `test` 行为参考；
- `mc_rl/tasks.py` 中任务和里程碑定义，只读；
- mock 环境和现有测试。

### 6.3 任务一：实现 survival_strategy 并补足进阶老师

复用 `chop_toward`、`craft_chain`、`hunt`、`eat`、`shelter`、`wander` 和 `go_home`。按可见状态、库存、天气或时钟、养成阶段与风险来安排优先级。下表的门槛用于老师和开发验收。

| 阶段 | 老师应展示的行为 |
| --- | --- |
| 探索、避水与脱险 | 白天探索和采木并行，争取离出生点 32 格；遇水优先绕行，低氧时安全出水。树木或猎物离开视野后重新搜索，避免长时间空转 |
| 资源储备与合成 | 根据配方反推所需原木，合成后仍至少留 3 根。按顺序做木板、木棍、工作台并放台，先木剑后木镐。缺料就补采并回台，库存足够时再合成 |
| 狩猎、拾肉与进食 | 持木剑用按下与松开的攻击动作，确认拾取。可用时先备至少 2 份肉，下午参考 `test` 把目标提高到 5 份。饥饿下降且库存允许时示范装备与进食，以 ≤17 为起始参考，进食后留至少 1 份 |
| 黄昏和夜间 | 从接近日落的观测开始准备庇护。以 `[10800, 12000)` 作开发参考窗口，优先在安全、干燥且可挖的地面开挖，达到 3 格即停挖并封顶。白天避险用移动，黄昏开始的坑可继续完成，夜间减少无意义移动并按需进食 |
| 进阶任务 | 先在独立 `torch` 任务完成备工具、用木镐获得圆石和煤、合成火把、放置照明。沿用现有合法动作和自然资源。基础链稳定且日程允许时，再尝试在全天任务复现 |

标注真实结果。例如实际拾肉要有库存增加，进食要观察肉减少和饥饿回升，放置火把要以库存与可见结果核实。专门补采追丢再找回、缺料再返台、视野出现水面、满饥饿持肉后实际进食、两格继续挖与三格停止、封顶失败后调整站位等例子。不把长时间移动或蹲守当成技能覆盖。

训练老师可用课程提供的特权观测。进入学生训练批次的输入保持标准画面、合法状态向量和动作掩码；专家动作是监督标签。老师内部状态、方块网格、隐藏实体坐标和准星信息只用于训练老师或审计。

### 6.4 任务二：mock 验证

运行老师相关测试，并特别检查：

```bash
python -m unittest tests.test_mc_rl.TaskEnvTest.test_expert_survives_mock_day
```

目标：

```text
survival_steps >= 23900
score >= 80
```

同时检查 `wood`、`craft`、`tools`、`hunt`、`eat`、`shelter` 和 `torch` 的关键事件，核对黄昏前未开挖、黄昏实际开挖、三格和封顶均出现在回放中。Mock 用来查流程和动作时序，真实技能以 MineRL 回放确认。

### 6.5 任务三：从头采集真实示范

用本轮新老师从自然出生点采集。优先完整的 `survive_day`，其次补独立技能课。以下为全天示范批次示例，调整种子和长度以覆盖完整日夜，逐批使用独立目录。

```bash
xvfb-run -a python scripts/mcrl.py demo --run runs/demo/route3_fresh/full_day_01 --num-envs 2 --steps 4000 --tasks survive_day --train-seeds 1000-1019
```

按完整种子划分训练和验证清单，同一世界的相邻帧和片段放在同一侧，正式十种子单独保留。验收清单包含文件路径及哈希、任务、种子、标准观测字段、宏动作分布、完整局数和决策数、失败原因、关键事件对应动作及回放。确认至少有跨越黄昏到局末的完整样本，按任务注明缺失的技能或稀有动作；缺口交给 3 号并定向补采。老师独立采集按第 4 节单列规模。

### 6.6 任务四：最终技能与失败证据

等待1号完成最终策略的10种子评测和回放后，只读 `results/`，不得修改其中任何文件。生成 `evidence/agent2/skill_analysis.md`，至少统计：

- 砍树、木板、木棍、工作台、工作台放置；
- 木剑、木镐、持有工具；
- 狩猎、拾肉、实际进食、进食后库存和局末饥饿值；
- 庇护的开始时刻、实际深度、封顶与日落时点；
- 圆石、煤炭、合成火把和实际放置照明；
- 每项技能完成种子数、首次完成时刻和是否能在多个种子稳定复现；
- `starvation`、`fall`、`night_monster`、`cave`、`drown`、`other` 的死因数量；
- 至少一局成功回放和一局失败回放的关键帧说明。

`t6000`～`t24000`、`dusk`、`night` 等纯存活计时项不得作为技能成果重复统计。`homing`、`combat`、`cook` 是扩展任务，不单独加分；自创任务不要求实现、不计分。2号只提供事实、表格和图片路径，不编辑最终报告或 PPT。

### 6.7 验收标准

- 老师通过 mock 生存测试。
- 不使用最终评测禁止的游戏内存；特权观测只用于训练老师。
- 本轮示范和训练、验证清单可被 3 号的 BC 流程读取，特权字段未进入学生输入。
- 真实全天示范跨过黄昏并记录到局末，报告原木库存、日落开挖时刻、三格封顶、实际吃下及进阶技能证据。
- `handoff/agent2.md` 写明采集命令、步数、种子、成功率和动作分布。
- `evidence/agent2/skill_analysis.md` 区分技能里程碑与纯计时里程碑，并包含多种子复现和死因统计。

### 6.8 交给3号和4号的产物

```text
runs/demo/route3_fresh/ 中的示范、训练与验证清单、事件和回放索引
evidence/agent2/skill_analysis.md
evidence/agent2/ 中的回放截图或图表
handoff/agent2.md
mc_rl/expert.py 对应的提交或 commit hash
```

第一次交接必须明确告诉3号示范文件的绝对或项目相对路径；最终评测后再把技能证据交给3号写报告、交给4号做展示。不得只说“已经跑好了”。

## 7. 3号 Agent 提示词：从零训练 BC、DAgger 与报告

你负责验证老师的规则能否变成学生的决策能力。只读本轮新示范，从随机初始化训练学生，用冻结的无规则学生做开发验证。预算充足时用有界 DAgger 纠正学生自己走偏的状态，再交给 4 号。

### 7.1 负责范围

3号 Agent 独占：

```text
mc_rl/imitation.py
runs/bc/
runs/dagger/
deliverables/report_source.md
deliverables/report.pdf
deliverables/dashboard.html
handoff/agent3.md
```

不得修改 `agents.py`、`expert.py` 或 `ppo.py`。

### 7.2 输入

- 原始作业说明；
- 2 号交付的 `runs/demo/route3_fresh/` 中的新示范、种子清单、关键事件与回放；
- 现有 `ActorCritic` 模型和训练循环，只读。
- 1号最终交付的基线、正式评测和回放；
- 2号最终交付的技能与死因证据；
- 4号交付的 DAPG、消融和训练日志。

### 7.3 任务一：实现 bc_step

保持现有函数签名：

```python
bc_step(model, optimizer, obs, labels, class_w, max_grad_norm=1.0)
```

正确顺序：

1. 清空梯度；
2. `logits = model(obs)[0]`；
3. 使用 `class_w` 计算带类别权重的交叉熵；
4. 反向传播；
5. 使用 `max_grad_norm` 裁剪模型参数梯度；
6. 更新优化器；
7. 返回 Python `float` 损失。

伪代码：

```python
optimizer.zero_grad(set_to_none=True)
logits = model(obs)[0]
loss = F.cross_entropy(logits, labels.long(), weight=class_w)
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
optimizer.step()
return float(loss.item())
```

不得修改模型输出、动作掩码语义或训练函数接口。

### 7.4 任务二：从随机初始化做 BC

只加载 2 号训练清单内的新示范，验证清单单独读取。校验标准输入形状、动作标签是否在掩码允许范围内、种子隔离和文件哈希。以完整全天示范为主，加入独立技能和恢复片段；按阶段或类别为采木、合成、拾肉、进食、黄昏开挖、三格停挖、封顶及火把分配抽样权重。保留“尚早、继续活动”“已封顶、保持安全”等必要的对照片段。

每轮记录训练损失、动作及阶段一致率、稀有标签数量、离线更新数、样本抽取量和入选检查点。用独立开发种子的冻结学生检查是否实际采木、制具、进食、适时封顶以及存活。闭环结果用于选点；单步准确率用于排查材料缺失、反复转圈、只会前进或过早挖坑。数据缺口交 2 号补采。

### 7.5 任务三：有明确双上限的 DAgger

取得第 4 节分配的步数与局数后，以本轮 BC 初始化。混合执行可从 `beta=0.5` 开始，依据实际预算和错误覆盖逐轮降到 `0.25`、`0.125`。标签来自本轮新老师，优先保留由学生执行访问到的失败和恢复状态。逐轮记录学生实际出手比例、和老师的动作分歧、失败案例及修复前后的冻结评测。

当前 CLI 的 `--steps` 是**每环境决策步数**，没有联合局数开关。3 号在负责的 `mc_rl/imitation.py` 为 DAgger 落实跨轮双上限和断点记录，或用该模块的有界入口运行。采样方在发出动作时记决策，同时为未结算动作保留局数余量；耗尽任一额度即停。预算不足时缩减轮数或窗口，保存累计样本、批次日志与最后权重。每轮向 4 号回填真实用量及剩余额度。

交接 `runs/dagger/route3_fresh/bc.pt`、新 BC 检查点、配置与数据哈希、两阶段的同口径冻结结果、预算流水及已知失败。旧权重和旧 DAgger 数据均不进入本轮初始化。

### 7.6 任务四：训练看板和最终报告

3号是最终 `report.pdf` 和 `dashboard.html` 的唯一编辑者。其他人只提供交接材料，不直接修改报告。

使用真实日志生成训练看板，命令示例：

```bash
python scripts/mcrl.py dashboard \
  --runs 'runs/*' --evals 'runs/eval/*.json' \
  --out deliverables/dashboard.html
```

如实际目录结构不同，只调整输入 glob，不修改看板程序。最终报告至少包含：

1. 方法：说明选择路线3的理由，以及白天基线、老师策略、BC、DAgger、GAE、PPO损失和持续BC损失的关键实现。
2. 训练配置：网络结构、超参数、课程设置、种子、实际训练决策步数和局数。按第 4 节单列本轮的离线更新、示范、计费训练和冻结评测规模。
3. 结果：三个基线、BC或DAgger、DAPG和消融的中位存活步数、10种子明细、成功种子数及学习曲线。
4. 消融：在尽量相同的训练步数、种子和结构下，说明关闭学习组件后中位数是否下降。
5. 技能：使用2号证据展示技能类里程碑、完成种子数、首次完成时刻和得分表截图；不得把纯计时里程碑当技能。
6. 失败分析：按规定死因分类，并使用回放解释至少一个失败案例。
7. 局限性：说明未稳定学会的技能、泛化不足、训练预算和环境限制。

报告中的关键数值必须能追溯到 JSON、日志或回放，不得手工编造。若模型未学会火把或其他进阶技能，应如实说明，不得删去该项。

### 7.7 验收标准

- `bc_step` 返回有限的 Python float。
- 训练过程中无 NaN 或 Inf。
- BC 的训练损失总体下降。
- DAgger 在双上限内交付检查点和实际采样记录，说明轮数与停止原因。
- 最终检查点能够被4号的 PPO 初始化逻辑加载。
- 交接说明包含模型结构、训练参数、示范路径和最佳检查点路径。
- `dashboard.html` 可打开，曲线来源路径明确。
- `report.pdf` 覆盖老师建议的七部分，并包含40分生存、40分技能对应证据。

### 7.8 交给4号和1号的产物

```text
runs/dagger/route3_fresh/bc.pt
runs/bc/route3_fresh/ 中的训练历史和 BC 权重
runs/dagger/route3_fresh/ 中的 DAgger 历史、预算流水和开发集结果
deliverables/dashboard.html
deliverables/report.pdf
handoff/agent3.md
mc_rl/imitation.py 对应的提交或 commit hash
```

4号只读取报告和模仿学习产物制作展示，不修改 `imitation.py` 或报告；1号只把最终 `report.pdf` 和 `dashboard.html` 复制到提交包。

## 8. 4号 Agent 提示词：有界 DAPG、消融与展示

你负责维护唯一训练总账，验证 PPO 数学，用本轮 DAgger 初始化并训练冻结的学生。留出足够的基础技能练习，按闭环表现选权重，给 1 号交付能直接加载的检查点和同口径消融。

### 8.1 负责范围

4号 Agent 独占：

```text
mc_rl/ppo.py
runs/dapg/
weights/best.pt
presentation/
deliverables/pre.pptx
handoff/agent4.md
```

不得修改 `agents.py`、`expert.py` 或 `imitation.py`。

### 8.2 输入

- 原始作业说明；
- 3 号交付的 `runs/dagger/route3_fresh/bc.pt`、数据与权重哈希、开发集证据及 DAgger 预算流水；
- PPO 现有训练循环、模型和动作掩码，只读。
- 1号最终评测结果、2号技能证据和3号最终报告，用于课堂展示。

### 8.3 任务一：实现 GAE

保持函数签名不变。按时间倒序计算：

```text
delta_t = reward_t + gamma * next_value * (1 - done_t) - value_t
advantage_t = delta_t + gamma * lambda * (1 - done_t) * advantage_(t+1)
return_t = advantage_t + value_t
```

关键要求：

- 最后一步的 `next_value` 使用 `last_value`；
- 向前移动后使用 `values[t]` 作为下一轮的 `next_value`；
- `done[t] = 1` 时同时切断价值自举和优势递推；
- 返回与输入长度相同的 `float32` 数组。

### 8.4 任务二：实现 PPO 损失

损失应包含：

```text
总损失 = 策略损失 + vf_coef * 价值损失 - ent_coef * 熵 + bc_coef * 模仿损失
```

实现要点：

1. 从已掩码的 logits 构造动作分布。
2. 计算新动作 log probability 和 `ratio = exp(new_logp - old_logp)`。
3. 策略损失使用原目标和裁剪目标两者的较小值。
4. 价值损失使用预测价值和 return 的 MSE。
5. 熵只统计合法动作；不得让非法动作影响熵奖励。
6. `labels >= 0` 的样本才参与 BC 交叉熵。
7. minibatch 多于1个样本时才能用标准差标准化优势；单样本不得除以 std。
8. 统计字典至少返回：`pg_loss`、`vf_loss`、`entropy`、`approx_kl`、`clip_frac`；存在模仿项时还要有 `bc_loss` 和 `bc_acc`。

### 8.5 任务三：数学、动作接口与有界冒烟

先运行 `python -m unittest tests.test_mc_rl.PPOMathTest`，检查 GAE、单样本 PPO 损失、动作掩码和持续模仿项。用冻结前向或固定动作验证接口。包含实际 PPO 更新的 Mock 冒烟使用第 4 节机动额度，并把决策和局数记入总账。验收双上限、并行、崩溃和续跑的计数后再启动在线主训练。

### 8.6 任务四：DAPG 主训练与选点

只从本轮 DAgger 权重初始化。从第 4 节余额为本次运行写入 `train_ppo` 的 `cfg["total_ticks"]` 和 `cfg["max_episodes"]`。当前 CLI 没有 `--max-episodes`，用受控调用传入两个值，并在 `mc_rl/ppo.py` 验证上限；默认 CLI 的全额运行参数不可用于联合预算。低并发起步，记录配置、种子、每次实际发出的决策、所有结算局、停止理由、最佳和最后检查点。

以 PPO + 非零持续 BC 项完成主训练，教师标签来自本轮新老师。课程给采木、合成、工具、狩猎、进食和庇护留出有效样本，使用全天任务练习阶段切换；在基础链有证据后按余量采样 `torch`。同时记录各任务实际局数和决策数，避免长全天局占据大部分采样。课程任务得分表沿用原版。

保留关键训练日志，包括策略和价值损失、熵、KL、clip fraction、BC 损失和系数、课程和逐任务成功。用独立开发种子的冻结学生选最终权重。综合看生存稳定性、采木与工具、实际进食、黄昏三格封顶、进阶复现及死因，核查过早挖坑或只靠持续直行的情况。向 1 号交付本轮 `weights/best.pt` 及其哈希、配置、验证和预算结果。

### 8.7 任务五：消融与证据

优先比较冻结 DAgger、最终 DAPG 和同协议随机合法宏动作。冻结初始化对照检验 DAPG 微调的贡献，随机合法动作对照检验学习组件带来的收益。若预分配预算够，再从同一 DAgger 初始化训练 `bc_coef=0` 的 PPO 对照，并与 DAPG 尽量匹配训练规模、种子、结构和评测入口。该训练要计入总账，其冻结评测单列。只完成初始化对照时，报告可验证的微调效果，并注明持续 BC 的独立贡献尚未验证。

### 8.8 任务六：课堂展示

4号是 `pre.pptx` 和答辩提纲的唯一编辑者。PPT必须使用最终真实结果，至少包含：

1. 问题定义、路线3选择理由和完整流程。
2. 四人分工及5个TODO的关键实现，不展示大段源码。
3. GAE、PPO裁剪损失、BC类别权重、DAgger和持续模仿损失的核心逻辑。
4. 训练配置、网络结构、课程和训练预算。
5. 三个基线、BC或DAgger、DAPG和消融的结果对比。
6. 10种子生存稳定性、技能多种子复现、火把等未学会技能的如实说明。
7. 成功回放、失败回放、死因、局限性和下一步改进。

展示前至少组织一次全员模拟答辩。每位成员都应能回答自己模块的问题；4号整理 `presentation/qa.md`，至少准备以下问题：

- 为什么选择路线3而不是纯PPO或纯模仿学习；
- DAgger解决什么分布偏移问题；
- 为什么BC需要类别权重；
- `done` 如何影响GAE；
- PPO裁剪、动作掩码和熵如何计算；
- 持续BC损失是否真的有贡献，消融证据是什么；
- 为什么不能只挖坑过夜；
- 最终策略为什么没有使用特权观测；
- 结果是否在多个种子稳定复现。

### 8.9 验收标准

- PPO 数学测试全部通过。
- 已验证实际训练的双上限及断点重试计量；若运行 Mock PPO，保存检查点和本轮预算记录。
- DAPG 正确读取 `runs/dagger/route3_fresh/bc.pt`，日志能追溯到本轮老师及学生。
- 主训练无 NaN，日志和 checkpoint 完整。
- 最佳模型不是只根据某个简单任务选择，应优先关注 `survive_day`。
- 将最终检查点复制或导出为 `weights/best.pt`，并验证能够通过 `load_checkpoint` 加载。
- `pre.pptx` 覆盖方法、实现、结果、消融、技能和失败分析，且所有数值与最终报告一致。
- `presentation/qa.md` 完整，至少完成一次模拟答辩并记录无法回答的问题。

### 8.10 交给1号和3号的产物

```text
weights/best.pt
runs/dapg/ 中的日志和训练曲线数据
至少一个消融结果
deliverables/pre.pptx
presentation/qa.md
handoff/agent4.md
mc_rl/ppo.py 对应的提交或 commit hash
```

3号使用训练日志和消融结果编写最终报告；1号使用 `best.pt`、`pre.pptx` 和交接说明完成评测与打包。两人都只读4号产物，不修改 `ppo.py`、PPT或权重。

## 9. 统一交接文件模板

每个 Agent 完成后必须创建自己的 `handoff/agentN.md`，使用以下结构：

````markdown
# Agent N 交接说明

## 修改范围
- 修改文件：
- 未修改但读取的关键文件：
- Git 分支与 commit：

## 实现内容
- 完成的 TODO：
- 核心算法或状态机：
- 与原接口保持一致的说明：
- 本轮数据和初始化来源、种子划分、产物哈希：

## 执行命令
```bash
# 按真实顺序列出运行过的命令
```

## 验收结果
- 测试通过情况：
- 关键数值：
- 已知失败或限制：
- 本轮预算记录、已分配与实际使用的决策及局数、停止原因：

## 交付产物
- 文件路径：
- 文件用途：
- 下游 Agent 应如何加载：

## 下游注意事项
- 必须保持的参数或模型结构：
- 不能假设的内容：
- 如果加载失败应先检查什么：
````

不得写“测试已通过”而不提供命令和结果摘要；不得写“权重在目录里”而不提供确切路径。

## 10. 集成检查清单

### 10.1 不启动 Minecraft 的检查

```bash
python -m unittest tests.test_survival
python -m unittest tests.test_mc_rl.ScoreTableTest tests.test_mc_rl.MacroTest tests.test_mc_rl.TaskEnvTest tests.test_mc_rl.AgentInterfaceTest tests.test_mc_rl.PPOMathTest tests.test_mc_rl.CurriculumTest tests.test_mc_rl.LearningTest.test_policy_agent_matches_eval_interface
python -c "from submission import agent; print(callable(agent))"
```

最后一项在 4 号交付冻结权重后执行。路线 3 的测试要求保留。`LearningTest.test_bc_then_ppo_smoke` 会执行真实参数更新和 Mock 交互，单独列入第 4 节机动额度，由 4 号在有界执行条件下运行并记录。可选自创任务测试按课程规定跳过。需要输出课程表时用 `python scripts/mcrl.py tables --out <输出目录>`。

### 10.2 真实环境检查

```bash
export JAVA_HOME="$CONDA_PREFIX"
export PATH="$JAVA_HOME/bin:$PATH"
```

确认真实环境能够 reset，然后按顺序完成：

1. 三个基线可与老师开发并行；
2. 新老师示范采集，核对标准观测、全天覆盖及关键技能标签；
3. 本轮随机初始化的 BC 与冻结开发验证；
4. 有界 DAgger，回填联合预算；
5. 有界 DAPG，按冻结开发评估选权重；
6. 冻结消融，有明确额度时追加训练型消融；
7. CLI固定10种子评测并使用 `--record` 生成回放；
8. 正式 `evaluate(agent)` 固定10种子评测；
9. 技能与死因证据；
10. dashboard、报告、PPT和模拟答辩。

固定种子为 `11, 23, 47, 83, 149, 211, 307, 401, 503, 607`。正式评测不生成回放，回放必须来自CLI的 `--record`。

回放与看板命令示例：

```bash
python scripts/mcrl.py render \
  --run runs/eval \
  --npz runs/eval/replays/eval_policy_seed11.npz

python scripts/mcrl.py dashboard \
  --runs 'runs/*' --evals 'runs/eval/*.json' \
  --out deliverables/dashboard.html
```

### 10.3 最终结果表建议

| 模型 | 中位存活步数 | 活过一天种子数 | 砍树 | 工作台 | 工具 | 进食 | 庇护 | 主要死因 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| noop |  |  |  |  |  |  |  |  |
| daytime |  |  |  |  |  |  |  |  |
| random_macro |  |  |  |  |  |  |  |  |
| BC 或 DAgger |  |  |  |  |  |  |  |  |
| DAPG |  |  |  |  |  |  |  |  |
| 消融 |  |  |  |  |  |  |  |  |

技能部分另做多种子复现表，不能只在总结果表中打勾：

| 技能类里程碑 | 完成种子数/10 | 首次完成时刻中位数 | 对应回放证据 | 是否稳定复现 |
| --- | ---: | ---: | --- | --- |
| 原木 |  |  |  |  |
| 木板与木棍 |  |  |  |  |
| 工作台与放置 |  |  |  |  |
| 木剑与木镐 |  |  |  |  |
| 狩猎与获得肉 |  |  |  |  |
| 实际进食与留肉 |  |  |  |  |
| 黄昏开始、三格封顶 |  |  |  |  |
| 用木镐采到圆石 |  |  |  |  |
| 获得煤炭 |  |  |  |  |
| 合成火把 |  |  |  |  |
| 放置照明 |  |  |  |  |

另外单列局末饥饿值大于 18 的种子数、合成后的原木库存、挖坑深度和开挖时间。课程技能分与本轮开发目标分别报告。

## 11. 全员必须遵守的注意事项

1. 禁止修改 `survive_day/` 和 `mc_rl/tasks.py`。
2. 特权观测只供训练老师使用。学生网络始终使用标准观测，正式入口的行为决策由冻结网络产生。
3. 正式评测中的环境 reward 恒为0，最终策略不能依赖评测 reward。
4. 训练常用 `action_repeat=8`，正式评测默认是 1。沿用 `MacroAgent` 的节奏补偿，检查关键宏动作在两种入口下的实际效果。
5. 不得用 `survived_day` 判定成功，使用 `survival_steps >= 23800`。
6. 不得只提交最终分数；必须保留基线、消融、技能里程碑和失败分析。
7. 不得只靠挖坑封顶过夜；该方案可能提高生存分，但技能分会很低。
8. `submission.py` 不得写死绝对路径，不得在导入时训练、联网或启动游戏。
9. 权重只提交 `submission.py` 实际使用的文件。
10. 在线真实训练前先完成有界冒烟和数学测试；实际交互更新按第 4 节计量。
11. 禁止关闭怪物、关闭饥饿或开启创造模式。
12. 禁止在评测时读取任务 XML 以外的游戏内存。
13. 禁止抄袭其他同学代码；可以讨论思路，但不能提交高度相同的源码。
14. 本轮策略训练联合预算为 100,000 次决策或 100 局，先到即停。按第 4 节登记各阶段规模；示范采集、三基线和消融评测单列，训练型消融纳入总账。
15. 纯存活计时里程碑不得重复作为技能成果，扩展任务和自创任务不单独加分。

## 12. 完成定义

只有同时满足以下条件，整个小组任务才算完成：

- 路线 3 的五个 TODO 在四个文件中由对应所有者完成并验收；
- 所有路线 3 相关测试通过；
- 三个基线结果完整；
- 新老师示范、本轮随机初始化的 BC、DAgger 与 DAPG 依次交接，最终检查点的初始化与数据可追溯；
- 最终策略能被正式 `evaluate(agent)` 接口加载并跑完10个种子；
- 报告包含方法、配置、基线、消融、技能、死因和局限性；
- 至少一局回放 HTML 和训练 dashboard 可正常打开；
- PPT覆盖方法选择、关键实现、结果对比、消融和失败分析，并完成至少一次模拟答辩；
- 生存、技能、展示三个评分块都有可核验材料；
- 提交包命名为 `组长学号.zip`，顶层目录为学号，内部文件名为英文且结构与作业说明一致；
- 在线训练双上限、停训记录及示范、离线、基线和消融的实际规模已写入报告；
- 没有人修改其他人的独占文件或评测规格文件。


## 13. 1号与2号职责边界

1号和2号在早期游戏行为上有部分相似，但在代码职责、目的和产物上不冲突。

| 对比项 | 1号：白天脚本基线 | 2号：老师生存策略 |
|---|---|---|
| 文件 | `mc_rl/agents.py` | `mc_rl/expert.py` |
| 用途 | 无学习对照组 | 生成模仿学习示范 |
| 观测 | 仅标准观测 | 训练时允许特权观测 |
| 行为范围 | 砍到原木、合成木板/木棍/工作台、随后蹲下 | 完整完成采集、工具、狩猎、进食、庇护和夜间生存 |
| 后续产物 | `daytime.json` | 本轮示范、清单及回放 |
| 下游 | 用于最终基线比较 | 交给3号训练BC/DAgger |
| 是否互相调用 | 否 | 否 |

关键边界是：

### 1 号的 DaytimeScript 保持固定基线

白天基线完成工作台后持续蹲下或保持安全空操作。以下行为由老师示范或由学生学习，不加入白天基线：

- 放置工作台
- 制作木剑、木镐
- 狩猎
- 进食
- 挖洞或建庇护所
- 返回出生点
- 夜间决策

这样才能保证 `daytime` 是一个能力有限的非学习基线。

### 2号实现完整老师

2号的“早期采集、基础合成”只是完整生存技能链的前置阶段。没有原木和工作台，后续工具、狩猎、进食和庇护都无法完成。

2号必须：

- 使用 `expert.py` 已有的 `chop_toward`、`craft_chain` 等技能
- 不调用或复制 `DaytimeScript`
- 不修改 `agents.py`
- 不负责生成 `daytime.json`
- 交付 `runs/demo/route3_fresh/` 的完整全天和独立技能示范

因此，两人可以完全并行工作，也不会产生 Git 文件冲突。准确表述应当是：

> 1号实现“刻意受限的固定基线”；2号实现“用于示范采集的完整老师”。二者早期游戏行为相似，但算法、文件、目的和产物完全独立。

## 14. 依据公开资料加入的轻量优化要求

本节只补强现有路线，不增加新的技术路线、第三方模型或跨人员文件修改。四个 Agent 不需要复现完整 Plan4MC，不引入 MineCLIP、在线大模型、循环网络或新的宏动作，也不额外要求 CNN/MLP 对比。先完成老师指定的 5 个 TODO、测试和正式交付，再做以下小幅优化。

### 14.1 1号：增加一张技能链结果表

除最终存活步数外，1号从已有 JSON 和回放整理以下条件结果：

```text
获得原木 -> 完成木板/木棍 -> 工作台 -> 工具 -> 食物/进食 -> 庇护 -> 活过一天
```

逐项统计完成种子数、首次完成时刻及回放证据，沿用现有评测程序。比较三基线、BC 或 DAgger、DAPG 和预算内的消融。冻结后使用固定 10 个正式种子，训练中用 Mock 或独立开发种子。

### 14.2 2号：在正常示范中加入少量恢复示范

老师策略仍使用现有阶段和基础技能，不改成复杂规划器。真实示范除正常成功流程外，尽量覆盖以下四类恢复状态：

1. 目标树或动物离开视野后重新搜索；
2. 合成材料不足时返回采集，而不是重复无效合成；
3. 临近日落时中止远距离狩猎并转向庇护；
4. 庇护未封闭或饥饿危险时优先补救。

不需要故意执行危险的随机宏动作；可通过不同种子、不同目标方向或小幅视角偏移获得恢复样本。交给 3 号前核对每类动作的分布和事件证据，确认合成、放置、装备、命中、拾肉、进食、封顶和进阶动作是否出现。

### 14.3 3号：DAgger优先收集错误状态

按第 7.5 节的双上限组织 DAgger，混合系数可参考 `0.5 -> 0.25 -> 0.125`。每轮记录：

- 新增样本数；
- 学习策略与老师动作不一致的比例；
- 稀有动作准确率；
- 一个最常见的失败或恢复案例。

优先保留技能切换点和失败前后的状态，例如“已有木材但没有继续合成”“目标丢失后持续空转”“天黑仍在远处探索”。如果示范缺少某类稀有动作，由3号在交接说明中把缺口退回2号补采，3号不得直接修改 `expert.py`。

### 14.4 4号：保持PPO简单稳定

4号不额外更换网络或损失定义，继续使用现有 CNN、分阶段课程、critic warmup、优势标准化、梯度裁剪、目标 KL 和逐步衰减的 BC 损失。主训练日志必须保留：

```text
pg_loss, vf_loss, entropy, approx_kl, clip_frac, bc_loss, bc_acc,
bc_coef, total_ticks, episodes, curriculum_stage, per_task_success
```

若 KL 突然升高、熵很快接近零或任务成功率连续下降，优先降低学习率或停止继续更新，不同时修改网络、奖励和课程。`best.pt` 依据冻结学生的全天表现和技能复现选择。按第 8.7 节先做冻结消融，配对训练消融使用预分配额度。

### 14.5 轻量优化验收

以上优化完成的最低证据为：

- 1号：一张技能链完成种子数表；
- 2号：一张示范动作分布表，并说明是否包含恢复示范；
- 3号：实际 DAgger 各轮的样本数、动作分歧率、稀有动作准确率及双预算流水；
- 4号：最终 DAPG 与冻结消融的同口径结果及完整训练日志，另列实际完成的训练型对照；
- 3号最终把上述内容各用一张表或一段文字放入报告，4号从报告中选取最关键结果放入 PPT。

这些材料全部由现有日志、JSON 和回放生成，不要求新增网页、数据格式或外部依赖。

### 14.6 公开资料依据

- MineRL 2019 竞赛复盘表明，成绩较好的方案普遍使用动作缩减、分层技能和示范数据，因此保留现有宏动作、课程和模仿初始化。
- DAgger 原论文强调收集学习策略实际访问状态上的专家标签，因此只要求3号优先补充错误和恢复状态。
- DAPG及MineRL示范微调工作支持“示范初始化后继续强化学习，并保留模仿约束”，因此继续使用逐步衰减的 BC 损失。
- PPO公开实现建议持续观察 KL、熵、clip fraction、策略损失和价值损失，因此这里只补充日志和异常处理，不扩展复杂算法。

参考链接：

- <https://proceedings.mlr.press/v123/milani20a/milani20a.pdf>
- <https://proceedings.mlr.press/v15/ross11a.html>
- <https://arxiv.org/abs/1709.10087>
- <https://proceedings.mlr.press/v123/scheller20a.html>
- <https://docs.cleanrl.dev/rl-algorithms/ppo/>
