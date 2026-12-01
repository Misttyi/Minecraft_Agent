# 4号 Agent 交接说明：DAPG与消融（2026-12-01）

## 1. 接手前先看结论

**两组真实Minecraft训练均已正常结束，当前没有训练进程需要继续等待。** 主训练于北京时间约18:08结束，消融于约20:01结束；均因达到各自47个结算局上限停止，未因错误退出。

**当前权重是待评测候选，不是已经证明达标的最终模型。** 策略偏向庇护、生存，采集、合成、狩猎、进食和火把技能不足；微调后还出现了示范行为遗忘。固定10种子正式评测、最终技能核验和最终PPT尚未完成。

后续不要直接重跑PPO。联合策略预算台账已到99局，即使决策数未达10万，也不能据此重新申请一整轮训练。

本文替代此前“缺wheel”“训练正在进行”等历史版本。全部项目路径均相对于团队仓库根目录。

## 2. 代码、版本与修改边界

- 仓库：Misttyi/Minecraft_Agent。
- 当前本地分支：`agent4-dapg`。
- 上游3号完整交付：`origin/agent3-imitation`，提交 `0b7d72a`。
- 4号实现提交：`37f1ff1`。
- 训练结果及本次交接说明的提交号，以用户后续实际提交为准；不要把实现提交号误写成所有结果均已推送。
- 框架：团队旧版，CNN输入64×64 RGB、61维向量、33个宏动作。
- 没有迁移整个工程到课程v1.2.0；最终提交前需验证课程版本兼容性。

4号算法修改仅在 `mc_rl/ppo.py`：
- 实现 `compute_gae` 和 `ppo_loss`，保持函数签名。
- 处理合法动作熵、有效专家标签、优势标准化和单样本更新。
- 保留框架的价值头预热、奖励归一化、梯度裁剪及目标KL提前停止。
- 修正预算计数：每次发出环境step记一次决策，另记底层游戏刻。
- 增加100局默认上限及异步在途请求的局数预留，避免并发超额。
- 损失或梯度出现NaN/Inf时停止。
- 保存预算总结及每次更新的指标。

新增辅助工具在 `presentation/`，用途见第8节。未修改队友的 `agents.py`、`expert.py`、`imitation.py`，也未修改模型、宏动作、特征、原测试、`survive_day/` 或 `mc_rl/tasks.py`。

## 3. 初始化与模型产物

两组均从3号的真实DAgger权重初始化，**没有使用mock训练权重**：

```text
runs/dagger/bc.pt
SHA256: 96c93a245b3112e673aa2fa0c832c0a3e0ec68e984672949aa69b877d5626af3
```

| 文件 | 用途 | 注意 |
| --- | --- | --- |
| `weights/best.pt` | 给1号的DAPG候选权重 | 与主训练best.pt逐字节相同 |
| `runs/dapg/main/best.pt` | 主训练按既定规则选出的候选 | 第78次更新对应采样前的策略权重 |
| `runs/dapg/no_bc/best.pt` | 无持续BC的消融候选 | 第27次更新、记录累计13824次决策 |
| `runs/dapg/main/last.pt` | 主训练最后权重 | 本机备份，不必入库 |
| `runs/dapg/no_bc/last.pt` | 消融最后权重 | 本机备份，不必入库 |

最佳候选SHA256：

```text
weights/best.pt 与 runs/dapg/main/best.pt:
83e674aa9372a09fa9178ad335b6ff1f0f442422c0514503fe7d7c873de118ba

runs/dapg/no_bc/best.pt:
330a29561305bd42ed5e1f57763e4c08afcfe5ec8e3a72847e0ecc72299225d4
```

“best”的含义：沿用训练器的 `selection_score`，在已有至少3局 `survive_day` 结果后，比较该任务近期训练平均分；并非根据独立正式评测或完整技能链选择。

这些训练平均值包含训练期间不同策略产生的回合。不能把某组累计成功率当成best.pt自身的独立成功率；两组best.pt也不是相同训练步数的检查点。

## 4. 实际预算：以这里为准

| 环节 | 策略决策次数 | 已结算局数 | 说明 |
| --- | ---: | ---: | --- |
| 上游真实DAgger | 2400 | 5 | 3号交付 |
| 真实GPU通道预检 | 32 | 0 | 保守计入策略预算 |
| DAPG主训练 | 38755 | 47 | 78次更新，局数上限停止 |
| 无BC消融 | 36074 | 47 | 71次更新，局数上限停止 |
| **合计** | **77261** | **99** | 小于10万决策及100局上限 |

- 名义剩余22739次决策，但局数仅剩1局；预算为“先到即停”，不能只看步数。
- 两组各分配48784次决策、47局。因为各自先达到局数上限，实际决策次数不同。
- 主训练底层游戏刻646859；消融569002。**游戏刻不是策略决策次数。**
- 离线BC不产生新的环境交互。老师示范采集单列，按课程口径处理。
- 原版MineRL及课程入口各一次reset/no-op启动检查、mock诊断和单元测试单列为运行时验证；未把mock成绩当真实训练结果。
- 精确台账：`runs/dapg/pipeline_status.json`、两组 `budget_summary.json`、`evidence/agent4/real_gpu_preflight.json`。
- “每组都可重新跑10万步”以及“消融评测豁免等于消融训练豁免”均不采用。

## 5. 训练设置与公平性边界

两组相同的设置：

| 参数 | 实际值 |
| --- | --- |
| 初始化 | 同一真实DAgger检查点，SHA256见上 |
| 学习器 | Windows Python3.12，PyTorch2.7.1+cu128，RTX5070 Laptop GPU |
| 游戏端 | WSL Ubuntu、Python3.8.20、JDK8、MineRL0.4.4+local.1 |
| 环境数 | 2，串行完成两组实验，没有同时开四个游戏 |
| 训练种子 | 1000–1999；调度seed=0 |
| 动作重复 | 8 |
| rollout_steps / minibatch / epochs | 256 / 256 / 4 |
| lr / gamma / lambda / clip | 1e-4 / 0.99 / 0.95 / 0.2 |
| entropy系数 / value系数 | 0.01 / 0.5 |
| 梯度范数上限 / target_kl | 0.5 / 0.03 |
| 价值头预热 | 前3次更新，仅训练价值头 |
| 课程 | staged=True，**start_stage=3** |
| checkpoint | 每次更新保存last.pt |

唯一主动改变的训练配置为：
- 主训练：`bc_coef=0.5`，非预热更新后乘 `bc_decay=0.98`；
- 消融：`bc_coef=0`。

两组配置差异已在 `training_comparison.json` 核对。但同种子不保证异步调度和轨迹相同，且实际训练步数、任务组成不同，不能仅用训练均分严格证明BC带来因果提升。

**课程起点是本次设计的重要不足。** 从阶段3开始的理由是已有BC/DAgger初始化，希望有限局数内覆盖生存任务；但未先用真实技能成功率验证采集、合成前置能力。主训练47局中，生存/日落/庇护共38局，约81%，基础技能练习不足。报告应明确披露此选择，不将其描述为已验证的最优课程。

## 6. 已有结果与已确认问题

### 6.1 训练回合统计，非正式评测

| 任务 | DAPG成功/局数 | 无BC成功/局数 |
| --- | --- | --- |
| wood | 0/3 | 0/1 |
| craft | 0/1 | 1/6 |
| tools | 无已结算回合 | 0/1 |
| hunt | 0/3 | 0/2 |
| eat | 0/1 | 0/2 |
| shelter | 3/3 | 0/2 |
| nightfall | 7/7 | 7/11 |
| survive_day | 17/28 | 12/21 |
| torch | 0/1 | 0/1 |

DAPG的survive_day训练平均任务分57.86，中位存活23977游戏刻；无BC分别56.43、23976。以上都是不同训练种子、不同训练阶段策略的混合统计，**不能写成固定10种子上的正式中位数或成功率**。

末行 `score 30.4` 是已出现任务的平均分再取平均，不是课程作业30.4分。日志 `task:分数/成功比例` 统计该任务最近最多50个结束回合，没有新回合时会重复显示。

### 6.2 同一示范验证集上的遗忘诊断

在3号提供的相同512条示范观测（第10、30个256样本块，编号从0开始）上，重新推理得到：

| 模型 | 总体动作准确率 | 稀有动作准确率 |
| --- | ---: | ---: |
| 真实DAgger初始化 | 73.44% | 50.00% |
| DAPG best.pt | 33.01% | 9.62% |
| 无BC best.pt | 64.84% | 26.92% |

这不是游戏成功率；但结合真实任务失败，说明主训练模型存在明显的示范行为遗忘。不能声称“加入BC后各方面均优于无BC”。两组best.pt所处训练步数不同，也需要谨慎比较。

### 6.3 问题定位

1. **奖励目标与技能完整性不一致。** 生存计时里程碑无需先砍树合成，绕过技能链也能获得较高任务分。某段80分生存回放结束时原木、工作台、工具、肉、火把均为0。
2. **基础任务采样不足。** 主训练木材3局、合成1局，且都失败；不少采集/狩猎任务实际挖到了泥土。
3. **持续BC约束不足以保住原有技能。** 当前实现只对本批访问状态的在线专家标签计算普通交叉熵，没有历史示范回放，也未延续离线BC类别权重。这是训练设计限制，不等于GAE数学测试失败。
4. **示范覆盖有短板。** 原始8520条示范中eat仅1条，craft_torch/place_torch均为0；512条验证样本也未覆盖进食、木镐、封顶和火把等类别。验证准确率不能替代技能验收。
5. **best选择只关注生存任务训练分。** 尚未综合技能完成度或独立验证种子，不保证整体能力最佳。

已向用户提供给2号的补采提示词。2号应在自己的文件范围修复专家并补充真实采集、合成、工具、狩猎和进食示范；这些修复数据尚未纳入本次训练。4号没有擅自修改2/3号算法。

## 7. 环境安装与验证

3号提供的本地预构建wheel已经安装成功，**当前不再缺MineRL安装包**。没有从零编译MineRL。

```text
minerl-0.4.4+local.1-cp38-cp38-linux_x86_64.whl
SHA256: b03916a7d309586f2c02ee18500f4afe72eef37e83cf21a5cab15a92ea1b4a40

minerl-0.4.4-build-materials.zip
SHA256: 125b410dd18b7f6d9b20c1e02fe6d6e7a6a027854301804c3a082a7a0e6c0e22
```

外层及材料包内校验均通过，依照3号清单安装依赖，`pip check`通过。游戏环境位于本机WSL的 `/opt/minecraft-agent4/env38`，NumPy1.23.5、Gym0.17.3；系统图形库、Xvfb及JDK8已配置。

为兼顾RTX5070与旧Python，采用**训练专用**本地进程通道：
- Windows新Python/PyTorch运行CUDA网络；
- WSL Python3.8运行原有 `TaskEnv`、老师及Minecraft；
- 复用 `mc_rl.vec_env._worker`，没有更改任务奖励或评测规格；
- 只给学习器返回标准vec/pov/mask和训练用老师动作标签，不把特权状态拼入学生输入；
- 最终PolicyAgent推理不依赖此WSL通道。

已通过：
- 原版MineRL真实reset和一步动作；
- 未修改课程环境真实reset和一步动作，pov=[64,64,3]、survival_steps=8、reward=0；
- RTX5070双环境真实预检32步，向量61维、掩码33维，标签和动作合法；
- 全套50项集成测试：49通过、1项可选自创任务跳过；
- 两组真实训练指标有限，未因NaN/Inf终止。

## 8. 文件清单与复跑入口

| 文件/目录 | 用途 |
| --- | --- |
| `presentation/audit_upstream.py` | 校验2号示范、3号权重及预算 |
| `presentation/validate_agent4.py`、`test_agent4.py` | 原测试与4号回归测试 |
| `presentation/install_course_wheel.sh` | 校验并安装已知官方/3号本地wheel |
| `presentation/real_env_smoke38.py` | Linux Python3.8课程环境启动检查 |
| `presentation/preflight_real_gpu.py` | 双WSL环境与GPU小规模真实验证 |
| `presentation/wsl_worker38.py`、`wsl_vec_env.py` | 训练专用跨Python环境通道 |
| `presentation/train_agent4.py` | 单组训练、预算校验、日志与模型输入清单 |
| `presentation/run_experiments.py` | 本次主训练/消融串行管线 |
| `presentation/summarize_experiments.py` | 从已完成日志生成训练对照统计 |
| `presentation/finalize_agent4.py` | 生成交接包和4号训练看板 |
| `evidence/agent4/` | 审计、真实启动、预检、训练统计及看板 |
| `runs/dapg/main/`、`no_bc/` | 两组完整配置、指标、逐局记录与检查点 |

在项目根目录、激活有PyTorch及NumPy的学习器环境后，可运行以下**非训练**命令：

```bash
python presentation/audit_upstream.py --device cuda
python presentation/validate_agent4.py
python presentation/summarize_experiments.py
```

validate会创建临时mock回合并覆盖本机验证结果JSON，不会重跑真实训练。

本次真实训练的实际入口参数如下，**仅作为复现实验记录，不代表当前允许再次执行**：

```bash
python presentation/train_agent4.py --backend wsl --env minerl \
  --run runs/dapg/main --mode dapg \
  --used-decisions 2432 --used-episodes 5 \
  --decision-budget 48784 --episode-budget 47 \
  --num-envs 2 --device cuda --seed 0 --start-stage 3

python presentation/train_agent4.py --backend wsl --env minerl \
  --run runs/dapg/no_bc --mode ablation \
  --used-decisions 41187 --used-episodes 52 \
  --decision-budget 48784 --episode-budget 47 \
  --num-envs 2 --device cuda --seed 0 --start-stage 3
```

已有run目录时入口会拒绝混写。WSL适配器路径针对当前Windows/Ubuntu安装；换机器需检查解释器、发行版和工程路径，不要照抄其他成员电脑的绝对路径。

检查点当前支持权重热启动，**不支持完整断点续训**：未保存优化器、奖励归一化、课程进度、随机数和Minecraft世界状态。中断后不得把热启动描述为精确续训，必须累计已有预算。

## 9. 给1号：评测和格式兼容

当前团队框架内加载候选：

```python
from mc_rl.models import load_checkpoint
model, extra = load_checkpoint("weights/best.pt", device="cpu")
```

当前模型配置为 `arch=cnn, vec_dim=61, num_actions=33`。在团队框架内可复用原有 `PolicyAgent`；本次权重已实际加载验证。但这不等于已在助教最新发布包中通过最终导入验收。

课程v1.2.0的CNN层键名及新增向量特征存在差异。3号已提供转换工具；如采用新版，先输出到新文件，不能直接覆盖旧格式候选：

```bash
python deliverables/export_course_checkpoint.py \
  weights/best.pt weights/best_course_v1.2.0.pt
```

**上述最终候选的课程格式转换与新版加载等价性尚未执行。** 转换后需在独立、未修改的课程v1.2.0框架中验证加载、输出及正式接口，不能仅改文件名。

建议1号用一致协议比较真实DAgger、DAPG、无BC候选；固定评测种子：
`11,23,47,83,149,211,307,401,503,607`。

- 使用课程正式 `evaluate(agent)` 接口验收；CLI用于对应版本模型的自测与回放。
- 成功以存活至少23800游戏刻且角色存活为准，不依赖几乎恒False的 `survived_day`。
- 训练 `action_repeat=8`，正式评测默认1；沿用框架宏动作展开，不重复补偿。
- 最终仅标准观测，导入submission时不启动游戏、训练或联网。
- 给主模型与消融使用不同结果文件，避免覆盖。
- 在正式结果出来前，不把候选称为“最终最佳成绩模型”。

## 10. 给2号、3号：证据与报告边界

2号：请针对基础技能补采，并在1号交付最终策略回放后核验库存、装备、饥饿变化和里程碑。动作尝试次数不等于技能完成；纯计时项不重复算技能。

3号：使用两组目录下的：
`config.json`、`input_manifest.json`、`budget_summary.json`、`metrics.jsonl`、`episodes.jsonl`、`log.txt`；
汇总证据在 `evidence/agent4/training_comparison.json`、`.md`、`ppo_dashboard.html`。

注意指标口径：
- ticks/decision_steps是累计策略决策，game_ticks是底层游戏刻。
- eps是已结束的训练任务局，不是成功局。
- 日志bc是本批老师动作准确率，不是BC损失系数。
- 前3轮value_only=1，策略/BC指标0为占位；无BC组bc指标0表示未计算，不能解释成真实模仿准确率0。
- 保留两组实际步数、局数与任务组成差异；不能只用训练均分得出“BC一定提高最终成绩”的结论。
- 任务内0–100分不直接等于课程评分。
- 本次问题应作为真实失败分析保留，不能删去零技能或把训练回放当正式评测。

本机保留的训练回放包括：
- `runs/dapg/main/replays/u0005_nightfall_55.npz`
- `runs/dapg/main/replays/u0059_survive_day_80.npz`
- `runs/dapg/no_bc/replays/u0005_nightfall_65.npz`
- `runs/dapg/no_bc/replays/u0070_nightfall_55.npz`

这些回放未包含在之前的25项暂存清单中，**不能假设GitHub已有**；如报告需要，请另行交付。它们都是训练期间策略的轨迹，不一定由最终best.pt产生，也不能替代1号对同一候选生成的正式对照回放。

## 11. 尚未完成与修正方向

已完成：4号两个TODO、预算修正、测试、GPU/真实环境验证、一次DAPG与一次无BC消融、日志和候选导出。

仍未完成：
1. 正式固定10种子评测及最终技能核验；
2. 最终候选在课程v1.2.0框架中的转换与加载验收；
3. 2号补采后的技能修复，以及修复候选的独立验证；
4. 3号最终报告和总看板；
5. 根据最终真实结果制作pre.pptx、答辩提纲定稿并进行全员模拟答辩。

建议先保留原始结果作为基线，补齐真实技能示范，再评估小幅离线模仿修复；额外在线训练须先明确课程预算口径或取得助教允许。不得自行修改评测规格来解决技能不足。

后续交接顺序：
4号候选及日志 → 1号统一评测 → 2号技能/死因核验 → 3号更新报告 → 4号最终展示 → 1号打包。

## 12. GitHub与课程提交提醒

- 本文及结果可以提交到agent4-dapg分支；本次生成文件不自动commit或push。
- 当前Git暂存区已由用户选择了25项训练成果，本次仅重写本交接文件，不改其余暂存内容。
- JSON被仓库.gitignore屏蔽，证据/配置JSON需明确git add -f。
- 不上传MineRL wheel、构建材料大包、Minecraft客户端、WSL/Docker环境、虚拟环境或缓存。
- GitHub协作交接与最终课程ZIP不是同一结构；最终由1号按课程规范打包。
- PPT“每人上传”与文字版“每组上传”的差异仍以课程最新通知为准，不在本交接中擅自决定。
