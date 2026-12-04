# 4 号交接 · PPO、DAPG、消融与答辩

## 修改范围

本次检查在无 Git 元数据的 Windows 工作区进行。4 号原训练固定版本为 [`758e29a`](https://github.com/Misttyi/Minecraft_Agent/blob/758e29ab33d9e6ba5ae0b36b9ab59bec0134c195/handoff/agent4.md)，该版本交接记载算法实现提交为 `37f1ff1`。当前 [`ppo.py`](../mc_rl/ppo.py) 已包含两个数学 TODO 的实现，通过复验后沿用。当前新增材料位于 `runs/dapg/`、`presentation/` 和本交接文件。

## 实现与本地验收

- GAE 从后向前递推，`done` 同时截断价值自举和优势递推，返回同长 `float32` 优势和回报。训练器已对超时截断的末观测单独自举。
- PPO 损失包含裁剪策略目标、价值 MSE、合法动作熵和可选的专家交叉熵。负标签跳过，单样本优势保持原值。训练器保留 3 次价值头预热、梯度裁剪、KL 提前停止和 BC 系数衰减。
- PPO 数学和课程测试共 7 项通过。课程两套测试共 43 项，42 项通过，跳过可选自创任务 1 项。
- 真实 DAgger 权重在本地成功初始化 mock PPO。26 次更新，共 23,859 次决策、214,080 游戏刻，达到 100 局上限后退出。全部 PPO 损失和统计量有限，含正值 BC 损失。mock 课程未到全天生存阶段，保存的 `last.pt` 已验证可重新加载。见 [mock 停训台账](../runs/dapg/mock_dagger_init/budget_summary.json)。
- `handoff/checkpoints/SHA256SUMS` 的 10 个文件均与清单一致。团队格式的 DAgger、DAPG、无持续 BC、v3 和 v4 均已用 `load_checkpoint(device="cpu")` 加载并前向验证，输出 33 个动作和有限价值。独立课程 v1.2.0 转换版的 107 条观测核验沿用 3 号交付记录。见 [两种模型格式与核验文件](checkpoints/README.md)。
- 把原 DAPG 和无持续 BC 权重分别放在临时提交目录，用现有 `submission.py` 成功加载。仅在测试进程内用标准观测 mock 替换环境工厂，实际调用默认 `evaluate(agent)`，两组各跑完固定 10 种子。两组中位数均为 13,902.5 刻，达标均为 0/10。结果供入口诊断。见 [DAPG mock JSON](../runs/dapg/mock_dagger_init/mock_eval_dapg.json) 和 [消融 mock JSON](../runs/dapg/mock_dagger_init/mock_eval_dapg_no_bc.json)。

本地在 `Dofbot_2026` Conda 环境执行了以下命令。

```powershell
python -m unittest -v tests.test_mc_rl.PPOMathTest tests.test_mc_rl.CurriculumTest
python -m unittest -v tests.test_survival tests.test_mc_rl
python scripts/mcrl.py ppo --env mock --run runs/dapg/mock_dagger_init --init handoff/checkpoints/dagger.pt --num-envs 4 --total-ticks 50000 --bc-coef 0.5 --bc-decay 0.98 --lr 0.0001 --device cpu --replay-every 0
python -c "from survive_day import make_env; env=make_env(11, action_repeat=1, strip_reward=True); env.close()"
wsl --list --quiet
```

真实启动命令在导入 MineRL 时失败。本机 WSL 没有 Linux 发行版，工作区没有预编译 wheel。原训练机的已验证运行配置见 [MineRL 环境交接](minerl_environment_v4.md)。

## 原真实训练与消融

两组用同一个 [DAgger 权重](checkpoints/dagger.pt) 初始化。共享参数为两环境、训练种子 1000–1999、调度种子 0、动作重复 8、rollout 256、minibatch 256、4 个 epoch、学习率 1e-4、折扣 0.99、GAE λ 0.95、裁剪 0.2、熵系数 0.01、价值系数 0.5、梯度范数上限 0.5、目标 KL 0.03。分阶段课程从阶段 3 开始，价值头预热 3 次更新。主组持续 BC 从 0.5 开始，每次非预热更新后乘 0.98。对照把持续 BC 系数设为 0。两组各分配 48,784 次决策和 47 个结算局。

| 真实训练 | 更新次数 | 决策次数 | 游戏刻 | 结算局 | 全天生存任务成功局 | 全天生存任务存活中位游戏刻 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| DAPG | 78 | 38,755 | 646,859 | 47 | 17/28 | 23,977 |
| PPO，无持续 BC | 71 | 36,074 | 569,002 | 47 | 12/21 | 23,976 |

两组都因局数上限停训。加上 DAgger 的 2,400 决策与 5 局、真实 GPU 通道预检 32 决策，联合在线训练共 **77,261 决策、99 局**。v3、v4 离线修复新增在线训练 0 局。决定复用原训练与消融，当前没有新增真实训练。原始汇总及权重哈希见 [4 号训练对照](https://raw.githubusercontent.com/Misttyi/Minecraft_Agent/758e29ab33d9e6ba5ae0b36b9ab59bec0134c195/evidence/agent4/training_comparison.json)。

从固定版本恢复了两组全部更新行与逐局记录，并复算各任务成功数、得分均值、生存中位数，均与历史汇总一致。分别核验了 78 和 71 行更新指标，策略损失、价值损失、熵、KL、裁剪比例与 BC 指标均有限。供报告和看板直接使用的本地文件如下。

| 组别 | 逐更新指标 | 逐局记录 | 停训台账 |
| --- | --- | --- | --- |
| DAPG | [metrics.jsonl](../runs/dapg/main/metrics.jsonl) | [episodes.jsonl](../runs/dapg/main/episodes.jsonl) | [budget_summary.json](../runs/dapg/main/budget_summary.json) |
| 无持续 BC | [metrics.jsonl](../runs/dapg/no_bc/metrics.jsonl) | [episodes.jsonl](../runs/dapg/no_bc/episodes.jsonl) | [budget_summary.json](../runs/dapg/no_bc/budget_summary.json) |

本地 [训练对照 JSON](../runs/dapg/training_comparison.json) 包含配置差异和哈希。两组原 `last.pt` 的哈希在该文件中，原交接标记其文件为训练机备份。交付的冻结候选权重在下表。

上表按真实训练期间的 `survive_day` 回合汇总，包含训练过程中的不同策略。主组和对照候选分别对应第 78 和第 27 次更新的采样前策略，检查点记录决策数分别为 38,755 和 13,824。两组实际决策次数和任务组成也有差异。正式比较需要以冻结检查点在相同十种子协议下的结果为依据，报告应列出这些差异。

## 给 1 号的候选与评测口径

| 候选 | 团队格式 | 独立课程 v1.2.0 格式 | 在正式比较中的用途 |
| --- | --- | --- | --- |
| 原 DAgger | [权重](checkpoints/dagger.pt) | [权重](checkpoints/dagger_v1.2.0.pt) | 模仿学习基线及两组初始化 |
| 原 DAPG | [权重](checkpoints/dapg.pt) | [权重](checkpoints/dapg_v1.2.0.pt) | 路线 3 主候选，原训练按全天生存任务选点 |
| 无持续 BC | [权重](checkpoints/dapg_no_bc.pt) | [权重](checkpoints/dapg_no_bc_v1.2.0.pt) | 与原 DAPG 配对的消融 |
| v3 | [权重](../runs/bc/rework_v3/dapg_repair/bc.pt) | [权重](../runs/bc/rework_v3/dapg_repair/bc_v1.2.0.pt) | 原 DAPG 的离线修复，在两个真实开发种子中采木、合成各成功 1 局 |
| v4 | [权重](../runs/bc/rework_v4/bc.pt) | [权重](../runs/bc/rework_v4/bc_v1.2.0.pt) | v3 的追加恢复示范修复，用于验证跨种子表现 |

建议优先排原 DAPG 与无持续 BC 对照，同时保留 DAgger、v3、v4。v3 的改进依据是局部开发结果。v4 在留出集动作一致率为 19.43%，上版为 17.80%。在 2800、2801 的真实工具、狩猎和进食诊断中，两版各任务均为 0/2。见 [v3 对照数据](agent3_rework_v3.md) 和 [v4 阶段报告](../deliverables/report_agent3_rework_v4.md)。

正式评测使用标准观测、确定性策略和默认动作重复 1，种子固定为 11、23、47、83、149、211、307、401、503、607。按单局 `survival_steps >= 23800` 计算达标种子数。报告保存每个种子的存活刻数、中位数及达标数，技能和死因由真实回放核验。最终权重由 1 号和 4 号根据真实结果及技能复现共同冻结，随后按目标框架格式放入 `weights/best.pt`。提交入口、三基线、正式结果、回放和打包仍按 [1 号评测交接](agent3_to_agent1_v4.md) 归档。

## 给 3 号和课堂展示的材料

- 报告可使用原真实训练及消融规模、同源初始化、任务采样分布和预算。持续 BC 的贡献以正式配对结果为依据。主训练的生存、日落和庇护合计 38/47 局，基础技能练习有限。现有诊断显示工具、进食与火把仍缺少稳定达成证据。
- [答辩提纲](../presentation/qa.md) 已准备，覆盖方法、五个实现点、训练配置、消融口径、现有真实失败案例、正式材料位置和问答。正式 `pre.pptx` 等十种子结果、回放核验和最终报告后定稿。全员模拟答辩待实际组织。

## 日落、采木和避水候选

经用户授权，在 [策略入口](../mc_rl/agents.py) 增加 `SurvivalPolicyAgent`，并从 [submission.py](../submission.py) 导出 `candidate_agent`。两者共用原权重，其中 `agent` 仍是原 DAPG 入口。该变体在宏动作决策处加行为约束，真实在线训练增量为 0。

- 候选只在估计游戏时钟 `[10800, 12000)` 开始挖庇护坑。已开工的坑可继续封顶，封闭后在坑内停留。庇护作为日落截止任务。白天探索、备木达标后可合成和制作工具。
- 探索按作业的 32 格半径。进入合成前根据已有木板、木棍、工作台及木制工具计算还需转换的原木，并额外预留 3 根。空背包打造工作台、木棍、木剑和木镐需先备 6 根原木。原木库存到 3 时屏蔽会消耗原木的动作。
- 只用标准 RGB 的画面下部判断疑似水面。正前方风险高时避免向前，优先转向画面里水色较少的一侧。氧气下降时尝试转向最近记下的干燥位置并跳游。RGB 规则存在漏检和误判，需要真实水域复验。
- 木制工具完成后，搜索越过工作区 24 格时转回，回到 8 格内继续交由策略选择动作，并保留避水处理。工具后长距离单向移动由 mock 日志发现。
- 回归用例位于 [策略测试](../presentation/test_survival_candidate.py)。封顶、探索、库存保护、工具顺序、进食、识别疑似水面和低氧脱险都覆盖到动作选择层。

使用同一原 DAPG 权重和固定十种子，按默认动作重复 1 调用评测入口，仅在测试进程内使用 mock 环境。原策略 0/10 达标、中位 13,902.5 刻。初版日落、采木和避水候选 10/10 达标、中位 24,000 刻，10 局均在 10,800 刻开始开挖，完成封顶、走出 32 格、放置工作台并制作木剑和木镐，制作木板后各局原木库存最低均为 3。局内离工作区的最大实测距离为 25.6 格。初版套件测试合计 53 项，52 项通过，跳过可选自创任务 1 项。见 [原策略 mock 结果](../runs/dapg/candidate_mock_agent.json) 与 [初版候选 mock 结果](../runs/dapg/candidate_mock_candidate_agent.json)。

在已经准备好 MineRL 的 Linux 环境中，可以直接用同一冻结检查点跑两个正式口径的结果，无需先放置最终提交权重。项目根目录下执行以下命令。

```bash
xvfb-run -a python - <<'PY'
from mc_rl.agents import PolicyAgent, SurvivalPolicyAgent
from mc_rl.models import load_checkpoint
from survive_day.eval import evaluate, write_report

model, _ = load_checkpoint("handoff/checkpoints/dapg.pt", device="cpu")
for name, cls in (("original", PolicyAgent), ("candidate", SurvivalPolicyAgent)):
    policy = cls(model, device="cpu", deterministic=True)
    report = evaluate(policy)
    write_report(report, f"runs/dapg/dapg_{name}_real.json")
PY
```

实测比较同时检查存活达标数和中位游戏刻。溺水、首次开挖时刻以及探索、库存和后续技能需在同权重的真实回放中核验。课题结果和最终选择以组内正式评测记录为准。

## 候选的基础狩猎和自动进食

装备木剑后，候选根据标准画面中的目标线索搜索、对准并执行按下和松开的攻击宏动作，白天以至少 2 份肉为目标，日程过半后尝试备到 4 份。日落照常转入庇护。食物库存至少 2 份、饥饿值 ≤17 时自动装备并进食。观察到肉减少后结束此次进食，留至少 1 份备用。饥饿值降到 19 便吃的初测局末只有 8 点，阈值取 17 可让一份生肉的 3 点补给得到充分利用。

使用同一检查点、固定十种子和动作重复 1 复跑 mock。每局获得 4 份肉、吃 3 份、留 1 份，30 次进食后库存均至少为 1。各局 24,000 刻时生命为 20、饥饿值为 14。按同一全天轨迹复算，狩猎均分由 0 升至 100，进食由 0 升至 80，全天生存由 90 升至 100，局末饥饿值 ≥10 的 10 分由 0/10 升至 10/10。进食分表的局末饥饿值 ≥18 仍为 0/10。首次进食在约 7,250 刻，独立限时进食任务应单独评估。真实环境中的颜色识别和猎物追踪仍需验证。见 [加入狩猎前](../runs/dapg/candidate_mock_milestones.json) · [新候选逐种子里程碑](../runs/dapg/candidate_meat_mock_milestones.json)。

执行 `python -m unittest -v presentation.test_survival_candidate tests.test_survival tests.test_mc_rl`，56 项中 55 项通过，跳过可选自创任务 1 项。

## 三格封顶与局末饥饿值 18

候选在标准观测确认达到三格深后松开挖掘键，再尝试封顶。两格深时继续开挖。下午备肉目标提高到 5 份，日落前仍缺补给时逐步扩大安全搜索范围。每次进食保留最后 1 份肉。

同一检查点、固定十种子、动作重复 1。两组均在 10,801 刻开挖，10,856 刻记到第三格，10,872 刻封顶。每组 10/10 活到 24,000 刻，全天生存与庇护分表每局均为 100 分，三格深度的 20 分全部获得。

- 标准 mock 每局 4 只动物，每只掉 1 份肉。10 局均获得 4 份、吃 3 份、留 1 份，局末饥饿值为 14，进食分表为 80 分。见 [标准场景](../runs/dapg/candidate_depth3_standard_mock.json)。
- 补给验证场景在测试夹具中额外放一只牛，仍由候选自行搜索和捕获。10 局均获得 5 份、吃 4 份、留 1 份，局末饥饿值为 19，进食分表为 100 分。见 [额外猎物场景](../runs/dapg/candidate_depth3_extra_prey_mock.json)。

当前两项课程套件及候选回归测试共 58 项，57 项通过，跳过可选自创任务 1 项。局末饥饿值达标取决于可获得的食物，三格封顶也需在真实地形中复验。
