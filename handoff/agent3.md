# Agent 3 交接说明

## 修改范围

- 从 `origin/new@8ddf4cd` 创建本地分支 `agent3-route3-fresh`。训练代码提交为 `a0d345d`，基于实际技能和庇护时点的选点修订为 `d123a46`。
- 负责 `mc_rl/imitation.py`、本轮 BC 和 DAgger 目录、报告源、看板与本交接。原作业、动作掩码、模型、课程和队友文件用于核对接口。
- 远端起点已有 2 号进阶 v3 老师和真实示范，也有 1 号的三类 Mock 基线。1 号的真实基线、4 号 DAPG 与消融、以及 2 号针对最终学生的正式技能证据待接续。

## 实现内容

- `bc_step` 清空梯度、计算带权交叉熵、反传、裁剪梯度并更新参数。原函数签名不变。新入口按示范索引检验 SHA-256、任务、观测形状、掩码合法性及种子隔离。保持旧数据加载与训练接口。
- 学生使用默认 CNN ActorCritic，输入为 61 维标准状态向量、64×64 RGB 和 33 维合法动作掩码。随机初始化的种子为 3303，BC 学习率 0.0003，Adam，批 128，类别平衡指数 0.5，梯度范数上限 1。
- 在线 DAgger 使用新老师的 `Expert.act` 和 `SubprocVecEnv`。三轮的 β 为 0.5、0.25、0.125。每轮以新采样的纠正状态和关键技能标签追加到原训练清单，使用学习率 0.0001 做 3 轮离线更新。同一独立验证集沿用至 DAgger。
- 冻结开发种子为 3811、3812、3813，分别用于 `survive_day`、`tools`、`eat`。在线采样种子为 3840、3841、3842，Mock 冒烟为 3900。正式评测种子由课程规格固定。
- [训练清单](../runs/demo/route3_fresh/train.txt) 29 个文件及 10,083 帧。[验证清单](../runs/demo/route3_fresh/validation.txt) 19 个文件及 4,418 帧。逐文件 SHA-256 与种子见[入选示范索引](../runs/demo/route3_fresh/samples.jsonl)。索引的 SHA-256 为 `b7bba461e5cc4339f717cc8d5feaf3ad6bb7014c4c49ec907c202907f8e0887e`。
- 在线老师文件 SHA-256 为 `ba8b76f0122a0d88d88f52d09cf054233fa1ef57875c7894881d78c71535a1c3`。已有离线示范按各自采集版本追溯。

## 命令

在仓库根目录用 Linux Python 3.8、MineRL 0.4.4、JDK 8、PyTorch 2.4.1 CPU 执行。Windows 本次使用单独的 `minecraft-agent3-route3-runtime` 容器。

```bash
python -c 'from mc_rl.imitation import load_fresh_demos; print(load_fresh_demos("runs/demo/route3_fresh")[2])'
python -c 'from mc_rl.imitation import train_fresh_bc; train_fresh_bc("runs/demo/route3_fresh", "runs/bc/route3_fresh", epochs=12, batch_size=128)'
xvfb-run -a python -c 'from mc_rl.imitation import evaluate_frozen, select_frozen_bc; base="runs/bc/route3_fresh"; jobs=[("survive_day",3811),("tools",3812),("eat",3813)]; [evaluate_frozen(base+"/"+name+".pt", "runs/demo/route3_fresh", base+"/"+name, jobs, workers=2) for name in ("heldout_best","last")]; select_frozen_bc(base)'
python -m unittest tests.test_survival tests.test_mc_rl.ScoreTableTest tests.test_mc_rl.MacroTest tests.test_mc_rl.TaskEnvTest tests.test_mc_rl.AgentInterfaceTest tests.test_mc_rl.PPOMathTest tests.test_mc_rl.CurriculumTest tests.test_mc_rl.LearningTest.test_policy_agent_matches_eval_interface
python -c 'from mc_rl.imitation import run_bounded_dagger; run_bounded_dagger("runs/demo/route3_fresh","runs/bc/route3_fresh/heldout_best.pt","runs/dagger/route3_fresh/smoke",tasks=[["wood","eat"],["tools"]],seeds=[3900],windows=[(8,2),(8,2)],ceilings=(8,2),kind="mock",workers=2,epochs=1)'
xvfb-run -a python -c 'from mc_rl.imitation import run_bounded_dagger; run_bounded_dagger("runs/demo/route3_fresh","runs/bc/route3_fresh/bc.pt","runs/dagger/route3_fresh",tasks=[["survive_day","tools","hunt"],["survive_day","eat","craft"],["survive_day","shelter","torch","wood"]],seeds=[3840,3841,3842],windows=[(650,3),(650,3),(900,4)],ceilings=(2200,10),workers=2,epochs=3)'
xvfb-run -a python -c 'from mc_rl.imitation import evaluate_frozen; d="runs/dagger/route3_fresh"; [evaluate_frozen(d+f"/round_{i:02d}.pt","runs/demo/route3_fresh",d+f"/frozen_round_{i+1}",[("tools",3812)]) for i in range(2)]'
xvfb-run -a python -c 'from mc_rl.imitation import evaluate_frozen; d="runs/dagger/route3_fresh"; evaluate_frozen(d+"/bc.pt","runs/demo/route3_fresh",d+"/development",[("survive_day",3811),("tools",3812),("eat",3813)],workers=2)'
python runs/dagger/route3_fresh/build_dashboard.py
```

## 验收结果

- 课程无训练检查 41 项，39 项通过，PPO 的 GAE 和损失两项因仍是 TODO 跳过。真实 MineRL 重置和固定空操作均成功。最小张量的 `bc_step` 返回有限 Python float，且实际更新权重，裁剪后实测梯度范数 0.0499999，设定上限 0.05。
- 12 轮 BC 累计 948 次更新、120,996 次样本抽取。训练损失 2.281 降至 0.698。验证准确率与稀有准确率之和最高的第 8 轮分别为 58.5% 和 22.0%，最后一轮对应 56.4% 和 20.5%。
- 两份 BC 都在 3811 达到全天阈值，独立工具和进食均为 0 分。第 12 轮达到 23,970 刻、没有过早庇护，经[冻结选点](../runs/bc/route3_fresh/selection.json)用作 DAgger 初始化。选点权重 `runs/bc/route3_fresh/bc.pt` 的 SHA-256 为 `88cc9b17e10f88d98c2ca33dc3d8c27db64fa979718ea3d28bf6e794fcd21ccc`。
- Mock 冒烟实发并计入 8 次决策、2 个窗口截断回合，保留 6 个样本，后续轮次发出 0 次。相同参数续跑后计数仍为 8 次、2 局。详见 [预算流水](../runs/dagger/route3_fresh/smoke/budget.json) 和 [训练日志](../runs/dagger/route3_fresh/smoke/train.log)。
- 固定张量故障注入中，两次立即终止的崩溃计为 2 次决策、2 局并触发局上限。第二个进程发送时断管，数据库仍保留两个待确认的决策和回合预留。测试使用内存账本，没有执行真实游戏或学习更新。
- 真实 DAgger 预分配 2,200 次决策和 10 局，与 Mock 冒烟合计预分配 2,208 次、12 局。主训练和消融使用 4 号联合账的剩余预算。
- 真实 DAgger 实际计 2,101 次决策、9 局，其中正常结算 7 局，按窗口截断计入 2 局。三轮分别新增 343、385、590 个样本。第三轮先达到该轮 4 局上限，合计计划完成后保留 99 次决策、1 局。9 个计入回合里 8 个是 3840、1 个是 3841；3842 未发决策。7 个完整结算有 6 个溺水。参见 [真实预算](../runs/dagger/route3_fresh/budget.json)、[逐局流水](../runs/dagger/route3_fresh/episodes.jsonl)和[训练日志](../runs/dagger/route3_fresh/train.log)。
- 计入 Mock 冒烟后，本阶段实际消耗 **2,109 次决策、11 局**。从项目总上限扣除此阶段后为 **97,891 次决策、89 局**，4 号还需扣除其余已发生的计费运行。DAgger 离线部分为 771 次更新、97,914 次样本抽取。
- 最终 DAgger 的验证稀有动作准确率为 23.5%，高于 BC 初始权重的 20.5%。冻结全天在 3811 刻数由 BC 的 23,970 降到 15,576，DAgger 首次在第 112 刻获得原木，死因为夜间怪物。工具和进食在相同种子仍是 0 分。11 局冻结开发评测共 8,725 次决策，独立于训练预算。详见[最终冻结结果](../runs/dagger/route3_fresh/development/development.json)和[全天回放](../runs/dagger/route3_fresh/development/replays/survive_day_3811.html)。

## 产物和下游使用

- [BC 逐轮日志](../runs/bc/route3_fresh/bc_history.json)含全动作、稀有动作、每动作和每任务准确率。
- [阶段看板](../deliverables/dashboard.html)列出开发小样本、回放和 DAgger 的采样记录。[阶段 PDF](../runs/dagger/route3_fresh/progress_report.pdf)与[报告源文件](../deliverables/report_source.md)供后续更新为正式版。
- 给 2 号的示范缺口为完整的成功进食、实际三格封顶及火把链。训练集中 `eat` 有 4 次、`seal_above` 5 次、`craft_torch` 和 `place_torch` 各 2 次，优先补录有消费或放置反馈的正例，以及早期挖掘机会出现时正确继续采集的对照轨迹。
- 续跑时复用原目录、老师与初始化哈希及双上限。先读 `budget.sqlite` 和 `budget.json` 核对用量。已经预留但无法确认执行结果的动作按保守口径计入，已开始但未结算的回合计为中断。窗口截断也占一局。
- 4 号使用 [真实 DAgger 权重](../runs/dagger/route3_fresh/bc.pt)。已通过 `load_checkpoint(path, "cpu", upgrade=True)` 并确认全部参数有限，模型配置为 `cnn`、61 维状态、33 个动作。SHA-256 为 `28e9e84b5eecf2b7eb02e751095e0135e1ff95efbb030585a82002b820cc9a58`。Mock 的同名权重位于 `smoke/`，只用于接口和预算检查。
- BC 与 DAgger 的 MineRL 开发成绩只用于选点与诊断。正式评测独立按 1 号的入口完成，正式报告需要真实基线、DAPG、消融和最终技能证据。
