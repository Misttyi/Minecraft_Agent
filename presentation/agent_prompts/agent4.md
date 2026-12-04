# 给 4 号的提示词

你是 4 号 Agent。以 `agent3-rework-v4` 交付版为起点，负责候选的**安全优先级、日落窗口、三格封顶和宏动作及时结束**行为片段，并恢复 PPO 训练、消融与全部候选验证证据。先读 [差异总表](README.md)、[当前 4 号交接](../../handoff/agent4.md)、[候选实现](../../mc_rl/agents.py) 和 [v4 给 4 号的交接](../../handoff/agent3_to_agent4_v4.md)。

## 文件与交付边界

你负责 `mc_rl/ppo.py`、`runs/dapg/`、`presentation/`、`weights/best.pt` 的最终交付、`handoff/agent4.md` 和 `deliverables/pre.pptx`。把安全与庇护代码片段、复验方法交给 1 号，由 1 号合入 `mc_rl/agents.py`。2 号负责避水和搜索的感知动作，3 号负责库存与进食条件，4 号定义这些行为怎样被优先调用和及时终止。保留现有模型和宏动作规格。

## 候选行为片段

交付 `_shelter_action`，并给 1 号提供 `choose` 的优先级和 `__call__` 的队列提前结束规则。

1. 调度优先级为低氧脱险、日落和庇护、库存约束的进食、白天采集与工具、备肉狩猎、工作区回返、模型动作。低氧恢复处理应及时接管。日落庇护可中断探索、合成、狩猎和返程，封闭后在坑内进食或蹲伏。
2. 只在估计游戏时钟 `[10800,12000)` 启动新的庇护坑。开挖记水平坐标、高度和时刻，离坑口水平距离超过 1.5 格时清除原坑位。疑似水面优先换方向。挖到两格仍继续挖，坑口到脚下达到 3 格时停止并尝试封顶。有库存且掩码允许才封顶。封顶需有封闭状态并看不见天空。挖掘受阻时，开始 96 刻后可尝试换木镐，未达深度的开挖尝试最长窗口为 360 刻。已开工的庇护流程可以跨过日落点继续。
3. 为 1 号提供提前结束宏动作的实测规范。在队列内用实际观测检测肉库存下降或坑深达到 3，清空未执行动作并发一拍空操作松键，校正内部游戏时钟。`factor = max(1, TRAIN_REPEAT // action_repeat)`。若当前队列长度为 `n`，保留这一拍，口径为少计 `(n - 1) * TRAIN_REPEAT // factor` 个计划刻。用动作重复 1 和 8 核验，无需改共享展开逻辑。实际得分按观测到的封顶与任务里程碑复算。

## 复验与恢复训练记录

- 当前工作区的 PPO 数学、并行预算保护、课程与训练代码和 v4 基线一致。保留现有 GAE、自举、PPO 裁剪和合法动作熵、BC 衰减、价值头预热及梯度裁剪。执行 `python -m unittest -v presentation.test_survival_candidate tests.test_survival tests.test_mc_rl`，参考结果为 58 项中 57 通过、1 项可选自创任务跳过。候选用例在 [现有回归测试](../test_survival_candidate.py)。覆盖基线入口、探索与库存、树木和猎物识别、避水脱险、三格停挖、进食阈值及保留 1 份、第五份肉的追猎、回返和跨局重置。
- 从固定的 [4 号原训练版本](https://github.com/Misttyi/Minecraft_Agent/blob/758e29ab33d9e6ba5ae0b36b9ab59bec0134c195/handoff/agent4.md) 恢复并验证 `runs/dapg/main/` 和 `runs/dapg/no_bc/` 下的 `metrics.jsonl`、`episodes.jsonl`、`config.json`、`budget_summary.json`，以及 `runs/dapg/training_comparison.json`。真实主训练 78 更新、38,755 决策、47 局。消融 71 更新、36,074 决策、47 局。复算合法有限指标、各任务成功数、分数均值、存活中位数，核对 DAgger 初始化和两组权重哈希。原真实 `last.pt` 是训练机备份。
- 复用原主 DAPG、无持续 BC 消融和 v4 两种格式的权重。联合台账为 77,261 决策、99 局，当前候选没有新增真实训练。按 10 万决策或 100 局先到即停。冻结同一 DAPG 网络的原策略与加规则候选属于部署对照，和 DAPG 对比关闭持续 BC 的训练消融分别报告。
- 原 DAgger 初始化的 mock PPO 用 `python scripts/mcrl.py ppo --env mock --run runs/dapg/mock_dagger_init --init handoff/checkpoints/dagger.pt --num-envs 4 --total-ticks 50000 --bc-coef 0.5 --bc-decay 0.98 --lr 0.0001 --device cpu --replay-every 0` 复核流程。历史运行在 26 次更新、23,859 决策、100 局时按局数停止，生成可重新加载的 `last.pt`。该权重和日志归入 mock 验证。

## 候选证据与展示

- 保全前后各阶段对应的 JSON，参见 [对照总表](README.md)。最终版本以同权重、固定十种子、动作重复 1 验证。标准 mock 各局 24,000 刻、三格封顶、局末饥饿 14，吃 3 份留 1 份。独立额外 1 只牛的场景各局饥饿 19，吃 4 份留 1 份。两组全天生存及庇护分表均 100。区分原 2 格版本和最终 3 格版本，真实技能及正式生存待 MineRL 复验。额外猎物以测试夹具提供，课程环境和任务文件维持原样。
- 将恢复的日志、哈希、mock 和正式口径写进 `handoff/agent4.md`，给 1 号配对验收，给 3 号训练曲线及统计依据。与 1 号共同冻结 `weights/best.pt`。沿用 [答辩提纲](../qa.md)，收到真实评测、技能核验和最终报告后制作 `pre.pptx`，保留组内模拟答辩记录。真实环境受阻时在交接里留具体错误及已验收项目。

交付安全和庇护片段、15 项候选回归用例、训练与候选复验记录、选型依据以及课堂展示文件。未收到真实验收输入的展示内容标为待定。
