# 3 号 lqr 交接

## 修改范围

- 基于团队 `main` 的 `64bae0b` 创建 `agent3-imitation`。BC 和 DAgger 实现在 `mc_rl/imitation.py`，算法提交 `d7bbb55`。
- README 补充训练和看板复现命令。报告源稿、PDF 和训练看板位于 `deliverables/`。
- 对照了老师 PPT、[课程最新版 v1.2.0](https://github.com/SeasonMist/Homework2-MC/blob/main/Homework2-Minecraft.md)、团队说明、1/2 号交接，以及模型、CLI 与现有测试。

## 实现与口径

`bc_step` 用模型已掩码的 logits 计算带类别权重的交叉熵，反传后按 1.0 裁剪梯度，再更新 Adam，返回 Python `float`。BC 每轮记录损失、总体准确率、稀有准确率与各类别样本数。稀有定义为当前数据集中频率低于 2%。无稀有验证样本时准确率字段为 `null`。

DAgger 保留全部访问状态的老师标签，累计加入同一批初始示范。每轮记录新增有效样本、总决策、完整局数、重置崩溃数，以及学生动作和老师标签的分歧次数。分歧分母为执行学生动作且有有效老师标签的状态。`common_disagreement` 保存最常见的任务与动作对，以及一个实际种子和游戏刻。

## 执行与验收

在仓库根目录以 Windows 本地 `.venv` 中的 Python 3.12、torch 2.6.0+cpu、NumPy 1.26.4、Gym 0.17.3 运行，BC 训练使用 4 个 CPU 线程。

```bash
python -m unittest discover -s tests -v
python scripts/mcrl.py bc --run runs/bc --demos runs/demo/demo_0.npz --device cpu
python scripts/mcrl.py dagger --env mock --run runs/dagger/mock --init runs/bc/bc.pt \
  --demos runs/demo/demo_0.npz --rounds 3 --beta0 0.5 --beta-decay 0.5 --num-envs 2 --steps 400 --epochs 8 --device cpu
python scripts/mcrl.py eval --env mock --agent policy --checkpoint runs/bc/bc.pt --workers 2 \
  --seeds 2001,2002,2003,2004,2005,2006,2007,2008,2009,2010 --out runs/bc/mock-eval/policy.json
python scripts/mcrl.py eval --env mock --agent policy --checkpoint runs/dagger/mock/bc.pt --workers 2 \
  --seeds 2001,2002,2003,2004,2005,2006,2007,2008,2009,2010 --out runs/dagger/mock-eval/policy.json
python scripts/mcrl.py tables --out ../.mc-runtime/score-tables
python deliverables/build_dashboard.py
```

- 用固定输入对比了手工计算的加权交叉熵，验证清空旧梯度、裁剪到 0.07、参数更新及返回有限 Python `float`。两份权重均通过 `load_checkpoint(..., device='cpu', upgrade=True)` 反序列化和有限性检查。
- 全套 43 项测试中 39 通过、3 跳过、1 项综合测试在进入 PPO 时触发未实现的 `compute_gae`。Windows 随后也报告 PPO 日志文件仍被占用。单独运行评测接口、TaskEnv、计分表、宏动作和生存测试共 34 项，全部通过。
- 真实示范 8520 条，SHA-256 与 2 号交付一致，全部标签合法。BC 的训练损失从 2.689 降至 0.824，最佳第 17 轮总体 70.1%、稀有动作 46.2%（52 条），训练与验证各 8008、512 条。
- mock DAgger 三轮共 2400 次决策、6 个完成局、0 次崩溃。相同 512 条真实示范验证样本上，学生总体准确率为 70.5%，稀有准确率为 30.8%。mock 评估的中位存活时长为 BC 13900.5 刻与 mock DAgger 24000 刻，对应成功 0/10 与 10/10。

## 真实 MineRL 训练

本机 Docker 容器 `minecraft-agent-minerl-build` 使用 Debian 12、Python 3.8.20、Temurin JDK 8、PyTorch 2.4.1+cpu 和 MineRL 0.4.4。容器内构建 PyPI 源码，修复旧 Gradle 依赖地址并用官方 HTTPS 素材按索引校验 1181 项。训练前用种子 1001 实际 reset 并执行一个动作，读取到 64 × 64 画面、标准观测与第 8 游戏刻。

在容器 `/workspace` 下执行了 README 中的三轮真实 DAgger 命令。再次运行可用 `docker start minecraft-agent-minerl-build` 启动本机容器，并用 `docker exec --workdir /workspace --env PYTHONPATH=/opt/minerl-0.4.4:/workspace minecraft-agent-minerl-build` 执行所需命令。该容器保存了本次工程快照和已构建的运行环境。

| 轮次 | β | 新标签 | 完整局数 | 学生分歧 | 该轮验证总体 / 稀有 |
| --- | --- | --- | --- | --- | --- |
| 1 | 0.5 | 800 | 1 | 245/406 | 71.3% / 50.0% |
| 2 | 0.25 | 800 | 1 | 524/610 | 71.7% / 36.5% |
| 3 | 0.125 | 800 | 3 | 432/716 | 73.4% / 50.0% |

三轮共 2400 个真实决策、5 个结算局、0 次崩溃重置。有效标签均满足动作掩码，全部训练损失和模型参数有限。第 1 轮混合策略在种子 1850 完成封顶，第 3 轮种子 1837 放置工作台。第 2 轮种子 1473 完成木剑后始终未获肉，第 3 轮有 2 局溺水。具体种子、时间和动作对见各轮日志。

真实训练 DAgger 对同一 512 条真实示范验证样本的总体准确率为 73.4%，稀有准确率为 50.0%（52 条）。真实 DAgger 和 BC 在相同 10 个 mock 种子上的中位存活均为 13900.5 刻，成功均为 0/10，均因夜间怪物死亡。真实十种子存活仍待 1 号评测。

## 权重与下游输入

| 文件 | 用途 |
| --- | --- |
| `runs/bc/bc.pt`、`runs/bc/bc_history.json` | 真实老师数据离线训练，DAgger 初始化 |
| `runs/dagger/bc.pt`、`runs/dagger/dagger_history.json` | **4 号 DAPG 的初始化权重**，以及真实采样、每轮训练和预算 |
| `runs/dagger/bc_v1.2.0.pt` | 使用课程 v1.2.0 框架时的同一权重 |
| `runs/dagger/shared_validation.json`、`runs/dagger/real-checkpoint-mock-eval/policy.json` | 真实 DAgger 的同一验证集对照和 mock 十种子存活诊断 |
| `runs/dagger/mock/bc.pt`、`runs/dagger/mock/dagger_history.json` | mock 路径的权重、样本分歧与训练历史，用于接口和训练冒烟 |
| `runs/dagger/mock/shared_validation.json` | 相同两块真实示范上的 BC 与 mock DAgger 精度 |
| `deliverables/dashboard.html`、`deliverables/report_source.md`、`deliverables/report.pdf` | 训练看板和阶段报告草稿，正式结果留待补齐 |

模型配置为 `arch=cnn`、`vec_dim=61`、`num_actions=33`，64 × 64 RGB。用与 PPO 初始化相同的 `load_checkpoint('runs/dagger/bc.pt', device='cpu', upgrade=True)` 成功加载，权重内 `extra` 记录 `dagger_round=2`（零基），`decision_steps=2400`，`episodes=5`。BC 的真实在线决策与局数为 0，8520 条数据属于示范采集。按联合预算计入真实 DAgger 后，主训练余量为 97,600 决策步与 95 个结算局，先到即停。最新课程 CLI 用 `--total-steps`、`--max-episodes` 限制对应计数，团队现有 `--total-ticks` 对应游戏刻，需由 PPO 和集成人员处理版本差异。

课程版在 64 × 64 CNN 的 4 × 4 特征图上插入恒等池化，线性层的键从 `pov.net.7.*` 变为 `pov.net.8.*`。用 `deliverables/export_course_checkpoint.py` 导出后，在独立课程 v1.2.0 源码中用 `upgrade=False` 和 `upgrade=True` 分别加载。对 107 条真实示范观测，动作 logits 和价值输出均与团队原始权重逐元素一致。`upgrade=True` 会将现有向量扩为 67 维以便续训。4 号与 1 号选定框架后，使用对应权重格式，并在打包前以课程发布包验证最终 `weights/best.pt` 的导入。

## 分工与课程要求

路线 3 的五个 TODO、三条真实基线、十种子评测、消融、技能复现与课堂展示均有负责人。交付依赖是 2 号示范、3 号模仿、4 号 DAPG、1 号评测，再由 2/3/4 号核对技能、报告和展示。真实评测按 23800 游戏刻且角色存活计数。计时里程碑仅作为生存信息，技能完成需有库存、观测或回放证据。最终报告仍待 1 号的真实基线和正式/CLI 结果、2 号的最终技能与死因、4 号的 DAPG 及消融日志。

PPT 第 9 页写每人上传，课程 v1.2.0 文字版写每组上传 `组长学号.zip`。实际上传按课程当前通知执行。包内算法文件层级为 `code/mc_rl/`。真实示范中仅有一个 eat 标签，制作和放置火把均无标签，相关技能证据需补采或在报告中如实说明。
