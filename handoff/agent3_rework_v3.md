# 3号 lqr 返工交接：v3 示范与离线修复

本文记录基于 2 号 `agent2-handoff-v3`（`5d5cb98`）及 4 号 `agent4-dapg`（`758e29a`）的返工。2 号分支的 `mc_rl/ppo.py` 仍是原始占位实现，本分支已将该文件从 4 号分支原样恢复，并保留 2 号新版老师代码和 3 号模仿学习实现；模型、特征、宏动作、任务环境和任务定义也与 4 号训练时一致。本分支没有覆盖 4 号的训练分支。交付的是**待统一评测的修复候选**，不是已证明达标的最终策略。

## 给接手人的重点

1. 团队旧框架候选：[`runs/bc/rework_v3/dapg_repair/bc.pt`](../runs/bc/rework_v3/dapg_repair/bc.pt)。由 4 号主 DAPG 候选离线继续 BC，不是重新进行 DAPG 或 DAgger。SHA-256：`5998cc72bc5fa5fdf072f1944376cd6df9c3978ed6dc7823fc8233a5695e49e1`。
2. 课程 v1.2.0 格式另存：[`bc_v1.2.0.pt`](../runs/bc/rework_v3/dapg_repair/bc_v1.2.0.pt)，SHA-256：`4527e7401c39a94da3654e5cb1282dedbb55981a303e8a857226757364488491`。已在另一个课程框架目录以 107 条观测对比，动作 logits、价值输出及贪心动作一致；**还需在目标课程包中跑完整的 `evaluate(agent)` 和真实正式评测**。
3. 对照材料：[本次看板](../deliverables/agent3_rework_dashboard.html)、[阶段报告](../deliverables/report_agent3_rework.pdf)、[`validation.json`](../runs/bc/rework_v3/dapg_repair/validation.json)、[`history.json`](../runs/bc/rework_v3/dapg_repair/history.json)、[`manifest.json`](../runs/bc/rework_v3/dapg_repair/manifest.json) 及 [`runs/eval/rework_v3/`](../runs/eval/rework_v3/)。
4. 原 4 号主模型 SHA-256 `83e674aa9372a09fa9178ad335b6ff1f0f442422c0514503fe7d7c873de118ba`；原 3 号 DAgger 模型 SHA-256 `96c93a245b3112e673aa2fa0c832c0a3e0ec68e984672949aa69b877d5626af3`。原始权重从 `agent4-dapg` 取得，别覆盖原模型。
5. 原有预算台账为 77,261 次策略决策、99 个结束的训练任务局；本轮仅离线训练，新增在线训练决策及训练局均为 0。真实游戏运行作为冻结权重的评估单列。训练和评估是否可分别计量仍以课程要求为准，**不要在未确认预算口径前启动新的 DAgger/PPO 在线训练**。

## 数据、选择方法与限制

| 数据 | 训练样本 | 验证样本 | 用途 |
| --- | ---: | ---: | --- |
| 原始 `demo_0.npz` | 8,008 | 512 | 原示范两个连续块留出；可能与训练块来自同一局 |
| `repair_v1` | 5,197 | 3,756 | 按完整种子划分；训练及开发选点 |
| `foraging_v3` | 5,462 | 2,969 | 按完整种子划分；训练及选点后留出评估 |

2 号的诊断清单不参与训练。训练标签总计 18,667；其中 `equip_meat` 14 条、`eat` 9 条、制作/放置火把均为 0 条。v3 验证集只包括筛出的成功示范，不代表随机场景下的完整分布。v3 与示范训练集按种子隔离，但其验证种子 `1824` 出现在 4 号历史在线训练回合中；不能说 v3 对所有历史训练严格未见。原示范有未结束的回合，无法完全断言其整局来源互斥。

主方案以 DAPG 权重初始化，20 个 epoch、Adam 1e-4、batch 256、随机种子 0、按训练标签频率的 `freq^-0.5` 加权交叉熵。每轮用 `0.5 × 原留出块准确率 + 0.25 × v1 验证准确率 + 0.25 × v1 按动作类别平均准确率` 选点，选中第 6 轮。v3 不用于该主方案的 epoch 选择。

本次离线训练运行于 Windows Python 3.12.14、PyTorch 2.6.0+cpu、NumPy 1.26.4。BC只监督动作，不对价值头做重新拟合；如将候选用于后续强化学习，不能把其价值估计视为已经校准，且应先核实训练预算。

在 v3 的 2,969 条上，原 DAPG 与修复候选的动作一致率是 **20.82% → 26.10%**；354 条按训练频率定义的稀有动作是一致率 **14.69% → 32.20%**；按出现过的类别平均是 **32.44% → 44.15%**。v3 的 `chop` 为 15/72 → 55/72，`attack` 为 0/180 → 24/180，`equip_meat` 为 0/4 → 0/4。`eat` 4/4 是动作掩码下的样本预测，不说明从寻食到实际进食已经完成。

还保存了以原 DAgger 初始化的 `dagger_refresh`（按相同开发集规则选第 11 轮），以及类权重指数 0.8 的探索性 `dapg_balance08`。后者在看过第一批 v3 结果之后启动，因此不能将它在同一 v3 集上的结果称为独立测试或据此宣称优于主方案。

## 真实环境小样本对照

`runs/eval/rework_v3/` 中记录原 DAPG 和主修复候选在 `wood, craft, tools, hunt, eat` 的同一组种子 `2301, 2302` 上的逐局结果及回放。使用标准观测、动作重复 8、确定性策略、`expert=None`，不更新参数。测试运行于 Debian 12 Docker、Python 3.8.20、PyTorch 2.4.1+cpu、NumPy 1.23.5 和本机 MineRL 0.4.4 源码构建环境，环境由仓库的 `survive_day.make_env` 创建。任务是否成功按项目 `TaskEnv` 的原有标准判定；结果只反映每个任务两个种子的调试样本，不是课程正式十种子结果，也不证明全天生存能力。同一种子不保证两次 Minecraft 运行的所有细节相同。

| 任务 | 原 DAPG 成功 / 局数 | 修复候选成功 / 局数 |
| --- | --- | --- |
| 采木 wood | 0 / 2 | 1 / 2 |
| 合成 craft | 0 / 2 | 1 / 2 |
| 工具 tools | 0 / 2 | 0 / 2 |
| 狩猎 hunt | 0 / 2 | 0 / 2 |
| 进食 eat | 0 / 2 | 0 / 2 |

修复模型在 `wood/2301` 完成采木，在 `craft/2301` 制作并放置工作台；`tools/2302` 记录了反复放置工作台的行为，但没有做出工具。两个进食场景均未获得肉。上述结果不支持声称技能已稳定修复。

这轮真实调试共 20 个结束回合：原 DAPG 10 局、6,300 次决策，修复候选 10 局、2,374 次决策，合计 8,674 次决策；冻结模型且无参数更新。它们单列于训练台账之外，方便组长按课程规定核算；课程文字明确限制的是策略训练预算，若教师要求将其他交互也计入，应以教师解释为准并如实披露全部规模。

`deliverables/build_agent3_dashboard.py` 会对每条结果核验权重哈希、环境、任务和种子，缺失文件会显示“未完成”，不会当成失败或成功。各任务计数、逐局分数和回放以该看板及 JSON 为准。

## 复现：离线训练与测试

下面从项目根目录执行。先准备 PyTorch/NumPy，数据已随本分支提供；从 4 号分支取回原始模型，不会改变当前分支历史：

```bash
git fetch origin agent4-dapg
git restore --source=origin/agent4-dapg -- runs/dapg/main/best.pt runs/dagger/bc.pt
python scripts/train_agent3_rework.py \
  --init runs/dapg/main/best.pt --run runs/bc/rework_v3/reproduce \
  --epochs 20 --batch-size 256 --lr 0.0001 --balance 0.5 --seed 0 --device cpu
python -m unittest scripts.test_agent3_rework -v
python -m unittest discover -s tests -v
python deliverables/build_agent3_dashboard.py
```

训练器拒绝覆盖已有 `--run` 目录。重训前核验初始权重 SHA-256；不同 PyTorch/CPU 数值实现可能造成少量差异，不能要求新文件的 SHA-256 必然一致。现有运行的 manifest 中初始化权重路径是本机路径，仅供溯源；复现时使用上面的仓库相对路径。

本机验证：新加的两项示范划分/指标测试全部通过；现有测试共 43 项，42 项通过、1 项按原项目设计跳过（可选自定义任务）。其中 BC→PPO 的 mock 流程通过，但不能替代真实 MineRL 正式测评。

真实环境评估要求已配置的 Linux/WSL、Python 3.8、JDK 8、Xvfb、课程 MineRL 环境；例如：

```bash
xvfb-run -a python scripts/eval_agent3_rework.py \
  --checkpoint runs/bc/rework_v3/dapg_repair/bc.pt --task wood --seed 2301 \
  --env minerl --record --output runs/eval/rework_v3/own_check/wood_2301.json
```

评估脚本拒绝覆盖已有输出。回放通过 `python scripts/mcrl.py render --npz <回放文件.npz>` 转为 HTML。评测不是训练；如课程把所有交互都计入预算，应先由组长核对可用额度。

课程格式复验（`--course-root` 指向独立、未修改的课程框架目录）：

```bash
python scripts/verify_course_export.py --course-root ../Homework2-MC \
  --source runs/bc/rework_v3/dapg_repair/bc.pt \
  --export runs/bc/rework_v3/dapg_repair/bc_v1.2.0.pt \
  --output runs/bc/rework_v3/course_export_check_own.json
```

## 下一步分工建议

- 1号：在统一课程环境中对原 DAgger、原 DAPG、修复候选及消融使用相同正式协议评测；固定十种子和完整接口以课程要求为准，不要使用本次调试种子替代。根据真实结果选择交付模型。
- 2号：结合最终策略回放核查完整的砍树、合成、工具、狩猎和进食链；追踪实际库存、装备与饥饿变化，特别检查工作台重复放置及肉未装备的问题。若追加示范，保留新种子作为最终未见验证。
- 4号：沿用已有 DAPG/无BC对照和预算台账，整合本报告与失败证据；未经预算确认不要重跑在线训练。最终 PPT 与答辩不能把示范动作一致率或训练回合统计当作正式成功率。
- 3号：收到统一正式结果后，把最终十种子、完整技能链及消融统一填入总报告；本阶段报告不是最终全组结论。
