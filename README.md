# Minecraft 生存智能体

小组采用路线 3：用脚本老师采集真实 MineRL 示范，以 BC 和 DAgger 训练学生策略，再用带持续模仿损失的 PPO（DAPG）微调。环境安装、预算与评分口径见[课程说明](大作业2-Minecraft.md)，文件所有权与验收顺序见[四人分工](handoff/team-plan.md)。

## 成员交接

| 成员 | 读取 | 交付给下一位 |
| --- | --- | --- |
| 2 号 lwy · 老师与示范 | 原版训练环境和任务规格 | 已交付 [8520 条真实示范](runs/demo/demo_0.npz)、[逐局记录](runs/demo/demo_0_episodes.jsonl)、[动作分布与采集命令](handoff/agent2.md)。3 号可以开始训练 |
| 3 号 lqr · BC 与 DAgger | 2 号的合并示范 | 已交付 [真实 DAgger 权重](runs/dagger/bc.pt)、[运行记录与预算](handoff/agent3.md)、[训练看板](deliverables/dashboard.html)和[报告草稿](deliverables/report.pdf) |
| 4 号 hyw · DAPG 与消融 | 3 号的 DAgger 权重 | 向 1 号交付最终的 `weights/best.pt`，向 3 号交付训练日志与消融结果 |
| 1 号 xky · 评测与集成 | 4 号的最终权重 | [白天基线与提交入口已就绪](handoff/agent1.md)。正式结果写入 `results/policy.json`，同权重的 CLI 结果写入 `runs/eval/policy.json`，10 个种子的原始回放保存在 `runs/eval/replays/` |

1 号交付真实十种子评测后，2 号据此更新[技能与失败分析](evidence/agent2/skill_analysis.md)。3 号汇总报告与看板，4 号制作展示，1 号集成提交包。当前证据页中的真实回放均来自训练老师。

## 读取示范与启动 BC

在仓库根目录、装好课程依赖的 Python 环境中运行。读取和校验示范可以离线完成。

```bash
python -c "from mc_rl.imitation import load_demos; d=load_demos(['runs/demo/demo_0.npz']); print({k: v.shape for k, v in d.items()})"
```

应读到 8520 行。每行有一张 64 × 64 的 RGB 图像、61 维向量、33 项动作掩码和一个老师动作标签。合并文件的 SHA-256 是 `fc3194e4cbbc38e44545b33bea986351258fa761d3040149e2c4780dcd0911ea`。数据中有 1 条实际进食标签，制作和放置火把均为 0 条，报告稀有动作准确率时应同时列出样本数。

BC 只读取示范文件，可在 Windows Python 或 Linux 中离线训练：

```bash
python scripts/mcrl.py bc --demos runs/demo/demo_0.npz --run runs/bc --device cpu
```

`runs/bc/bc.pt` 是按验证集总体准确率与稀有动作准确率之和选出的 CNN 检查点。`runs/bc/bc_history.json` 记录每轮损失、验证准确率和类别样本数。无稀有验证样本时，稀有准确率为 `null`。

## DAgger 与 4 号初始化

在已验证能 `reset()` 的 Linux 或 WSL2 MineRL 0.4.4 环境运行。课程 wheel 与 JDK 8 安装见[课程发布说明](https://github.com/SeasonMist/Homework2-MC/blob/main/Homework2-Minecraft.md)。`--demos` 保留 BC 使用的老师示范，三个 β 依次是 0.5、0.25 和 0.125。

```bash
xvfb-run -a python scripts/mcrl.py dagger --env minerl --run runs/dagger \
  --init runs/bc/bc.pt --demos runs/demo/demo_0.npz \
  --rounds 3 --beta0 0.5 --beta-decay 0.5 --num-envs 2 --steps 400 --epochs 8 --device cpu
```

Windows 可将 `--env minerl --run runs/dagger` 改成 `--env mock --run runs/dagger/mock` 并去掉 `xvfb-run -a`，用于本地验证。决策步、完整局数、每轮训练历史和动作分歧见相应目录的 `dagger_history.json`。4 号读取真实 DAgger 的 `runs/dagger/bc.pt`，使用 `load_checkpoint(path, device='cpu', upgrade=True)`。本地调试使用 `runs/dagger/mock/bc.pt`。

实际真实采样为 **2400 次决策、5 局结算、0 次崩溃重置**。在同一组 512 条真实示范验证样本上，BC 到真实 DAgger 的总体准确率由 70.1% 升到 73.4%，稀有动作准确率由 46.2% 升到 50.0%（52 条）。在同一组 mock 生存评估种子上，两份真实训练权重均为 0/10，须结合后续真实十种子评测判断生存效果。

迁移到课程 v1.2.0 时使用 [`runs/dagger/bc_v1.2.0.pt`](runs/dagger/bc_v1.2.0.pt)。若在团队旧框架继续训练，可以用同一命令导出最终旧版 CNN 权重对应的课程版。转换后的 64 × 64 输入已对照两版模型验证。

```bash
python deliverables/export_course_checkpoint.py runs/dagger/bc.pt runs/dagger/bc_v1.2.0.pt
```

```bash
python deliverables/build_dashboard.py
```

该命令读取 BC、DAgger、评测 JSON 和已有的 `runs/dapg*/metrics.jsonl`、`runs/ablation*/metrics.jsonl`，生成可离线打开的 `deliverables/dashboard.html`。报告源稿位于 `deliverables/report_source.md`。

课程仓库 v1.2.0 使用 `decision_steps` 与完成局数共同限制训练，以及 23,800 游戏刻且仍存活的完成口径。团队基线版本的 `--total-ticks` 统计底层游戏刻。接续主训练前请按课程版本核对预算实现与评测口径。PPT 第 9 页与现行文字版的上传人数有差异，文字版写每组一个 `组长学号.zip`。

## 测试与回放

```bash
python -m unittest discover -s tests -v
python scripts/mcrl.py render --npz runs/demo/extra_eat_recovery/replays/demo_0001_eat_100.npz
```

第二条命令生成可在浏览器打开的老师回放。该局的[关键帧](evidence/agent2/teacher_eat_1112.png)记录了从猎获到进食的过程。小组最终按固定种子上各局 `survival_steps >= 23800` 且角色仍存活统计生存成功，CLI 回放用于核验每种技能的实际表现。
