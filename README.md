# Minecraft 生存任务 · 路线 3

本分支在课程 v1.2.0 上提供冻结版推理入口、算法源码、工作报告和真实 MineRL 评测记录。全天存活 8/10，中位存活 23,973 刻。独立日落前封顶 9/10。独立技能与全天任务分别开局。

[工作报告](work_report.md) · [课程报告](report.pdf) · [课堂演示](pre.pptx) · [逐种子里程碑](results/scores.csv) · [训练曲线](results/dashboard.html) · [未满分回放](results/failures.html) · [未见地图消融](results/ablation.md)

## 正式入口

按 [课程说明](Homework2-Minecraft.md) 安装 Python 3.8、JDK 8 和 MineRL 0.4.4 的课程 wheel。验证环境使用 CPU 版 PyTorch 2.4.1。进入仓库根目录后，以下命令只检查接口与离线行为。

```bash
python -c "from submission import agent; print(callable(agent))"
python -m unittest discover -s tests -v
```

助教评测使用根目录的自定义学生。以下代码会启动真实评测并写入独立文件，保留已归档的结果。

```python
from submission import agent
from survive_day.eval import evaluate, write_report
report = evaluate(agent)
write_report(report, "policy.json")
```

默认入口只加载 `weights/best.pt`。独立任务用 `submission.build_skill(task)`，其中采木、合成、工具、狩猎、进食、火把加载 `weights/skill.pt`。这六项的决策接口为 `decide(state, observation)`，由 `expand(action, state)` 展开。不可将独立技能的分数当成全天完成情况。框架 CLI 的通用检查点加载器不适用于这些权重。

## 仓库与课程提交目录

仓库根目录保留运行所需的 v1.2.0 框架和测试。课程交付文件为 `submission.py`、`weights/`、`code/`、`results/`、`report.pdf`、`pre.pptx` 及补充工作报告 `work_report.md`。助教可将 `code/` 的内容合并至发布包根目录，保留原始 `survive_day/` 和 `mc_rl/tasks.py`。仓库内的 `mc_rl/` 已包含相同修改。检查命令为 `python scripts/verify_release.py`。

- `code/route3/` 是本次冻结的学生网络与动作实现。正式导入不启动训练、游戏或联网。
- `code/mc_rl/` 只含修改和新增的算法及支持代码。训练阶段依次见 `code/training/final3/`、`general3/`、`offline3/`。这些文件供审阅训练逻辑，依赖未随提交分发的示范与阶段检查点。当前预算已用完，请勿续跑训练。
- `results/budget.json` 按阶段列出同一份总账的用量和原始文件摘要。正式评测种子只在冻结后用于评测。历史三基线来自同一套固定地图的真实评测。
- `results/freeze.json` 是训练工作区冻结时的清单，保留当时的相对路径。`results/manifest.json` 校验本次提交文件。回放为独立 HTML，下载后在浏览器打开。

