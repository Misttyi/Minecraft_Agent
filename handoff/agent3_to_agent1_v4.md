# 给 1 号 xky · 正式评测、选型和打包

直接从 [模型清单](checkpoints/README.md) 取候选。它包含真实 DAgger、原 DAPG、原无持续 BC 对照、v3 修复和 v4 修复。每份都区分团队格式与课程 v1.2.0 格式。旧版团队 checkout 使用团队格式。独立课程 v1.2.0 checkout 使用转换版。换格式时核对 SHA-256。

可以先准备提交目录、用候选测试导入和真实启动。最终权重等统一评测后确定。换机需要 MineRL 时查阅[环境交接](minerl_environment_v4.md)。

## 1. 统一评测

- 已经跑过真实正式协议并且权重、配置、种子完全一致的成绩可以复用。mock 基线只用于冒烟。尚缺的 `noop`、`daytime`、`random_macro`、DAgger、原 DAPG、无持续 BC 对照及 v3/v4 候选，按同一协议补测并保留原始记录。
- 固定种子为 `11,23,47,83,149,211,307,401,503,607`。在未改动的课程评测环境中使用标准观测和正式 `evaluate(agent)`。正式默认动作重复为 1，策略按现有入口采用确定性动作。不同模型使用独立 JSON 文件，记录权重 SHA-256、课程版本和配置。
- 成功按课程 `survival_steps >= 23800` 复算，保存每种子存活刻数、存活中位数和达标数。技能链和死因另外从同权重真实回放记录，报告实际完成种子数。动作尝试次数只用于定位问题。
- [本次 12 局技能调试](../runs/eval/rework_v4/)使用 2800、2801，只覆盖工具、狩猎和进食。表中的局部技能分和训练日志中的回合分单独保留。若附 CLI 回放，请标明设置和它与正式入口的区别。

## 2. 定稿和回传

和 4 号依据统一生存结果及实际技能证据选定最终权重。将所选模型的适配格式放到提交包的 `weights/best.pt`，在目标课程环境中从 `submission.py` 实际导入并运行 `evaluate(agent)`。在本仓库结构下可执行以下正式入口，输出目录先建好。

```bash
mkdir -p results
xvfb-run -a python - <<'PY'
from submission import agent
from survive_day.eval import evaluate, write_report

report = evaluate(agent)
write_report(report, "results/policy.json")
PY
```

请把每个候选和基线的正式 JSON、相关回放、逐种子技能与死因核查材料、最终候选名称和 SHA-256 的 GitHub 路径回给组内。3 号据此定稿报告和看板，4 号据此定稿 PPT。最后依[课程说明](../大作业2-Minecraft.md)放入最终权重、提交代码、报告、看板、回放和 PPT 并打包。

[返回交付索引](agent3_delivery_v4.md)
