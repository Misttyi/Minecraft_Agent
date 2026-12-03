# 3 号 v4 交付索引

从 `agent3-rework-v4` 分支取文件。[1 号正式评测与集成清单](agent3_to_agent1_v4.md) · [4 号模型协作与展示清单](agent3_to_agent4_v4.md)

| 内容 | GitHub 中的位置 |
| --- | --- |
| 五个候选、两种框架格式、校验值 | [模型清单](checkpoints/README.md) · [SHA-256](checkpoints/SHA256SUMS) |
| MineRL wheel 与构建包状态、文件哈希和换机安装 | [环境交接](minerl_environment_v4.md) |
| v4 训练设置和选点 | [manifest.json](../runs/bc/rework_v4/manifest.json) · [history.json](../runs/bc/rework_v4/history.json) |
| v4 留出动作指标 | [validation.json](../runs/bc/rework_v4/validation.json) |
| 12 局真实技能测试、逐局 JSON 和回放 | [runs/eval/rework_v4](../runs/eval/rework_v4/) · [结果汇总](../runs/bc/rework_v4/summary.json) |
| 报告和看板 | [阶段报告 PDF](../deliverables/report_agent3_rework_v4.pdf) · [可编辑报告源](../deliverables/report_agent3_rework_v4.md) · [HTML 看板](../deliverables/agent3_rework_v4_dashboard.html) |
| 复现代码和说明 | [3 号 v4 实验交接](agent3_rework_v4.md) · [训练入口](../scripts/train_agent3_rework.py) · [真实技能测试入口](../scripts/eval_agent3_rework.py) |
| 2 号新增示范和恢复证据 | [2 号 v4 交付](agent2_recovery_v4.md) · [逐局阶段表](../evidence/agent2/recovery_v4/stages.csv) |
| 4 号原 DAPG、无持续 BC 对照与预算 | [固定版本训练交接](https://github.com/Misttyi/Minecraft_Agent/blob/758e29ab33d9e6ba5ae0b36b9ab59bec0134c195/handoff/agent4.md) · [训练记录](https://github.com/Misttyi/Minecraft_Agent/tree/758e29ab33d9e6ba5ae0b36b9ab59bec0134c195/runs/dapg) · [对比看板与汇总](https://github.com/Misttyi/Minecraft_Agent/tree/758e29ab33d9e6ba5ae0b36b9ab59bec0134c195/evidence/agent4) |

当前两版修复模型在种子 2800、2801 的工具、狩猎、进食测试均为 0/2。v4 有一局完成备料，工具整局仍失败。3 号的交付覆盖候选、调试证据、训练记录和阶段报告。正式十种子、最终权重选择、最终报告和展示按下面顺序交接。

1. **4 号 → 1 号、3 号**：确认原 DAPG 和无持续 BC 对照的权重、训练记录和预算。转交最终需要评测的候选与推荐理由。
2. **1 号 → 2、3、4 号**：按同一协议评测，交付正式 JSON、各候选回放和最终选型记录。
3. **2 号 → 3、4 号**：按回放核对技能、失败场景和死因。
4. **3 号和 4 号 → 1 号**：3 号更新最终报告和看板。4 号制作展示和答辩材料，并交付 `pre.pptx`。1 号整合课程提交包。
