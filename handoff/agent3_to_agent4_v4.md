# 给 4 号 hyw · 候选取舍、消融与课堂展示

3 号交付 v4 新权重、v3 回归对照、真实回放、训练记录、阶段报告和看板。原 DAPG、原无持续 BC 与原 DAgger 已一起列在[模型清单](checkpoints/README.md)。按模型用途选文件，正式最终权重由你和 1 号在统一评测后确定。

环境继续用你已验证成功的 WSL 和 MineRL `0.4.4+local.1`。需要重装或换机时，向 3 号取原 wheel、校验清单和构建材料包。文件名、哈希、安装命令和验证步骤见[环境交接](minerl_environment_v4.md)。

## 先看这四份材料

| 要看什么 | 路径 |
| --- | --- |
| v4 对 v3 的完整训练和技能对照 | [v4 阶段报告](../deliverables/report_agent3_rework_v4.pdf) · [HTML 看板](../deliverables/agent3_rework_v4_dashboard.html) · [JSON 总表](../runs/bc/rework_v4/summary.json) |
| 工具失败案例 | [v4 tools_2800 结果](../runs/eval/rework_v4/v4_candidate/tools_2800.json) · [回放](../runs/eval/rework_v4/v4_candidate/replays/tools_2800.npz) |
| 狩猎与进食失败 | [v4 逐局 JSON 与回放](../runs/eval/rework_v4/v4_candidate/) |
| v4 离线选点和每类动作指标 | [训练 manifest](../runs/bc/rework_v4/manifest.json) · [逐轮 history](../runs/bc/rework_v4/history.json) · [留出验证](../runs/bc/rework_v4/validation.json) |

回放从仓库根目录用 `python scripts/mcrl.py render --npz runs/eval/rework_v4/v4_candidate/replays/tools_2800.npz` 转成 HTML。工具局里 v4 拿到 3 根原木，却把木板全部做成 24 根木棍，没做出工作台。狩猎和进食均没拿到肉。v4 留出动作一致率为 19.43%，上一版为 17.80%。12 局真实小样本中，两版各任务均为 0/2。

## 需要你做的事

1. **交接原训练与消融。** 核对原 DAPG 和原无持续 BC 权重的 SHA-256，给 1 号确认要评测的候选及推荐理由。给 3 号确认 DAPG/无持续 BC 的训练参数、预算、差异和结果路径。原档在[4 号固定版本交接](https://github.com/Misttyi/Minecraft_Agent/blob/758e29ab33d9e6ba5ae0b36b9ab59bec0134c195/handoff/agent4.md)、[PPO 结果](https://github.com/Misttyi/Minecraft_Agent/tree/758e29ab33d9e6ba5ae0b36b9ab59bec0134c195/runs/dapg)及[原对比证据](https://github.com/Misttyi/Minecraft_Agent/tree/758e29ab33d9e6ba5ae0b36b9ab59bec0134c195/evidence/agent4)。
2. **和 1 号一起选最终模型。** v3、v4 都保留。比较真实十种子存活和技能结果后确定最终权重。原 DAPG 与无持续 BC 仍是原消融对照。v4 是追加的离线修复实验。原台账为 77,261 次训练决策、99 个训练局，本轮新增在线训练 0 局。若提出再训练，先同组长核对剩余预算与课程口径。
3. **准备课堂展示与答辩。** 用阶段报告和看板解释数据补了什么、离线指标变化、真实技能仍卡在哪一步。用 1 号的正式成绩做最终结果表，并结合 2 号的回放核验。展示中区分训练日志、老师动作一致率、12 局技能调试和正式十种子结果。完成 `pre.pptx` 和答辩提纲，把最终 GitHub 路径给 1 号打包。

[返回交付索引](agent3_delivery_v4.md)
