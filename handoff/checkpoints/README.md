# 评测候选与校验值

从 `agent3-rework-v4` 一个分支即可取齐下表 5 个候选。团队旧框架读取「团队格式」。独立课程 v1.2.0 框架读取「课程格式」。复制最终选中的一份到提交包的 `weights/best.pt` 后，用目标环境的课程接口验收。

| 候选 | 团队格式 | 课程 v1.2.0 格式 | 课程格式前向核验 |
| --- | --- | --- | --- |
| 原 3 号真实 DAgger | [dagger.pt](dagger.pt) | [dagger_v1.2.0.pt](dagger_v1.2.0.pt) | [核验 JSON](dagger_course_check.json) |
| 原 4 号 DAPG | [dapg.pt](dapg.pt) | [dapg_v1.2.0.pt](dapg_v1.2.0.pt) | [核验 JSON](dapg_course_check.json) |
| 原 4 号无持续 BC 对照 | [dapg_no_bc.pt](dapg_no_bc.pt) | [dapg_no_bc_v1.2.0.pt](dapg_no_bc_v1.2.0.pt) | [核验 JSON](dapg_no_bc_course_check.json) |
| 3 号 v3 离线修复 | [v3 bc.pt](../../runs/bc/rework_v3/dapg_repair/bc.pt) | [v3 bc_v1.2.0.pt](../../runs/bc/rework_v3/dapg_repair/bc_v1.2.0.pt) | [核验 JSON](../../runs/bc/rework_v3/course_export_check.json) |
| 3 号 v4 恢复示范修复 | [v4 bc.pt](../../runs/bc/rework_v4/bc.pt) | [v4 bc_v1.2.0.pt](../../runs/bc/rework_v4/bc_v1.2.0.pt) | [核验 JSON](../../runs/bc/rework_v4/course_export_check.json) |

原三份团队格式分别来自 4 号分支固定提交 [758e29a](https://github.com/Misttyi/Minecraft_Agent/tree/758e29ab33d9e6ba5ae0b36b9ab59bec0134c195) 的 `runs/dagger/bc.pt`、`runs/dapg/main/best.pt` 和 `runs/dapg/no_bc/best.pt`。同名副本的 SHA-256 与上游一致。当次无持续 BC 对照沿用同一个 DAgger 初始化。

课程格式检查比较 107 条观测上的动作输出、价值输出和贪心动作，五份检查均一致。最终正式运行还要验证提交入口与十种子评测。Linux 或 WSL 可在仓库根目录校验文件：

```bash
sha256sum -c handoff/checkpoints/SHA256SUMS
```

[返回交付索引](../agent3_delivery_v4.md)
