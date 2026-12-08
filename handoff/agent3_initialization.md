# 路线 3 初始权重交给 4 号

这条初始线已经完成从第 12 轮 BC 训练结果到三轮真实 MineRL DAgger 的输出。4 号可以先用这条线接入自己的 DAPG。BC0 用作冻结对照，DAPG 的 `--init` 参数使用真实 DAgger 检查点。

| 用途 | 仓库路径 | SHA-256 |
| --- | --- | --- |
| BC0 冻结对照 | [runs/bc/route3_fresh/bc.pt](../runs/bc/route3_fresh/bc.pt) | `88cc9b17e10f88d98c2ca33dc3d8c27db64fa979718ea3d28bf6e794fcd21ccc` |
| DAPG 初始化 | [runs/dagger/route3_fresh/bc.pt](../runs/dagger/route3_fresh/bc.pt) | `28e9e84b5eecf2b7eb02e751095e0135e1ff95efbb030585a82002b820cc9a58` |

DAgger 训练配置所指的初始 SHA-256 与 BC0 一致。两份权重均为 CNN，输入 61 维状态和 64×64 RGB，输出 33 个宏动作。用 PPO 命令的 `--init` 路径加载两份权重，各对 16 个保存状态执行前向，参数、分数和价值均为有限值，贪心动作符合掩码。此项验证没有启动游戏或更新参数。4 号的本轮 DAPG 主训练仍需在其 PPO 实现上执行。

开发种子 3811，BC0 存活 23,970 刻，DAgger 存活 15,576 刻。独立的工具、进食开发局均为 0 分。这里交的是可接入的初始权重，开发结果按上述数字如实保留。

历史真实 DAgger 使用 2,101 次策略决策和 9 局，采到 1,318 个纠正样本。计费 Mock 冒烟另外使用 8 次和 2 局。最终总预算按采用路线汇总。单独使用 BC0 做冻结对照和本次加载验证不会增加在线训练成本。

[3 号完整交接](agent3.md) · [DAgger 训练配置](../runs/dagger/route3_fresh/config.json) · [冻结逐局](../runs/dagger/route3_fresh/development/development.json) · [预算流水](../runs/dagger/route3_fresh/budget.json)
