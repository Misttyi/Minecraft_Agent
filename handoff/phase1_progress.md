# Phase 1 执行记录

- 工作区 `C:/Users/吕琦融/.codex/worktrees/agent3-phase1-skill-bc-v2/Minecraft_Agent`
- 分支 `agent3/phase1-skill-bc-v2`。冻结起点 `538c32b6dabef2ea7d7caf9bb61d8d667926e5a8`。当前提交用 `git rev-parse HEAD` 查看。
- 最新任务书 GitHub blob `47a9df7c4abe04ed66fc0e65ed0be0c1a7089d81`。
- 冻结数据 `runs/demo/phase0_v2`，包 SHA-256 `5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e`。冻结基线声明 12,832 训练行 / 5,454 验证行。
- 已建立并附加独立 worktree。工作区已启动 Phase 1。Docker Desktop 已启动。

## 离线实现

- `48e1208` 新增 `mc_rl/skill_bc.py` 与初始路由配置。冻结数组按原清单和 `(path,row)` 连接，训练样本仅含 POV、67 维标准向量、有效动作掩码和单个条件。
- `scripts/phase1_skill_bc.py` 提供预检、固定配置训练、原分布验证和按轮恢复。当轮权重、Adam 与随机状态写入 `conditional/epoch_NN.pt`。重跑同一 train 入口自动从最近完整轮恢复。
- 已复用 `minecraft-agent3-route3-runtime` 容器，`/venv/bin/python`，NumPy 1.23.5，PyTorch 2.4.1 CPU，MineRL 0.4.4。容器内临时执行工作区位于 `/phase1`，权重和日志会回收到独立 worktree。

## 正式训练已结束

- `7b7b0b6` 固化跨技能木材条件。只接受明确 wood 源任务或连续导航后由标准背包证实的原木增长。
- `6150db6` 冻结离线产物。预检退出 0，12,832 / 5,454 行，抽样 8,000 行，预检 loss 2.909235，首轮粗条件采样数 gathering 965、hunting 122、navigation 1,011、shelter 299。
- 训练退出 0，10 轮，每轮 63 次更新，总计 630，训练与验证累计 23.13 秒。训练交互 0 决策 / 0 局。选中第 4 轮，核心 995 个验证实例，按世界宏平均准确率 65.39%，核心 NLL 1.524737。
- `bc.pt` SHA-256 `6ab01d8e523fcef935240fd75b760bc86458304d94377e8ac6f88b498c61d883`。十个 epoch 检查点及 Adam / RNG 状态同时在 worktree 的 `runs/bc/phase1_skill_bc_v2/conditional/` 及容器 `/phase1/runs/bc/phase1_skill_bc_v2/conditional/`，训练进程已退出。Git 保存选中权重、完整每轮抽样序列与统计、选点记录。
- `0bbe9bc`、`ae9c87e` 接入 B 方案和派发。已接线无 detector 的 Phase 1 dispatch。

## 无 detector 联调及真实评测

- `89d12ec` 增加真实与 mock 评测、运行路由和动作来源记录、POV 回放与事件证据、候选绑定与留出锁。
- `83955be` 冻结协议并通过全部 7 项边界测试。覆盖 repeat=1/8、多宏边界、老空 dispatch、训练与在线有效 mask、隐藏字段扰动、NaN 回退、缺氧/掉血、超时、狩猎昼夜窗口及跨局重置。真实已训权重在 mock 1,100 刻内执行 114 个 BC 宏。
- 开发世界 `91031311, 91031323, 91031347`，各自 0 到 13,000 刻。留出世界 `91031383, 91031397, 91031409`，各自 0 到 23,800 刻。协议 `runs/bc/phase1_skill_bc_v2/protocol.json`。候选为 CPU 确定性选动作、64×64、repeat=1。
- 已用 `docker exec -d` 在 `minecraft-agent3-route3-runtime:/phase1` 启动真实开发评测，stdout 为 `/phase1/development.stdout`、退出码为 `/phase1/development.exit`。每世界启动账本、步骤与宏 trace、边界 POV 在 `/phase1/runs/bc/phase1_skill_bc_v2/eval/development/`。


### 开发回放后的调整

- 首局 `91031311` 完成预定 13,000 刻，存活，640 次 BC 实际宏，原木增长 0。采集选择 143 次 `chop`，出现无位移、无原木而继续挥砍。黄昏庇护多次前跳。
- `116f53a` 在连续 3 个挥砍无原木、或已配置位移窗口失效时转向，再由 `goal:navigation` 驱动 3 个宏后恢复采木。允许气量充足、危险闸门通过时在树荫下入坑。权重、数据、训练条件、路由掩码和评测种子冻结值均未变。
- `ef91ca0` 新增两项回归，总共 9 项边界测试退出 0。更新后的 mock 在 1,100 刻内实际执行 109 个 BC 宏。开发结果与新留出候选分别用各自代码指纹登记。
- 开发尚在运行。容器内已安排在开发成功退出后执行 lock + holdout。日志与退出码位置为 `/phase1/lock.stdout`、`/phase1/lock.exit`、`/phase1/holdout.stdout`、`/phase1/holdout.exit`。同一实际世界账本存在时避免重复启动。

### 开发已退出，留出运行中

- 开发与 lock 均退出 0。开发共 3 个真实启动、39,000 次 wrapper 调用和游戏刻、2,688 个宏、2,135 个 BC 实际宏。3 局都存活到短局终点。仅 `91031347` 在 4,336 刻拾到原木，证据对应 `goal:navigation` 的转身宏。各局均未制台放台或封顶。
- 开发回放和留出锁在提交 `7cf3a4147cc9b86ef2b40ae1b1c0d10b35b0bd6f`。锁 SHA-256 `3e247a84c8f7450e42296d657ef6427de70a9b270da703b8b98e694a3b57b8d6`。
- 留出已启动。进度账本 `/phase1/runs/bc/phase1_skill_bc_v2/eval/holdout/seed_*.launch.json` 每 1,000 刻写一次。结束后将这整个目录、`/phase1/holdout.stdout`、`/phase1/holdout.exit` 复制回 worktree 的对应路径。当前冻结评测只使用协议里的 6 个 seed。

### 留出兼容异常及续接

- 已付启动 `91031383` 在 9,136 刻中止，退出 1。Python 3.8 在结算 `equip_pickaxe` 时不识别 `str.removeprefix`。原锁、错误日志、启动账本与 9,136 条标准动作均保留。回放可复核 614 个已发出宏以及加工、制台、放台、附近制具和装备指令。该局缺少完整边界后态及动作来源，未计入完整技能验收。
- `7f6a16b` 修复等价前缀切片，保留既有预算账，不对失败 seed 重新启动。10 项联调（含实际装备结算回归）退出 0。Mock 再次实际执行 109 个 BC 宏。运行锁将原绑定与修复原因一并保存，新锁 SHA-256 `a712f2a98eaf1b43f6802252268d86750317a84ada1271880b0642a4224fe22c`。
- 同一容器续跑两个未用的留出 seed `91031397`、`91031409`，使用 `/phase1/holdout_resume.stdout` 与 `/phase1/holdout_resume.exit`。该入口从已有账本跳过已计费失败局。完成后需与失败局合并统计总资源，并核对成功事件、BC 来源和世界独立性。

- `91031397` 完成 23,800 刻并存活，BC 实际出手 1,506 个宏，3,048 刻首木。完整宏 trace 和 POV 已收回 worktree。最后一局 `91031409` 运行中。

### 已完成

- 留出续跑退出 0，`91031409` 到达 23,800 刻，540 个 BC 实际宏，4,398 刻首木。规则实际封顶先于 BC 稳态验证和守夜，详见报告逐刻证据。
- 评测提交 `d62d139e2c92abc7b2f2cbe17f341fb0849c0f93`。所有启动账、动作、完整局宏 trace 和边界 POV 已收回 Git 工作区。真实评测 6 次启动、95,736 游戏刻，按完整边界可归因的 BC 宏 4,181；首个留出保留收费与兼容修复记录。
- 组合候选证实原木入包和实际封顶庇护。完整留出中的合成、主动狩猎、进食和煤炭扩展链仍有证据缺口。进一步工作以现有回放中木材加工门槛和庇护站点行为为定位入口。交付说明见 [agent3_phase1_v2.md](agent3_phase1_v2.md)。
- 当前分支最后提交使用 `git rev-parse HEAD`。计划内训练与真实评测进程均已退出。
