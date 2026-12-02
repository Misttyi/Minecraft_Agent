# 2 号老师的四项基础课程

本轮目标是每项在预先固定的十个自然训练种子中成功至少八局。采木、工具、狩猎和进食分别验收。合成在上一轮固定种子中为 8/10，本轮没有重测。课程给出的正式十种子仍留给团队最后评测。

## 截止交接时的结果

共审计 82 个已结算回合、37,250 条真实决策。另有 4 局在停止时未结算，单独列出。按老师版本和种子组汇报，同一项的不同批次分别计算。3 号可从[交接清单](../../../handoff/agent2_foraging_v3.md)直接取训练和验证文件。

| 批次 | 种子方案 | 采木 | 工具 | 狩猎 | 进食 |
| --- | --- | ---: | ---: | ---: | ---: |
| holdout，四项首轮 | 1720–1729，完整十局 | 10/10 | 10/10 | 6/10 | 2/10 |
| tracking_holdout，追踪与持肉运动 | 1820 起，按停止规则 | — | — | — | 2/5 |
| field_holdout，清障与搜索 | 1920 起，按停止规则 | — | — | 2/5 | 4/8 |
| habitat_holdout，地形搜索与掉落物译码 | 2020 起，按停止规则 | — | — | 0/4 | 1/5 |
| inland_holdout，沿岸返回及远处可见地标 | 2120 起，按交接要求停止 | — | — | 3/5 | 1/4 |

进食首轮有 6 局拿到肉，2 局吃下。tracking 的 2 局和 field 的 4 局拿肉后全部吃下。各批出生地不同，不能把跨组差异全部归因于单个改动。前期 6 局开发复跑完整保存，另列为诊断。最后一批狩猎 2125、2126 和进食 2124、2125 在停止时尚未结算；按全部启动数保守计，该批狩猎有 3/7 已确认成功，进食 1/6。后续预留的 2220 批次没有启动。此次未扩大附近实体观测范围，也没有启动学生训练。

进食 2024 的回放可核对掉落、拾取和消费。第 4600、4608 刻老师看见地面牛肉，第 4616 刻库存增加，第 5704–5744 刻实际进食，饥饿从 19 升至 20，肉由 3 降至 2。另一个失败例是进食 2123，第 656 刻已拾得三块肉，随后出现连续左右转向，到时限仍为满饥饿。这说明地形与老师的移动逻辑均会影响成功率。

沿岸版额外利用原游戏视线射线扫到的无遮挡地面、树干和动物来记方向。射线最远 50 格，视线距离与实际交互距离在上游实现中分别处理。附近实体感知始终沿用水平各 32、垂直 8 格及 24 行上限。学生样本只保留标准输入。[MineRL 0.4.4 视线处理器](https://github.com/minerllabs/minerl/blob/v0.4.4/minerl/Malmo/Minecraft/src/main/java/com/microsoft/Malmo/MissionHandlers/ObservationFromRayImplementation.java)

## 重现与读取

在仓库根目录使用项目的 MineRL 0.4.4、Python 3.8 和 JDK 8 环境。以第一组的一个种子为例：

```bash
xvfb-run -a python -m scripts.agent2_foraging holdout --seed 1720 --tasks wood tools hunt eat
python -m scripts.agent2_foraging holdout --audit
```

采集入口会跳过已经完整落盘的局。核对已有结果只需运行第二行。独立复跑请在干净的检出目录执行，以保留原记录。同一地形种子的动物位置和出生点可能在重新开局时变化。

- 学生可读的逐局文件位于仓库下的 `runs/demo/foraging_v3/<批次>/<任务>_<种子>.npz`。沿用原加载器 `mc_rl.imitation.load_demos`，每份文件只含动作前画面、标准向量、动作掩码和动作标签。
- 对应的 `.json` 保存种子、课程结算、里程碑和决策数。带老师观测的回放另存为 `evidence/agent2/foraging_v3/<批次>/replays/<任务>_<种子>.npz`，逐局审计在同批次的 `episodes.jsonl`。文件名可以一一对应。
- 狩猎用肉的库存增量确认。进食要求执行时手持牛肉或猪肉，执行后同时看到肉减少和饥饿值上升。终止前没有完成、卡住和死亡的完整回合均进入分母。离线图像辨别、模拟场景测试和开发复跑均不算验收成功。
- 本轮的视觉找树使用 2 号采集入口转交的原有 64×64 画面和仓库内的固定校准系数。直接实例化普通 `TaskEnv` 时不会取得这一组验收所用的全部输入。各版本老师均由同一采集入口根据批次选择，学生评测入口保持原项目设置。

## 改动依据

采木和工具共用找树、接近树干、转向和拾取原木的逻辑。搜索牛猪时，老师会记住制剑期间的真实目击点。靠近动物时先检查是否真的在移动，被树叶、坡壁挡住时修正视角、清障或绕行。持肉后的跑动通过真实地面支撑和位移调整，饥饿值一旦允许立即进食。

搜索时把一次探索限定在一个方向，按抵达、目击和库存反馈切换行为，参考了 Voyager 的探索和技能调用方式；局部接近参考了 Mineflayer 对可达目标位置的处理。项目仍使用原有的 MineRL 宏动作。参见 [Voyager 的动作指引](https://github.com/MineDojo/Voyager/blob/main/voyager/prompts/action_template.txt)和 [Mineflayer Pathfinder](https://github.com/PrismarineJS/mineflayer-pathfinder)。

MineRL 0.4.4 的原始附近实体包把掉落物的实体名写入 `name`，物品种类写入 `type`，数量写入 `quantity`。以有数量的 `Item / beef` 构造相同观测时，旧译码的输出类别为 11（普通掉落物），修正后为 9（牛肉），输出形状始终是 24×5。修正批次只给老师读取保留在原 24 行范围里的牛猪身份与生命值。参见 [附近实体处理器](https://github.com/minerllabs/minerl/blob/v0.4.4/minerl/Malmo/Minecraft/src/main/java/com/microsoft/Malmo/MissionHandlers/ObservationFromNearbyEntitiesImplementation.java)和 [物品栈字段](https://github.com/minerllabs/minerl/blob/v0.4.4/minerl/Malmo/Minecraft/src/main/java/com/microsoft/Malmo/Utils/MineRLTypeHelper.java)。

