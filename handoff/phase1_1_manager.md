# Phase 1.1 任务 A · Manager 交接

## 冻结版本

- 任务书提交 5697b4f，启动基线 cf2eb4538774914665974c0b0b424fdbc4200cf5。独立分支为 phase1-1/manager-fix，工作树为 C:/Users/吕琦融/.codex/worktrees/phase1-1-manager-fix/Minecraft_Agent。B 在正式训练前合入该分支的交接提交，候选代码和实机锁定提交为 94e3c018337cca0dbd25b77e802ca9195912a1e9。
- A 保持第 4 轮权重，开工前、评测入口和每一局结束后均核对 SHA-256。数据清单指纹与冻结包一致。[权重](../runs/bc/phase1_skill_bc_v2/conditional/bc.pt) · [数据清单](../runs/demo/phase0_v2/package_manifest.json)
- 实机使用已有课程 v1.2.0 环境、MineRL 0.4.4+local.1、Python 3.8.20、Java 8、64×64、detector=None、repeat=1 和贪心选取。首次版本预检按精确字符串拒绝离线后缀，发生于创建世界前，实机启动计数为 0。识别原离线构建后重锁。[预检日志](../runs/bc/phase1_1_manager/eval/preflight_version.stdout)

| 冻结输入 | SHA-256 |
| --- | --- |
| 第 4 轮 Conditional BC | 6ab01d8e523fcef935240fd75b760bc86458304d94377e8ac6f88b498c61d883 |
| Phase 0 V2 数据包 | 5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e |
| 条件映射 | 695c6c3c13ae19a1ab5d8d975f4036d05a89ec3c2a445c84f0b55ddb5d018dc2 |
| routes.json | fd2dce0e71b0f53ec6d8e6549d6013d5fdd486ec9b831b111c65476743cfd5ee |
| dispatch_epoch04.json | 368b2e9b387b62d243bba234b848c9c5c7f5434b8f99e056c83f04675a6fc157 |
| interface.json | d539a87948b118183aae14001322794abf880adb693dae30ba47674ef9728e47 |
| lock.json | 68f199418dbb5e4cdc5c3f0a1f195f48e166654905862c9a9a1d5d34e50d5bc9 |

[接口](../runs/bc/phase1_1_manager/interface.json) · [路由](../runs/bc/phase1_1_manager/routes.json) · [dispatch](../runs/bc/phase1_1_manager/dispatch_epoch04.json) · [独立评测锁](../runs/bc/phase1_1_manager/lock.json) · [协议](../runs/bc/phase1_1_manager/protocol.json)

## Manager 行为

- 首根原木令制板合法后立即分派加工。够 4 板先制台，带台优先放台。已知台位且材料够时向台位走，缺料时按眼下可做的一件工具逐步补材料。实测由库存增量、已发原生命令、估算台位和木镐主手变化分别结算。目标配方连续两次选错或没有效果后走同一有效 mask 的规则配方。连续两次实际放置没有消耗则换位。
- 采集空挥恢复条件是累计至少 3 个已完成挥砍且至少 144 刻、无原木增量、水平位移小于 0.6 格。导航、采集和返台检查最近 8 个宏的重复模式。位移检测限尝试移动的情况。处置最多连续 2 轮，每轮至多 4 宏，耗尽后冷却。规则优先保护合法长动作、加工、食物、挖坑和稳态守夜。
- 黄昏按选址、挖掘、三格封顶、稳定确认、验证和守夜推进。选址连续两次无进展等待切规则，已通过空气、位置和安全门槛的树荫可作为挖掘入口。失败换位或退出并有界等待再试。未完成时的冷却等待没有 BC 守夜调用。放置命令加库存、深度和遮天只作为封顶证据的一部分，联合底层动作与 POV 复核。
- food 沿用标准观测。缺字段会使模型向量使用 snapshot 的默认值，Manager 的 plain_state 保留缺失并且不会触发食物。阈值 15，紧急阈值 5，饱食 20 时不分派进食或狩猎。进食只在同种手持肉库存下降且 food 增加时结算成功。狩猎 start_until=10500、continue_until=11500，先受黄昏、缺氧、掉血和急性危险优先级约束。狩猎与敌对迎击攻击 mask 独立。

## 离线与 mock 核验

- 旧五个完整世界 7,283 个记录边界，food=20、肉为 0，缺失 food 记录为 0。10,800 刻前 1,352 个合法制板边界，978 个曾分派采集或导航，合成分派 0。三个有机会世界的首个合法边界分别在 4,336、3,048 和 4,398 刻，新版本三次均分派制板。对旧前态独立重算只用于路由判断。旧 91031397 的 864 次 BC 选址 sneak 已用两次等待夹具复现规则接管。[回放窗口](../runs/bc/phase1_1_manager/replay.json)
- Python 3.8 回归覆盖实际 mock 库存、台位、装备和进食结算，以及两种 repeat、缺氧、掉血、独立攻击开关、跨局重置和短循环。固定权重 mock 跑到 1,100 刻，138 个宏中 70 个由 BC 发出。[Mock 结果](../runs/bc/phase1_1_manager/eval/mock/seed_91031001.json)

## 实机结算

A 可以交接给 B。两局都以 20 点生命到达各自 13,000 刻上限，合计 2 次启动、26,000 刻、1,712 个宏、939 个 BC 实际宏，墙钟约 530 秒。两套回归共 25 项通过，逐宏核对没有发现非法动作。短局只覆盖到黄昏后的早段。[预算账](../runs/bc/phase1_1_manager/eval/minerl/budget.json) · [旧联调](../runs/bc/phase1_1_manager/eval/phase1-tests.log) · [A 回归与证据校验](../runs/bc/phase1_1_manager/eval/phase1.1-tests.log)

| 世界 | 首次合法制板 → 分派 → 已发 → 后态 | 后续真实证据 | 分母和缺口 |
| --- | --- | --- | --- |
| 91031347 | 272 → 272 → 272 → 280，原木 1→0，木板 0→4，BC | 288 刻制台入包，296 刻实际放台、304 刻结算。2,448 刻制棍 0→4。第 3,024 刻实际制剑，3,032 刻木剑 0→1，最后一次由 BC 完成 | 两个白天合法制板边界。首次合法制剑的两次 BC 和两次规则调用均无效果，返台位置、朝向或遮挡仍需关注。共 19 次有效放台，其中 16 次出现采集挥砍取回台的短循环。黄昏竖井从 Y=78 到 76 再到 74，超过三格窗口，换位后无实际封顶 |
| 91031409 | 7,184 → 7,184 → 7,184 → 7,192，原木 1→0，木板 0→4，BC | 7,200 刻制台入包，7,208 刻实际放台、7,216 刻结算。11,136 刻实际放泥土封顶，11,144 刻确认泥土 21→20，深度 3 格且仍遮天。11,152 刻 BC 验证，11,160 刻进入 BC 守夜 | 一个白天合法制板边界。无足够板料推进制具。第一次封顶未消耗，再次放置成功。POV 可见井口由开口变为遮住，稳定计数达到 2 后才进入验证 |

两局共 3 个白天合法制板边界，均有加工分派，记录到的配方黄昏抢占为 0。已实际制成木剑。木镐及工具装备由两种 repeat 的 mock 结算通过，实机保留缺口。封顶按实际发送的 place dirt、对应泥土扣减、深度、稳定状态及同一井口前后 POV 共同核对。[91031347 逐局结果](../runs/bc/phase1_1_manager/eval/minerl/seed_91031347.json) · [91031409 逐局结果](../runs/bc/phase1_1_manager/eval/minerl/seed_91031409.json) · [紧凑窗口索引](../runs/bc/phase1_1_manager/eval/acceptance.json)

26,000 个实机后态原始 life_stats.food 与包装器值均为 20，1,712 个宏的 snapshot 和 Manager 投影也一致。两局肉量为 0，进食和低饱食狩猎机会均为 0。课程存档为生存、普通难度、开启生成和自然恢复。运行时出生初始化 FoodStats，可将玩家饱食和饱和度补满。第二局存档在世界第 4,484 刻仍记录 food=20、saturation=20，宏 trace 的 snapshot saturation 则一直是 5，现有轨迹没有另存原始 saturation。这一差异保留为观测缺口，食物调度使用 food。实机没有缺氧或急性掉血机会，优先级和中断动作通过联调验证。 [世界设定与观测链](../runs/bc/phase1_1_manager/eval/world_settings.json)

## B 接口和工作边界

- 读取 phase1.1.v1 和 A 的 routes.json。使用 mc_rl.skill_agent.Dispatch.load(candidate_dispatch, condition_map=candidate_condition_map)，并用 SkillAgent(policy, routes=routes, dispatch=dispatch, detector=None) 装配。A 的固定轮次入口独立核对原始权重及 A 锁。B 的候选权重、派生映射和 dispatch 由 B 独立锁定。
- 模型签名 policy(obs, condition: str) -> float[33]。输入只含 POV uint8[64,64,3]、vec float32[67] 和有效 mask bool[33]。保持旧条件 ID。goal:navigation 与 goal:gathering 用于各自持有的导航和采集入口，goal:shelter 只装配主动选址。挖掘和封顶走规则，shelter/verify 单独负责稳态确认后的验证，survival/hold_night 单独负责守夜。A 没有登记新条件。
- 宏 trace 中 course_mask 和 effective_mask 分列，tick_before/tick_after 与两侧 POV 索引一一对齐。将真实错选、无效果和规则接管窗口用于定位；B 训练切片仍沿用冻结训练世界，实机回放只用于验收和定位。
- B 首先优化现有 goal:gathering 和 goal:navigation，重点是接近、前进、拾取和避开己方放台处。两局的空挥恢复宏分别 88、108，重复模式恢复宏分别 90、104，单段恢复实际最长为 4 宏。91031347 的拆台回收窗口属于跨采集与生产的循环，单技能短循环规则无法识别。
- 保留制板、制台、放台和制具选动作能力。91031347 的宏 191–194 应归为合法动作已经选择并发出、环境没有产出。返台后的宏 214 成功；这一差异可用于区分选错动作和工作台交互几何。
- 庇护切片聚焦主动选址，在 B 的派生数据中避免用稳态等待替代主动动作。91031409 的封顶由规则完成，BC 从稳定验证开始。91031347 的过深竖井保留为 Manager 执行边界。真实食物为零机会，按已有训练/验证保留线处理。

在仓库根使用原 Python 3.8 容器。

~~~bash
python -B -m unittest discover -s runs/bc/phase1_skill_bc_v2/tests -p 'test_*.py' -v
python -B -m unittest discover -s runs/bc/phase1_1_manager/tests -p 'test_*.py' -v
python -B scripts/phase1_1_manager.py replay --run runs/bc/phase1_1_manager
python -B scripts/phase1_1_manager.py eval --run runs/bc/phase1_1_manager --env mock
xvfb-run -a python -B scripts/phase1_1_manager.py eval --run runs/bc/phase1_1_manager --env minerl
~~~

实机入口读取本目录已有启动账并跳过已结算种子。课程在线训练开销为 0 局、0 决策，示范、权重和课程文件沿用冻结版本。
