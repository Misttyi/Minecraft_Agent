# Agent 2 · Phase 0 V2 补采准备交接

2026-12-10（Asia/Shanghai）。**准备包已完成，真实补采未开始，V2 验收未完成。**

- 基线：`3add573f62ec1aad576012ef38c02cc73bac0edb`，独立 checkout：`C:/Users/weixi/.codex/worktrees/agent2-phase0-v2/Minecraft_Agent`。
- 分支：`agent2/phase0-v2-supplement`；准备负载提交：`9a893b7f43b115ccef03881dee81f553bc7e2663`。本收据在其后单独提交，以免自身提交号造成循环。
- 准备负载 SHA-256：`fec40c8c5fe0f8df3b8074515c8fec64f9936af95b9cd74cffe1efc667e4101e`；清单为 [package_manifest.json](../runs/demo/phase0_v2_supplement/package_manifest.json)。50 个负载文件，各自字节数/散列均与已提交 Git blob 核对。散列是准备包散列，不是最终真实补采包或 3 号训练包散列。
- 按任务书仅改两个指定目录及本 handoff。原共享代码、任务书分支、历史数据/权重未修改。

已执行：旧 Manager 原件反向签收、24 世界预排程/分侧、旧保留世界登记起点和已抓取分支文件名排除检查、录制入口审查、8 动作/9 边界 mock、十肉与五动物离线兼容检查、文件散列和时间轴检查。旧规则 36/36 测试通过；4 个必需反例及 setup、uncertain、跨 reset 共 7 个反例均被拒绝；Windows 和既有 WSL Python 3.8 环境离线复验通过。没有安装依赖，没有启动 MineRL 环境。

对 `ae1911ddc8b14e4c5551777c4812644acf266bb7` 的签收结论为“**已审阅 / 有异议**”：9 技能35阶段词表与教师证据边界认可；旧 9000 刻狩猎截止和仅四种肉不直接适用 V2。已复现 8999 hunting/find → 9000 navigation/search，以及已装备 rabbit 却 progress=false。详见 [manager_review.md](../evidence/agent2/phase0_v2_supplement/manager_review.md) 和其原件/测试日志。字段映射与最终训练准入仍由 3 号处理。

真实 reset/启动尝试 **0**，教师宏决策 **0**，真实游戏刻 **0**，真实采集墙钟 **0**，学生训练/参数更新 **0**，付费消耗 **0**。实际额度未登记，剩余额度 **unknown**。24 次 / 48,000 宏 / 8 小时 / 单实例仅是建议，未擅自当作授权。mock 消耗另账，不计真实额度。

当前阻塞：

1. 项目负责人尚未登记真实录制入口及控制器版本。新版 survival_strategy 仍 TODO；本包 record.py 仅是 mock 诊断器，真实全局预算与全天控制器尚未完成，真实分支直接拒绝建环境。
2. 项目负责人尚未登记实际 reset、宏决策、墙钟及并发额度。`registration.json` 保持 pending。
3. 新种子还需核对团队未发布的保留登记。现有排除集是保守文件名扫描，不宣称覆盖所有未发布数据。

这些前置条件来自任务书第1节及用户“真实采集前必须确认录制入口和实际预算已经登记”的明确要求。下一步需负责人提供已有登记的路径/提交，或确认录制专用控制器方案与实际额度；随后在允许目录完成真实控制器及预算 mock 复验，登记版本再开跑，不能仅改 pending 字段绕过检查。

**尚未达标的真实目标全部保留**：全天 food<=15 且无十肉的完整链 train0/目标2、validation0/目标1；五动物本轮0；十肉真实吃下0；新版下挖/封顶两侧0；food<=5、9000刻前后/黄昏/夜间触发均0。真实尝试分母0，不计算成功率。无真实成功/失败/不可判定回放，候选清单和 episodes/windows/attempts 均为空。旧牛猪只提供冻结包索引，未冒算为本轮覆盖。

给 3 号的定位：

- [mock trace](../evidence/agent2/phase0_v2_supplement/mock/trace.json)，动作 `[0,8)`，边界 `[0,8]`；同目录 actions.npz 和 boundaries.npz，可回读每个前帧和末帧。仅诊断，不入学生候选。
- [旧狩猎索引](../evidence/agent2/phase0_v2_supplement/legacy_hunt_index.jsonl)，精确旧提交与源回放/区间随条目记录，不复制改写旧证据。
- [狩猎覆盖](../evidence/agent2/phase0_v2_supplement/hunt_coverage.csv)、[十肉覆盖](../evidence/agent2/phase0_v2_supplement/meal_coverage.csv)、[预排程](../runs/demo/phase0_v2_supplement/collection_plan.jsonl)。
- [入口审查](../evidence/agent2/phase0_v2_supplement/entrypoint_review.md)、[登记](../evidence/agent2/phase0_v2_supplement/registration.json)、[命令记录](../evidence/agent2/phase0_v2_supplement/commands.json)。

从 repo 根执行任务书要求的检查：

```text
python -B -m evidence.agent2.phase0_v2_supplement.verify --root runs/demo/phase0_v2_supplement
```

应返回 `preparation_verified_live_blocked` 和 `package_verified=true`。校验器当前只接受空真实清单的准备阶段包，不宣称已实现未来全部真实录制验收；待真实控制器及数据落地后扩展。清单 canonical JSON 的编码/排序/序列化设置见 manifest，本 handoff 是负载外收据。
