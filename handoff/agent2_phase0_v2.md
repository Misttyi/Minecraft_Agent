# Agent 2 · Phase 0 V2 当前交接

2026-12-10（Asia/Shanghai）。**真实录制入口已实现并通过 mock，真实补采未启动；V2 真实覆盖未完成。**

基线 `3add573f62ec1aad576012ef38c02cc73bac0edb`，独立分支 `agent2/phase0-v2-supplement`，checkout `C:/Users/weixi/.codex/worktrees/agent2-phase0-v2/Minecraft_Agent`。仅改两个任务书允许目录与本 handoff。

当前负载提交：`4607ded4726c00ec7460c0532463a0cc9bac1af3`。准备包 SHA-256：`fe8fecb1f8c66cf2b327fb25a762a72d3dfb372765991e20e2a3f097c525778e`。共442个负载文件的字节数/散列与 staged Git blobs 全部核对。清单 [package_manifest.json](../runs/demo/phase0_v2_supplement/package_manifest.json) 按 repo 相对路径排序，UTF-8、sort_keys=true、ensure_ascii=false、separators=(',',':')、allow_nan=false；排除清单自身。本 handoff 是负载外收据，随后单独提交，避免自引用。

上一准备包负载9a893b7、收据5a35646保留在分支历史。当前已补齐上轮缺少的实际录制实现，不能再把它描述为只有固定扫描脚手架。

## 已完成及可复验结果

- `controller.py` 新版五动物/十肉录制专用老师；survive_day 自然 food<=15、无肉才开启首次狩猎搜索。保留现有合法恢复、取材制具、正常烹饪和下挖封顶行为。8999、9000和13000刻均可触发。固定公开扫描与特权定向分开，后者明确 teacher_only；没有把老师目标当成 POV 可见证明。
- `runtime.py` 实现真实入口登记检查、源文件/计划散列绑定、单实例锁、reset与宏预扣、全局和单次墙钟、Linux 子进程监控。`live_io.py` 保存原始标准状态、ID/血量诊断、原info实测刻、N+1边界和每个已返回子步骤。失败和未完成动作保留原件，不充当成功样本。
- Windows11项核心检查通过；WSL11项核心及2项补充检查通过。验证8动作/9边界、失败reset计数与第三次拒绝、宏限额、并发锁、挂起reset终止、失败step待完成记录、宏中途已返回子步骤保留、十肉/满food对照。未启动真实Minecraft，未验证真实Java进程全部清理情形。
- 任务书指定 verify 命令通过，含7类拒绝检查（四类必需反例，加setup、uncertain、跨reset），11份新录制器mock原件散列和时间轴通过；宏内部中断补充fixture另外保留。442个负载文件整包散列通过。
- 24个世界预排程（16训练、8验证）和五动物/十肉覆盖矩阵仍在。真实候选 train/validation、episodes、windows、attempts 为空。

旧 Manager `ae1911ddc8b14e4c5551777c4812644acf266bb7` 的反向签收：**已审阅 / 对直接用于 V2 有异议**。9技能35阶段词表和教师证据边界已核对；原36项测试通过。已复现旧8999刻 hunting/find、9000刻 navigation/search，以及兔肉装备被判无进展。见 [manager_review.md](../evidence/agent2/phase0_v2_supplement/manager_review.md)。3号仍是训练接口、字段映射、掩码重算及准入冻结的唯一编辑者。

## 当前真实消耗与缺口

真实reset/启动尝试0、教师宏0、真实游戏刻0、真实采集墙钟0、学生训练/参数更新0、付费消耗0。实际额度尚未登记，剩余额度unknown。mock独立记账，不混入真实额度。

全天完整低饱食链 train0/目标2、validation0/目标1；五动物本轮真实覆盖0；十肉真实吃下0；新版下挖/封顶两侧0。分母为0，不能算成功率。没有真实成功/失败/不可判定回放；旧牛猪仅有冻结包索引，不冒计新覆盖。完整可观察狩猎链需要后续逐帧判读，当前控制器不会自动生成“视觉已确认”标签。

## 唯一待确认的开跑登记

任务书第1节要求“开采前由项目负责人确定新版录制入口”和“以项目负责人登记的实际额度为准”，用户第4条也明确“未确认前不启动真实采集”。最新笼统继续指令未指定入口或实际数字，不能据此自行填写确认人和授权。

具体待确认提案已在 [entrypoint_proposal.json](../evidence/agent2/phase0_v2_supplement/entrypoint_proposal.json)：入口 `evidence.agent2.phase0_v2_supplement.runtime`，源文件/计划SHA已列齐；建议24次reset尝试、48,000宏、28,800秒、单实例。负责人可明确确认该提案及数字，或提供已有登记文件/提交。登记写入 [registration.json](../evidence/agent2/phase0_v2_supplement/registration.json) 后才能启动；目前status仍pending、actual_limits仍null。新种子也须与团队最新保留登记核对；不擅自改变既定分侧。

确认后从现有WSL MineRL0.4.4/Java8环境、repo根执行入口，每次只运行已分配世界。首先按预排程的survive_day补完整链；随后用自然机会和hunt/eat补物种/肉类，不承诺一定填满稀有物种。按真实结果扩展原始包的episodes/windows及事实统计后交3号。当前verify仍明确是准备阶段入口，不将其当最终真实补采验收器。

## 定位与复验

- [入口审查与限制](../evidence/agent2/phase0_v2_supplement/entrypoint_review.md)、[运行日志](../evidence/agent2/phase0_v2_supplement/runtime_wsl_validation.log)、[补充日志](../evidence/agent2/phase0_v2_supplement/runtime_extra_validation.log)。
- 新版WSL正常mock：`evidence/agent2/phase0_v2_supplement/runtime_mock/suite_1796905533568505677_normal/001_720100/`，actions.npz动作`[0,8)`，boundaries.npz边界`[0,8]`，trace.json含原始对齐、source_snapshot含当时源码。相邻reset/step/hang目录是故障注入诊断。
- [旧牛猪回放索引](../evidence/agent2/phase0_v2_supplement/legacy_hunt_index.jsonl)、[五动物覆盖](../evidence/agent2/phase0_v2_supplement/hunt_coverage.csv)、[十肉覆盖](../evidence/agent2/phase0_v2_supplement/meal_coverage.csv)。

只读复验：

```text
python -B -m evidence.agent2.phase0_v2_supplement.verify --root runs/demo/phase0_v2_supplement
```

应返回 preparation_verified_live_blocked、runtime_mock_records_verified=11、package_verified=true。重新运行unittest会新增隔离mock原件，须重建包清单；不会启动真实采集。
