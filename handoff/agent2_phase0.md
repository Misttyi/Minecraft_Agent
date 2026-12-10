# 2 号 Phase 0 示范交接

**2 号已交付可离线读取的数据。Phase 0 总状态为 `blocked`，等待 3 号实际试读及双方交叉签收。** 两侧均可复核实际命中拾肉、进食、离水、采木放台和封顶。严格的初次搜索狩猎链须按下表审查；其余缺口同样逐项保留。未启动 Phase 1、学生交互或参数更新。

执行基线为 `new@aaad523`，任务书与合同为 [3d4dc8d](https://github.com/Misttyi/Minecraft_Agent/tree/3d4dc8d/docs/agent-task-plans/phase-0)。交付在 [agent2/phase0-demos](https://github.com/Misttyi/Minecraft_Agent/tree/agent2/phase0-demos)。精确包散列取同一提交的 [package_manifest.json](../evidence/agent2/phase0/package_manifest.json) 中的 `package_sha256`，清单自身不参与散列。

## 3 号先从这里试读

已先发布 [a75a385 的连续窗口及完整旁路标注](https://github.com/Misttyi/Minecraft_Agent/blob/a75a38596dd9a124859736c1291de0b4c66929a5/evidence/agent2/phase0/sample_window.json)。窗口 ID 为 `runs/demo/phase0_v1/slices/craft_3102_bd14b1d7493e_0_31.npz`。这段验证世界的 31 个动作依次出现导航、采木、加工、制台和放台。2 号已独立核对动作前观察 i、合法标签、结果观察 i+1 和实测游戏刻。**3 号实际试读 ID 和签收版本尚空缺。**

| 清单 | 连续窗口 | 动作及标注 | 独立世界 |
|---|---:|---:|---:|
| train | 97 | 13,514 | 33 |
| validation | 44 | 6,252 | 21 |

轨迹索引含 102 份录制，其中 5 份本轮实录仅作诊断。诊断录制不进两份清单。完整新录制、已分配世界及每局实测用量可查 [attempts.jsonl](../evidence/agent2/phase0/attempts.jsonl)。

```python
from pathlib import Path
from mc_rl.imitation import load_demos
root = Path("runs/demo/phase0_v1")
for split in ("train", "validation"):
    paths = (root / (split + ".txt")).read_text(encoding="utf-8").splitlines()
    data = load_demos(paths)
    print(split, len(data["labels"]))
```

在仓库根执行。四键为 uint8 POV、61 维 float32 向量、33 维 bool 前掩码和 int64 宏动作。技能条件通过 annotations.jsonl 的 (path,row) 连接，只允许 obs 和技能/阶段作为学生输入。实体 ID、射线、网格、教师内存、结果帧和成功标志仅供离线查证。

## 连续链覆盖

每格为「完整链数 / 独立世界数」。同世界重跑不增加世界数；各行不能相加。布置场景的原始前态可在回放中复核，清单从教师接手开始，设置动作始终排除。

| 链 | 训练 | 验证 |
|---|---:|---:|
| 搜索、跟踪、命中并拾肉 | 2 / 2 | 1 / 1 |
| 找回同一猎物、跟踪、确证命中并拾肉 | 0 / 0 | 1 / 1 |
| 确证命中后拾肉 | 19 / 12 | 11 / 6 |
| 拾肉、满饱食持肉、可吃、实际进食 | 4 / 4 | 3 / 3 |
| 自然失联后找回同一猎物 | 1 / 1 | 0 / 0 |
| 布置结束后主动找回同一猎物 | 2 / 2 | 1 / 1 |
| 敌对实体确证命中 | 5 / 2 | 2 / 1 |
| 敌对接触后短时撤离 | 7 / 3 | 1 / 1 |
| 离水后实际取得资源 | 3 / 2 | 1 / 1 |
| 布置入水、教师接手上岸并拾木 | 2 / 2 | 0 / 0 |
| 自然干地入水、返回干地并取得资源 | 0 / 0 | 0 / 0 |
| 岸边绕行并拾木 | 1 / 1 | 1 / 1 |
| 受阻后恢复有效位移，按同一起点去重 | 4 / 2 | 3 / 3 |
| 受阻、调整、恢复位移并取得资源 | 2 / 1 | 1 / 1 |
| 受阻、调整并沿恢复方向持续移动 | 2 / 1 | 2 / 2 |
| 实际消耗材料并封顶 | 1 / 1 | 2 / 2 |

[逐技能逐阶段](../evidence/agent2/phase0/coverage.csv)列动作、窗口、世界。[阶段尝试](../evidence/agent2/phase0/stage_attempts.csv)的分母是入选窗口内最大同阶段连续段。[链级证据](../evidence/agent2/phase0/chains.jsonl)定位原动作区间与回放。[补料返台和缺氧恢复](../evidence/agent2/phase0/priority_coverage.csv)另计。原台补料制具已有训练 4 / 验证 3 个世界，空气恢复、确认干地且后续取得资源已有训练 2 / 验证 1 个世界。P1 封顶、黄昏或夜间维持、导航采木及实景制放台的两侧代表回放见 [关键帧和播放器](../evidence/agent2/phase0/review/)。未核验日出后恢复。

## 本轮真实补采

Ubuntu-24.04 的 WSL2 入口这次可用。沿用既有 Python 3.8.16、Java 8 和 MineRL 0.4.4，单实例、自然出生、正常背包；没有安装依赖或下载客户端。原在线老师、任务、掩码、共享 CLI 和同伴文件均未修改。战斗纠正器使用近敌证据短暂迎击或撤离；岸边课复用历史合法布置控制器；最后两局在原拆分世界用显式搜索控制器复核狩猎标签。采前冻结队列、世界拆分和硬上限；每次 reset 和每个宏动作发出前持久化扣额。短 mock 仅在诊断目录，见 mock_validation.log、mock_v2_validation.log、shore_mock.log。

实用 **16 / 16 次启动、11,518 / 12,000 个教师宏动作、112,234 个实测游戏刻**，从首次预算预留至最后一局记录结束共 98.3 分钟（上限 240 分钟）。完整保存 15 份录制，其中 7 局自然到达任务终点或死亡，其余有录制的局按预分配上限截断。预算按预扣计，实际发出 11,517 个宏动作。61301 在第 24 次预扣写盘时失败，该动作未发出；失败启动和该笔保守预留均计，未加入清单。余 0 次启动、482 个宏动作。学生决策、学生局、参数更新和费用均为 0。

| 种子 | 侧 / 任务 | 宏动作 | 实测刻 | 近敌观察边界 | 挥击成功 / 尝试 | 短时脱离成功 / 尝试 |
|---:|---|---:|---:|---:|---:|---:|
| 61240 | train / combat | 1763 | 15329 | 17 | 0/0 | 1/3 |
| 61241 | validation / combat | 1863 | 15540 | 46 | 2/2 | 0/3 |
| 61243 | validation / hunt | 200 | 2352 | 0 | 0/0 | 0/0 |
| 61244 | train / hunt | 200 | 3856 | 0 | 0/0 | 0/0 |
| 61245 | validation / hunt | 200 | 1696 | 0 | 0/0 | 0/0 |
| 61242 | train / combat | 2204 | 20008 | 31 | 1/1 | 4/4 |
| 61246 | train / combat | 1825 | 15749 | 52 | 4/4 | 2/5 |
| 61247 | validation / combat | 1942 | 20000 | 17 | 0/0 | 1/3 |
| 61301 | validation / survive_day | 24 | 464 | 0 | 0/0 | 0/0 |
| 61303 | validation / survive_day | 180 | 2664 | 0 | 0/0 | 0/0 |
| 61305 | validation / survive_day | 180 | 3120 | 0 | 0/0 | 0/0 |
| 61307 | validation / survive_day | 180 | 3040 | 0 | 0/0 | 0/0 |
| 3965 | validation / survive_day | 235 | 2080 | 0 | 0/0 | 0/0 |
| 3951 | validation / survive_day | 235 | 3104 | 0 | 0/4 | 0/0 |
| 2600 | train / hunt | 114 | 1328 | 0 | 0/0 | 0/0 |
| 2605 | validation / hunt | 173 | 1904 | 0 | 0/0 | 0/0 |

近敌边界数按四格水平及三格垂直范围计，同一接触会跨多个边界。挥击分母为有敌对观测时实际发出的 attack，撤离分母为有指向实体 ID 的连续撤离动作段。无机会的局保留 0/0。[新增事件](../evidence/agent2/phase0/live_events.jsonl)包含成功与失败，成功仅在合法、连续的教师窗口内计入 BC。例如 61240 的蜘蛛距离从 3.77 增至 20.32 格，稳定期生命为 20，该局后来死亡。61241 中同一僵尸两次挥击后的生命由 20 降至 16.064、再降至 12.128；未把动物消失、单次瞄准或挥空作命中。61243 的教师恢复呼吸时脚仍在水里。这段仅可教恢复空气。

## 复验与来源

```bash
python -m evidence.agent2.phase0.manifest
python -m evidence.agent2.phase0.validate_all
```

先校验已发布字节，再在独立副本中重建；重建会重写派生文件和运行日志。跨平台复验发布包时应保留 Git 原始换行，可用 core.autocrlf=false 签出。[validation.log](../evidence/agent2/phase0/validation.log) 记录 16 个命令及预期退出码，含历史验证、构建、项目加载器、源行比对、掩码、种子、后态、四项篡改反例和链级回归。完整字节清单支持 `manifest --negative aggregate` 和 `--negative content` 两个预期非零的篡改测试。

历史示范取自 aaad523 及 e9efdf0，继承原始世界分组，并剔除正式、开发/冻结、独立复测及已知诊断世界。旧的 fresh、supplement、tables 已并入基线，不能再叠加。跨分支原数组和回放已随本分支按原路径展开到 raw/recovery_v4_source，逐文件散列在 archive_provenance.json。本地重复的 ZIP 不随 Git 分发，不是构建输入。旧环境故障和旧零预算结论仅适用于[补采前的历史交接](../evidence/agent2/phase0/handoff_before_live_collection.md)。

## 签收与剩余缺口

旧交接曾报告从 find 开始的狩猎链有 2 个训练世界、1 个验证世界。按 recovery_v4 教师源码复查，返回上次目击位置的动作在发出时已是 hunting/track；标签记录在结果边界。本版纠正该错位，不把找回后的追踪当初次搜索。本次又发现将任意通用掉落物标成 pickup 会误判树苗等物品。现按老师源码核对肉类物品或近期目击位置附近的掉落物，再区分跟踪和拾取。最后两次额度专用于重录 2600 和 2605；对应明确信息从搜索动作发出时记录，独立核对命中和拾肉，不依赖原先错标。

请 3 号记录实际读取的本分支提交或包散列、窗口 ID，以及同一动作前态、标签、后态和在线可见信号的核对结果。2 号尚未取得其发布的 Manager 版本，不能代签。按上表分别看自然事件和布置后接手，不把空气回满视作上岸，也不把短时脱离视作整局安全。低于 2 个训练世界或 1 个验证世界的 P0 细项继续保留缺口。暂缓无两侧确认的自然入水完整链、日出后的 resume_day，以及依赖教师实体 ID 或网格才能判定成功的在线规则。
