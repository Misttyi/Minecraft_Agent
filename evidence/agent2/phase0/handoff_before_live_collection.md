# 2 号 · Phase 0 离线候选包交接

**当前状态：`blocked`，可供 3 号离线试读，尚不是 Phase 1 启动许可。** 已完成真实历史数据复用、逐行候选标注、世界隔离、正向验证及四项反例测试；真实补采为零。核心事件已有两侧证据，狩猎完整顺序链有 2 个训练世界、1 个验证世界，但尚无 3 号实际签收，完整优先覆盖仍有缺口。

**环境诊断补充：** 当前代理命令运行在 Windows 低完整性令牌下；`wsl --version` 成功，但枚举发行版及读取其注册信息均被拒绝。本会话禁止申请提升沙箱权限，因此首先需要恢复一个能访问本机 WSL 的执行会话，不能据此认定既有训练环境损坏。详见 [`wsl_access_diagnosis.md`](../evidence/agent2/phase0/wsl_access_diagnosis.md)。3 号签收属于交付后的验收，不是 2 号继续补采的前置条件；2 号真实补采当前受阻于执行入口权限。

## 12 月 10 日续执行：补齐旧素材链级核验

本次继续在原 Phase 0 独立目录工作。重新执行 `wsl --list --quiet` 仍返回 `Wsl/E_ACCESSDENIED`，没有启动真实环境。训练、验证清单及逐行标注的样本规模仍为 **13,370 / 6,081**，没有新增采集、学生交互或参数更新。GitHub 查询仍未找到名称含 `phase0` 的执行分支，未取得 3 号实际签收。

新增 `evidence/agent2/phase0/priority_audit.py`：只在每个入选连续窗口内部定位事件，不能跨裁掉的动作、布置区间或 reset 拼接。结果在 `priority_chains.jsonl`、`priority_attempts.jsonl` 和 `priority_coverage.csv`；事件索引明确使用**观察编号**，动作区间仍是 `[start,stop)`。

| 新核验链 | train 完成链 / 世界 | validation 完成链 / 世界 | 证据范围 |
| --- | ---: | ---: | --- |
| 取得原木 → 加工 → 制台 → 放台 → 木剑及木镐入包 | 12 / 11 | 7 / 7 | 库存与事件次序通过；全部窗口不自动视作逐帧视觉复核完成 |
| 缺料补采 → 返回原台 → 木剑及木镐入包 | 4 / 4 | 3 / 3 | 原台记忆坐标不变、离开及返回制具范围、实际工具增量；3131/3132 另做代表关键帧复核 |
| 低空气 → 空气恢复 → 实际干地 → 继续取得资源 | 3 / 2 | 1 / 1 | 训练 3120、3972；验证 3965。3972 两次录制只计一个世界 |

这消除了上版“返原台、缺氧恢复尚未做链级核验”的部分缺口。**缺氧恢复已达到 2 个训练世界、1 个验证世界；不等于实际入水过程也已覆盖。** 这些入选窗口开始时已在水中，3120 的先前布置仍被排除。空气回满不会直接算上岸，必须另查脚部、脚下和后续资源增量。

三份新增代表帧图及可逐帧查看的播放器在 `evidence/agent2/phase0/review/`：

- `return_table_train_3131`：896 刻放台，936 刻离开制具范围，1216 刻拾木，1568 刻返回，1584/1600 刻木剑/木镐入包。
- `return_table_validation_3132`：408 刻放台，584 刻拾木，680 刻暂时离开制具范围，784 刻返回，800/816 刻制具。此局补采先发生在工作台附近，不虚构“先远离后开始采集”的次序。
- `air_recovery_train_3120`：入选窗始于 48 刻水下状态；88 刻空气恢复但脚仍在水中；104 刻脚部离水且脚下为固体，120 刻稳定在岸上；288 刻原木入包。

复核记录为 `priority_visual_review.jsonl`，关联原回放、关键观察号和帧图 SHA-256。它是 2 号助手对关键帧和状态的复核，不是人工标注整局，也不是 3 号签收。`priority_attempts.jsonl` 的未完成项仅说明**入选窗口内**缺少所需后续链，不把截短窗口记作整局失败；完整原局尝试账仍沿用历史记录。

新增七项真实录制回归检查，防止跨窗口拼链、把点击制具当作制具成功、把不同工作台当作原台、把空气恢复当作到达干地、以及把窗口外最后一次拾木计入成功。运行 `python -m evidence.agent2.phase0.validate_all` 会执行原要求、四项反例、新链级审计、七项回归检查和新代表回放渲染，结果写入原验证日志。

本次补上实际的 `evidence/agent2/phase0/package_manifest.json`：上版文字提到它，但该文件尚未落盘。它列出交付数据、源数组/回放、运行解释所需源码、检查日志及交接报告的逐文件散列；`package_sha256` 是排序文件记录的规范 JSON 的 SHA-256，清单自身不参与散列。3 号可据此记录实际读取的版本。

```bash
# 所有构建、检查、报告更新结束后再生成快照
python -m evidence.agent2.phase0.manifest --write
python -m evidence.agent2.phase0.manifest
# 两条内存篡改反例应返回非零，不改磁盘文件
python -m evidence.agent2.phase0.manifest --negative aggregate
python -m evidence.agent2.phase0.manifest --negative content
```

重新构建或更新报告后旧清单会校验失败，应在重新完成检查后刷新。散列只保证交付内容身份，不代替语义审查和跨方签收。当前仍待补：敌对战斗撤离/有效命中、统一核验的受阻恢复、岸边绕行与完整入水过程、日出恢复，以及 3 号实际读入后的接口签收。**总体状态保持 `blocked`，不启动 Phase 1。**

## 版本与边界

- 执行基线：`aaad523ede37d2563994422809f26d04d2069fc8`。
- 任务及合同：[`docs/agent-task-plans@3d4dc8d`](https://github.com/Misttyi/Minecraft_Agent/tree/3d4dc8db199c0df548ec29d11053f675ae79b027/docs/agent-task-plans)，`schema_version=phase0.v1`。合同 blob 为 `fcf8709a1eaa39f9822db1a85790689d2c6c4f81`。
- 独立分支：`agent2/phase0-demos`；本地目录 `E:/Minecraft大作业/Minecraft_Agent_agent2_phase0`。
- 原目录 `Minecraft_Agent` 的 `new` 分支及其未提交的 `wood_sequence/`、`logs/` 均未改动。
- 未修改在线老师、课程环境、宏动作、共享 CLI、权重、旧实验与同伴文件。没有 BC/PPO/DAgger 或 mock 参数更新。
- Shell 的 Git 网络请求报 `Could not resolve host: github.com`。任务书通过 GitHub 连接器读回；本交付暂在本地，未声称已推送 GitHub。

## 数据规模与读入

| 候选清单 | 连续窗口 | 动作及逐行标注 | 独立世界 |
| --- | ---: | ---: | ---: |
| train | 87 | 13,370 | 30 |
| validation | 37 | 6,081 | 17 |

合计 19,451 行，来自 87 份原录制。两侧世界无交集。数字表示已生成且通过结构与来源检查的候选标注，不等于逐行人工判定老师最优，也不是学生成绩。

先读 `evidence/agent2/phase0/sample_window.json`：它包含完整 `craft_3102` 的 31 个真实动作，覆盖导航、采木、加工、制台和放台，连同轨迹身份、窗口、逐行标注一起提供。窗口 ID 采用 `windows.jsonl` 中的 `path`；试读时不要额外叠加旧清单。

```python
from pathlib import Path
import json
from mc_rl.imitation import load_demos

root = Path("runs/demo/phase0_v1")
train = load_demos((root / "train.txt").read_text().splitlines())
valid = load_demos((root / "validation.txt").read_text().splitlines())
assert len(train["labels"]) == 13370
assert len(valid["labels"]) == 6081
annotations = [json.loads(s) for s in (root / "annotations.jsonl").read_text(encoding="utf-8").splitlines()]
# 技能条件用 (path,row) 与样本连接；future outcome / evidence 不作为 BC 输入。
```

数组仅有 `pov:uint8[N,64,64,3]`、`vec:float32[N,61]`、`mask:bool[N,33]`、`labels:int64[N]`。保留原课程任务 one-hot。动作 i 的前态是观察 i，后态是观察 i+1，时钟来自 TaskEnv 的实测游戏刻。

## 来源与隔离

1. 核对原 `route3_dagger01_lessons` 的 65/38 文件、10,900/4,965 动作；不再次追加已并入的 fresh、supplement 和 tables 清单。
2. 从本地 Git 已有的 `e9efdf0` 提取 recovery_v4 原数组、完整回放、原拆分和审计脚本，放到本次 `raw/recovery_v4_source/`，历史目录不变。24 局的失败与未采用记录也保留。该包原 split 完全继承，不能按新奇偶规则重分。
3. 排除正式十种子、指定学生开发/冻结种子，以及已记录的独立教师复测和诊断世界。旧入选包中因此移除了 **3500、3955、3958**。完整排除表在 `summary.json` 和 `excluded.jsonl`。
4. 同一原录制合并选中行集合，再切成连续、不重叠窗口。布置行不入选；2700 系列的 `setup_departure` 另从回放阶段恢复。意图无法确认的攻击和等待行裁掉，原回放不删。
5. 每份源数组、回放、成品切片都有 SHA-256。`archive_provenance.json` 记录跨分支提取物的逐文件散列与原提交。`package_manifest.json` 记录交付文件散列和聚合身份。历史 collector 的精确修订无法从录制恢复时保留 `null`，不拿当前源码冒充历史版本。

## 已定位的连续链

以下为 `chain_coverage.csv` 的独立世界数。同世界重跑不重复计世界；不同链的数字不能相加。所有连续链都要求事件在同一入选窗口内，不能跨被剔除的动作拼接。

| 链 | train 世界 | validation 世界 | 限定 |
| --- | ---: | ---: | --- |
| 搜索 → 跟踪/接近 → 确证命中 → 拾肉 | 2 | 1 | 2601、2604 / 2702；命中需近距离准星、唯一匹配个体及该个体血量减少 |
| 确证命中 → 拾肉 | 5 | 3 | 此宽口径不替代上一行完整链 |
| 可追溯拾肉 → 满饱食持肉 → 可吃 → 实际吃下 | 4 | 3 | 肉减且 food 增；覆盖 2600、2603、2604、3317 / 2611、3102、3412 |
| 实际离水 → 后续取得资源 | 2 | 1 | 3131、3972 / 3965；3131 是浅水课，不算缺氧正例 |
| 实际用料封顶 | 1 | 2 | 3926 / 3102、3142；库存扣减及头顶格变化同时成立 |
| 加工 → 制台 → 放台库存扣减 | 15 | 9 | 全量仅是库存候选；实景放台视觉复核按下方代表局，不把全部候选自动判成实景成功 |

`coverage.csv` 给每侧每技能/阶段的动作、窗口和世界数；`stage_attempts.csv` 的分母明确为“入选窗口内最大同阶段连续段”，不当作全部自然世界尝试成功率。`historical_attempts.jsonl` 保留 recovery_v4 全部 24 局的原始成败、阶段触发和动作数；全量旧课的原始尝试账仍见 fresh/transfer/dagger01 的历史索引。未触发、未知、失败与成功不合并统计。

## 代表回放复核

`evidence/agent2/phase0/review/` 有完整边界播放器及关键帧图；`review_cases.jsonl` 给原回放 SHA 和抽查观察行。长夜间回放播放器保留所查区间，其余原始记录仍在 `replay_path`。本次复核是 2 号对生成帧图与原状态的检查，不是 3 号签收。

- 采木与实制放台：`craft_train`、`craft_validation`，3100 在 960 刻实际落台，3102 在 576 刻落台。两局前面的采木、加工和点击均连续可查。3100 前两次放置未成功，第三次退后成功，不把三次点击记为三次成功。
- 狩猎：`hunt_train_2601`、`hunt_train_2604`、`hunt_validation_2702`。逐个实体血量证据与可见目标、攻击、肉入包对齐；动物消失本身不计命中。2702 原录制后面还有第二次拾肉，入选窗口止于第一次拾肉观察 422，不把后续事件混入窗口。
- 进食：`food_train`（2600）、`food_train_2603`、`food_validation`（2611）。2600 的 4792 刻 food 降到 19，4832 刻吃后 20、肉 3→2；2611 的 5848 刻 food=19，5888 刻吃后 20、肉 1→0。满饱食期间的数百动作仍是同一连续录制。
- 离水：`water_train`（3972）在 16 刻空气已满，但脚还在水里，96 刻才到干地；`water_validation`（3965）在 88 刻到干地。两者后续分别在 208 和 1208 刻拾木。空气恢复与落在固体地面分别检查。
- 封顶：`seal_train`（3926）在 288 刻井深三格，304 刻顶格变土且物料减少；`seal_validation`（3142）在 11208 刻三格，前两次封顶无效，11256 刻才真实盖上。
- 夜间：`night_train`（3101）、`night_validation`（3142）可定位安全维持区间；并非日出后重新行动证据。3101 的夜间代表片段没有逐帧 overhead 字段，视觉与生命值支持维持，不拿记忆里的 sealed 代替真实顶格证明。

## 验证与复现

在仓库根目录运行。无需启动 Minecraft、安装依赖或训练：

```bash
python -m evidence.agent2.dagger01.verify
python -m evidence.agent2.phase0.build --root runs/demo/phase0_v1
python -m evidence.agent2.phase0.verify --root runs/demo/phase0_v1
python -m evidence.agent2.phase0.audit
python -m evidence.agent2.phase0.review
```

完整检查入口 `python -m evidence.agent2.phase0.validate_all` 保存命令、stdout/stderr、退出码至 `validation.log`。正向三条返回 0；重复源区间、禁用种子、掩码非法标签、后态错位四条反例必须各返回 1。反例只改内存，不破坏交付文件。

检查覆盖 dtype/shape、任务 one-hot、动作前掩码、SHA、同种子隔离、原录制身份、布置范围、N+1 边界观察、POV 与源数组逐行相等、可读原状态与向量一致、动作与后态宏动作同一行、标注与真实游戏刻对齐、索引无重复/孤行，以及两份清单用原 `load_demos` 读入的计数。

## 补采预算和未完成项

当前 WSL 调用返回 `Wsl/E_ACCESSDENIED`；现有 Windows Python 能完成离线检查，但没有可用且已核对的 Linux MineRL 运行入口。因此没有真实补采，也没有为此安装或下载任何依赖。

| 本轮用量 | 实际 | 剩余硬上限 |
| --- | ---: | ---: |
| 真实启动尝试（含 reset） | 0 | 16 |
| 教师宏动作 | 0 | 12,000 |
| 实际交互游戏刻 | 0 | 按后续实录记账 |
| 补采墙钟 | 0 | 4 小时 |
| 学生决策、学生局、参数更新、付费 | 均为 0 | 本阶段仍为 0 |

`collection_plan.jsonl` 记录已复用来源及零新增额度；`budget.json`、`attempts.jsonl`、`collection.log` 明确零启动原因。没有启动真实采集器，所以“新采集器 mock 后再真实采集”这一步未发生，不能写为通过。

仍需处理：

1. **战斗撤离与有效敌对命中：两侧均无本次确认链。** 暂缓 `combat/engage`、基于敌对身份确认的撤离成功条件。打牛猪不算战斗。
2. **受阻调整后恢复位移：未形成按统一连续窗口核验的成功链。** 不把导航转向自动算 `recovery/unstick` 成功。
3. **恢复细项与 P1 的完整优先覆盖仍须补齐。** 本次续执行已补核缺氧恢复和返原台制具，见开头表格；浅水离水不算缺氧，完整入水过程、岸边绕行、日出恢复仍不能报为覆盖。按缺口补，不重采已经够用的实际进食链。
4. **3 号签收尚缺。** 查询时远端没有包含 `phase0` 的执行分支，未获得 Manager 交付版本。因此本报告不填写虚构的试读窗口或签收 SHA。请以 `sample_window.json` 和本包聚合 SHA 做试读，回传实际读过的窗口 ID、提交/包散列及前态/标签/后态核对结果；2 号再核对其词表与教师专用证据隔离。
5. 自动标注对无法确认的成功保留 `null`，对无法定位意图的动作剔除；仍需 3 号核对技能边界。当前核心证据可作为 `ready_with_gaps` 的候选依据，但交叉签收未完成前仍为 `blocked`，不启动 Phase 1。

恢复真实环境后应先根据本报告缺口冻结新世界拆分、持久化队列和额度，再用本任务目录的有界采集封装单实例执行；不能直接运行写历史目录的旧采集器。本次交付不附未验证的“可直接开始补采”命令。
