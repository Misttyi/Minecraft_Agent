# 2026-12-11：恢复未完成补采（进行中）

负责人已恢复上次缩减的部分。旧16局原件、初标和上次验收结果直接复用；仅追加原计划未运行的8个世界。总预算恢复24次启动/48000宏/8小时/单实例，原始计时不清零。详见evidence/agent2/phase0_v2_supplement/restoration/。当前新增包尚未关闭，最终合并散列待补采完成后生成。

以下是上次已交付包的历史收据；其中“不再启动”和90分钟期限仅描述已结束的上一轮。其原件副本位于restoration/baseline/handoff.md。

---

# Phase 0 V2：2号补采原始包交付

本轮采集已关闭，按负责人缩减后的预算交付已取得证据及缺口。**覆盖目标未全部达成，不能据此宣布Phase 0 V2全面通过。** 原始包全量校验已通过：16局、15,394完整动作及513候选窗口通过源散列、N+1对齐、前mask和世界分侧检查；7个反例全部被拒绝，11份runtime mock及8份修订mock通过。最终清单核验结果见下方收据。3号的训练接口适配、准入和版本冻结仍待签收；本包没有学生训练或参数更新。

原始负载提交：`5f0e5feab30cfff4768ef868db9d166b9d6ec07c`（已推送并从远端回读确认）。包SHA-256：`20e329b35b9f5ca5e3b18b16c427747637b188127b5049affcf3eb3304c2b0dd`。此handoff是负载外收据，不参与包散列，避免循环引用。

基线为 `3add573f62ec1aad576012ef38c02cc73bac0edb`，分支 `agent2/phase0-v2-supplement`；独立checkout为 `C:/Users/weixi/.codex/worktrees/agent2-phase0-v2/Minecraft_Agent`。仅写入任务书指定的两个补采目录及本文件。运行入口与官方代码未改，具体源版本见 [source_versions.json](../evidence/agent2/phase0_v2_supplement/source_versions.json) 和逐局source_snapshot。

## 实际额度与提前收尾

负责人先批准24次启动、48,000宏决策、8小时、单实例，后要求减少后续局数并将剩余工作控制在90分钟以内。缩减登记提交 `843a35b07ab4b127744c552a97ec65687053a270`：总启动上限16、宏决策32,000、从首次启动累计12,662秒、单实例；原始计时及已用预算未清零。原24世界计划作为历史原件不改，实际最后四局仅选其已分侧的720112、720113、720118、720123，没有另加种子或重试。

| 项目 | 已用 | 实际上限 | 未用 |
| --- | ---: | ---: | ---: |
| 启动/reset尝试 | 16 | 16 | 0 |
| 预扣宏决策 | 15,404 | 32,000 | 16,596 |
| 采集累计墙钟（含局间等待、至最后封存） | 11,330.076秒 | 12,662秒 | 1,331.924秒 |
| 并发实例 | 1 | 1 | — |
| 学生决策/参数更新 | 0/0 | 不执行 | — |

缩减请求登记于北京时间2026-12-10 23:02:01，最后一局封存于23:44:49，**缩减后真实采集及封存耗时42.8分钟**。原始包验收、清单及发布另计在本次90分钟交付期限内，截止2026-12-11 00:32。实际交付时间见最终收据。已到16次启动上限，不再采集；有剩余宏额度不表示已获准另开世界。

总账见 [ledger.json](../evidence/agent2/phase0_v2_supplement/live_accounting/ledger.json)，变更原文、前版注册/账本、历史额度和核对记录均保留。每局提前结束有window_close记录，底层KeyboardInterrupt是受控收尾记录，不能当成成功。原件包括15,394个完整动作、10个未完成调度、3个原始.tmp片段；另有32个已返回子步骤游戏刻超出最后完整宏边界，单列核对，未估算未返回步骤。失败、筛查和中断不退还额度。

## 成果与缺口

16个独立世界：14个survive_day、1个hunt、1个eat；训练11、验证5，同世界全部窗口继承既定侧。保留49次自然低饥饿狩猎尝试。严格连续窗口复核后，完整链为**训练1/2世界、验证3/1世界**。

| 世界/侧 | 物种 | 狩猎动作区间 `[start,stop)` | 首次find前态 |
| --- | --- | --- | --- |
| 010_720109 / train | Cow | [1022,1056) | tick11376，food13，十肉为0 |
| 003_720102 / validation | Pig | [640,677) | tick7688，food14，十肉为0 |
| 006_720105 / validation | Cow | [733,782) | tick8472，food15，十肉为0 |
| 009_720108 / validation | Sheep | [814,880) | tick9352，food15，十肉为0 |

连续回放均包含触发前边界及结果后态，逐帧签收及源散列见 [manual_chain_reviews.jsonl](../evidence/agent2/phase0_v2_supplement/manual_chain_reviews.jsonl)。Cow/Pig的同宏命中与入包分别记事实、保留一个strike主标签；以上三条对应独立pickup标签为0，Sheep链为4。005 Chicken与008 Cow在抢占后恢复并拾肉，不拼接计作未中断完整链。013有Pig命中但未入包；014多次低饥饿搜索超时，均保留失败。

五种动物按独立世界统计，表内为“确证命中世界数 / 对应生肉入包世界数”，不是仅看见或挥击次数：

| 物种 | 训练 | 验证 |
| --- | ---: | ---: |
| Cow | 2 / 2 | 1 / 1 |
| Pig | 1 / 0 | 1 / 1 |
| Sheep | 0 / 0 | 1 / 1 |
| Chicken | 1 / 1 | 0 / 0 |
| Rabbit | 0 / 0 | 0 / 1 |

016的action306是turn_right_big，rabbit库存0→1，food保持20；之前没有attack动作。它证明拾取兔肉，**不证明代理击杀Rabbit**，掉落物产生原因未知。285..308的24个连续边界已查看，64×64画面不能可靠辨认该微小掉落物，事实依据为标准库存及独立诊断。见 [manual_event_reviews.jsonl](../evidence/agent2/phase0_v2_supplement/manual_event_reviews.jsonl) 和对应连续回放。015为目标缺失失败。旧牛猪索引保留在legacy_hunt_index.jsonl，不冒计新版世界数。

十种肉共有14次真实吃下，其中13条有显式equip_meat→eat，覆盖beef、porkchop、mutton、chicken四种生肉。**仍缺rabbit及全部五种熟肉的显式装备→进食链**，20个“品种×侧”组合中缺15个。010 action1132确实吃下熟牛肉，food13→20、cooked_beef1→0，但smelt直接改变主手，没有equip_meat宏，因此只计实际吃下，不补写装备标签。016未吃下兔肉：烹饪窗口到期且后续恢复仍food20。满饱食持肉和使用动作不计成功。详见 [meal_coverage.csv](../evidence/agent2/phase0_v2_supplement/meal_coverage.csv)。

训练4个、验证2个世界有新版挖掘/封顶尝试；6次封顶中3次具备材料消耗与同一顶格air→solid证据，分属训练2、验证1世界。005宏级dirt净变化为0，子步骤证明同宏存在拾取后放置，证据原样保留。没有自然food≤5触发，不用构造数据补齐。游戏刻分布：9000前124,753；9000..12000为28,960；12000..13000为7,328；13000后13,523。详见 [gaps.json](../evidence/agent2/phase0_v2_supplement/gaps.json)、hunt_coverage.csv、seal_placement_evidence.jsonl。

## 可复验包与准入边界

原始录制保留64×64 RGB、67维向量、33位动作前mask；N个完整动作对应N+1边界，标准库存、主手、生命、food及实测survival_steps可回读。513个候选窗口是原件按行切片；teacher_only、uncertain、setup和纯诊断均隔离。实体位置、射线、ID/血量、网格只能用于教师决策标记和事实核对，不能冒充视觉输入或用动作后入画追认动作前可见。

候选入口：[train.txt](../runs/demo/phase0_v2_supplement/train.txt)、[validation.txt](../runs/demo/phase0_v2_supplement/validation.txt)；完整世界与行区间见episodes.jsonl、windows.jsonl。16个代表性连续HTML回放见 [replay_index.jsonl](../evidence/agent2/phase0_v2_supplement/replay_index.jsonl)，包含成功、失败、未完成宏、熟牛肉缺装备、兔肉拾取及随后烹饪/进食失败。原始整局和末帧均保留，回放只是索引。

验收命令（repo根目录）：

```text
python -B -m evidence.agent2.phase0_v2_supplement.verify --root runs/demo/phase0_v2_supplement
```

原始校验结果见validation.log；首次Windows复跑因默认GBK读取中文预算失败，已改为显式UTF-8，错误日志保留，不修改录制内容。最终清单在校验日志冻结后生成，再独立执行manifest验收。整包散列对两负载目录的逐文件记录按repo相对POSIX路径排序，以UTF-8 JSON、sort_keys=true、ensure_ascii=false、separators=(',',':')、allow_nan=false计算SHA-256。排除清单自身、pycache及负载外本handoff；原始.tmp也包含散列。历史准备清单另存historical_preparation_package_manifest.json，不与本轮最终清单混用。两个负载目录各自的.gitattributes禁止Git换行转换，保证Windows/Linux检出保留证据字节。

旧Manager `ae1911ddc8b14e4c5551777c4812644acf266bb7`反向签收结论：**已审阅 / 对直接用于V2有异议**。36项原离线测试通过；旧9000刻狩猎截止、四肉词表、rabbit装备进展误判、61→67维接口边界及老师证据边界均有具体复现，见 [manager_review.md](../evidence/agent2/phase0_v2_supplement/manager_review.md)。本包未改课程评测、宏动作、观测定义、训练接口、旧数据或权重。由3号完成字段映射、掩码重算、数据试读/签收、训练准入及最终版本冻结；本原始包通过校验不代替这些步骤。

## 最终验收与远端收据

最终封存后再次执行任务书完整命令 `python -B -m evidence.agent2.phase0_v2_supplement.verify --root runs/demo/phase0_v2_supplement`，退出码0；原件、7个反例、11份runtime mock、8份修订mock和最终package_manifest全部通过。终态为 `raw_supplement_audit_passed_coverage_separate`、`package_verified=true`，`all_requirements_met=false`，`agent3_admission=pending`。该次最终输出作为本负载外收据记录，不修改已封存的validation.log或包字节。

清单包含77,769个文件，清单列出字节合计1,344,549,897。规范化清单记录SHA-256：`20e329b35b9f5ca5e3b18b16c427747637b188127b5049affcf3eb3304c2b0dd`。负载提交：[5f0e5feab30cfff4768ef868db9d166b9d6ec07c](https://github.com/Misttyi/Minecraft_Agent/commit/5f0e5feab30cfff4768ef868db9d166b9d6ec07c)；远端分支 `agent2/phase0-v2-supplement` 已回读为该提交。Git提交中的清单、中文注册文件和最后一局原始trace字节也已与通过核验的工作区原件比对一致。

负载远端回读确认时间：**2026-12-11T00:00:53+08:00**，距负责人缩减要求登记 **58.9分钟**，早于90分钟期限。本收据作为随后独立提交发布，不属于该负载散列。当前真实采集已终止，不再启动游戏。
