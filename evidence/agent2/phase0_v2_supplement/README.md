# Phase 0 V2 补采包（已关闭）

真实采集已关闭。旧16局未重采、未重标，旧 Manager 反向签收和已通过的准备工作直接复用；本次仅追加此前缩减掉的原计划世界。原始数据合包校验与覆盖达标分开判断，最终验收及发布 SHA 见页尾外部收据。
**最低覆盖目标：尚未全部达到。** 严格连续窗口签收为训练 1/2 个世界、验证 4/1 个世界。缺少规范装备→进食链的肉类：cooked_beef, cooked_porkchop, cooked_chicken, cooked_rabbit, rabbit。

累计24次启动、25825次预扣宏、25811个完整动作；新增8世界，旧16局原件与签收直接复用。

最终结果、缺口、负载提交和包散列见handoff/agent2_phase0_v2.md。registration.json及live_accounting/ledger.json保存实际预算和首次时钟；restoration/保留历史与恢复登记。

原始录制N动作对应N+1边界，未完成调度、已返回子步骤和.tmp片段均保留。老师特权诊断隔离，候选按世界分侧。覆盖不足不等于原始数据校验失败；3号准入另行签收。

复验：python -B -m evidence.agent2.phase0_v2_supplement.verify --root runs/demo/phase0_v2_supplement

Full required audit passed:24 real worlds,25811 complete actions,612 candidate windows;7 negatives rejected;15 runtime mocks and8 historical revision mocks verified. Coverage remains incomplete; see final_validation.json and gaps.json.
