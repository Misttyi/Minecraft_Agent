"""Write a closed-collection receipt draft from audited facts; hashes are appended after freezing."""
import csv,json
from datetime import datetime,timezone,timedelta
from .record import H,OUT,ROOT

def read(p):return json.loads(p.read_text(encoding='utf8'))
def lines(p):return [json.loads(s) for s in p.read_text(encoding='utf8').splitlines() if s.strip()]
def local(t):return datetime.fromtimestamp(t,timezone(timedelta(hours=8))).strftime('%Y-%m-%d %H:%M:%S')
def main():
 assert not (H/'batch_collect.lock').exists() and not (H/'live_accounting/active.lock').exists()
 g=read(H/'gaps.json');b=g['budget'];l=read(H/'live_accounting/ledger.json');s=read(H/'live_summary.json')
 baseline=read(H/'restoration/baseline/ledger.json');owner=read(H/'restoration/owner_registration.json')
 assert all(a.get('ended') is not None for a in l['attempts'].values())
 new={k:a for k,a in l['attempts'].items() if k not in baseline['attempts']}
 reviews=[r for r in lines(H/'manual_chain_reviews.jsonl') if r.get('complete_chain_confirmed')]
 meals=list(csv.DictReader((H/'meal_coverage.csv').open(encoding='utf8',newline='')))
 fragments=lines(H/'incomplete_fragments.jsonl');extra=sum(r['additional_observed_ticks'] for r in lines(H/'substep_reconciliation.jsonl'))
 txt=['# Phase 0 V2：恢复补采后的 2 号交付', '',
 '真实采集已关闭。旧16局未重采、未重标，旧 Manager 反向签收和已通过的准备工作直接复用；本次仅追加此前缩减掉的原计划世界。原始数据合包校验与覆盖达标分开判断，最终验收及发布 SHA 见页尾外部收据。', '',
 f"**最低覆盖目标：{'已达到，仍待3号准入' if g['coverage_minimum_targets_met'] else '尚未全部达到'}。** 严格连续窗口签收为训练 {g['low_food_complete_worlds']['train']}/2 个世界、验证 {g['low_food_complete_worlds']['validation']}/1 个世界。缺少规范装备→进食链的肉类：{', '.join(g['meat_types_without_any_equip_eat_chain']) or '无'}。", '',
 '基线 `3add573f62ec1aad576012ef38c02cc73bac0edb`；分支 `agent2/phase0-v2-supplement`。可写范围仅两个补采目录和本 handoff，官方代码、宏动作、训练接口未修改。学生决策与参数更新均为0。', '',
 '## 预算与复用', '',
 f"负责人先批准24次/48000宏/8小时/单实例，后缩减到16次，再明确恢复缩减部分。恢复登记时间：北京时间 {local(owner['registered_epoch'])}；首次时钟始终为 {local(l['started'])}，原累计截止 {local(l['started']+28800)}，包含局间等待和此前交付间隔，未另开8小时。", '',
 f"本次新增 {len(new)} 次启动、{b['charged_macros']-baseline['reserved_macros']:,} 次预扣宏决策；旧16局的15,404次消耗未清零。未运行种子的分侧保持原样，8个新增世界均使用官方survive_day。最后6局单局上限从1200秒分配为1500秒，仍受原全局截止约束。", '',
 '| 项目 | 已用 | 总上限 | 未用 |','| --- | ---: | ---: | ---: |',
 f"| 启动/reset | {b['reset_attempts']} | 24 | {b['remaining_resets']} |",
 f"| 预扣宏决策 | {b['charged_macros']:,} | 48,000 | {b['remaining_macros']:,} |",
 f"| 至末局封存的累计墙钟/秒 | {b['elapsed_through_last_finalization_seconds']:.3f} | 28,800 | {b['remaining_wall_at_last_finalization']:.3f} |",
 '| 并发实例 | 1 | 1 | — |','',
 f"原件包含 {b['completed_macros']:,} 个完整宏动作、{b['pending_dispatch']} 个未完成调度、{len(fragments)} 个原始.tmp片段。已返回物理子步骤比完整边界多观测 {extra:g} 游戏刻，单列核对，不估算未返回步骤。失败、筛查和受控窗口关闭都不返还预算。", '',
 f"旧负载提交 `{owner['baseline_payload_commit']}`，旧收据 `{owner['baseline_receipt_commit']}`，旧包 SHA-256 `{owner['baseline_package_sha256']}`。历史收据及旧清单在 `evidence/agent2/phase0_v2_supplement/restoration/baseline/`。最终校验核对旧16局文件集合及散列未变。", '',
 '## 本次新增世界', '', '| 世界 | 侧 | 完整动作/预扣 | 最后游戏刻 | 结束状态 |','| --- | --- | ---: | ---: | --- |']
 for k,a in new.items():txt.append(f"| {k} | {a['split']} | {a['completed_macros']}/{a['reserved_macros']} | {a['observed_ticks']:g} | {a['status']} |")
 txt += ['', '每局原始状态保留：KeyboardInterrupt表示有明确理由的受控窗口收尾；wall_timeout表示监督截止，不改写成成功。017的worker报告episode_end且末态生命0，监督器在关闭阶段记录wall_timeout，两种原始记录均保留；024末态生命1，不能记作死亡。逐局source_snapshot说明实际控制器。', '',
 '## 事实与连续复核', '',
 f"真实世界分母：{g['denominators']['real_resets']}，其中survive_day {g['denominators']['by_task'].get('survive_day',0)}、hunt {g['denominators']['by_task'].get('hunt',0)}、eat {g['denominators']['by_task'].get('eat',0)}；训练 {g['denominators']['by_split']['train']}、验证 {g['denominators']['by_split']['validation']}。自然低饥饿狩猎尝试 {g['low_food_hunt_attempts']} 次；food≤5触发 {len(g['food_le5_triggers'])} 次，详见events.jsonl/gaps.json。候选窗口 {s['candidate_windows']}，实际进食 {s['actual_meals']} 次，显式装备→进食链 {s['equip_eat_chains']} 条。", '',
 '| 已签收世界 | 物种 | 连续动作区间 | 触发food |','| --- | --- | --- | ---: |']
 for r in reviews:txt.append(f"| {r['episode_id']} / {l['attempts'][r['episode_id']]['split']} | {r.get('species','')} | [{r['start']},{r['stop']}) | {r.get('trigger',{}).get('food','见原件')} |")
 txt += ['', '连续帧复核与散列见manual_chain_reviews.jsonl；进食见manual_meal_reviews.jsonl；回放索引见replay_index.jsonl。画面外坐标、网格、射线和对象ID仅在诊断侧，teacher_only/uncertain/setup不进入学生候选。后来入画不倒推前行动作可见。抢占后恢复不拼接成未中断链。', '',
 '五动物表内数字为“确证命中世界数 / 对应肉入包世界数”，不是挥击或仅看见次数。', '', '| 物种 | 训练 | 验证 |','| --- | ---: | ---: |']
 for animal in ('Cow','Pig','Sheep','Chicken','Rabbit'):
  row=[next(x for x in g['species'] if x['species']==animal and x['split']==side) for side in ('train','validation')]
  txt.append(f"| {animal} | {row[0]['hit_worlds']} / {row[0]['pickup_worlds']} | {row[1]['hit_worlds']} / {row[1]['pickup_worlds']} |")
 txt += ['', '十种肉表为“实际进食次数 / 显式equip_meat→eat链数”。实际吃下但缺显式装备的010熟牛肉仍不充当规范链；016兔肉拾取前没有任何攻击，仍不充当兔命中。', '', '| 肉类 | 训练 | 验证 |','| --- | ---: | ---: |']
 for meat in dict.fromkeys(r['meat'] for r in meals):
  row=[next(r for r in meals if r['meat']==meat and r['split']==side) for side in ('train','validation')]
  txt.append(f"| {meat} | {row[0]['actual_meals']} / {row[0]['successful_chains']} | {row[1]['actual_meals']} / {row[1]['successful_chains']} |")
 txt += ['', f"缺失肉类×分侧组合 {len(g['missing_meat_side_combinations'])}/20，详见meal_coverage.csv。挖掘/封顶尝试覆盖训练 {g['new_dig_seal']['train']['worlds']} 个世界、验证 {g['new_dig_seal']['validation']['worlds']} 个世界，其中确证封顶分别为 {g['new_dig_seal']['train']['confirmed_seal_worlds']} 和 {g['new_dig_seal']['validation']['confirmed_seal_worlds']} 个世界。物理子步骤材料变化及顶格证据见seal_placement_evidence.jsonl。", '',
 '## 入口、修订与签收边界', '',
 'runtime保持原提交4607ded及SHA a82485e1f3c500679c642b04f1b2a7066c86bd9b69e4b73412ea1b5d86ec4220。017使用R11；018–019使用R12；020使用R13；021起使用R14。R11补烹饪/显式装备时序，R12补已收集资源后的工具收尾，R13改为四原木即开始制具，R14清除竖井中与玩家身体冲突的放置障碍。仅在已关闭世界边界启用，每版保留检查日志、隔离32/33 mock及源码快照。R13记录中继承的旧理由文字另有correction文件，实际代码和SHA未变。', '',
 '旧Manager ae1911ddc8b14e4c5551777c4812644acf266bb7已审阅、有异议，原36项检查直接复用：9000刻狩猎截止会漏真实晚期饥饿；旧四肉词表/进展判定不覆盖V2兔与熟肉；61→67维及老师诊断边界必须由3号处理。具体例证见manager_review.md。', '',
 '023 Sheep 的同对象命中、羊肉入包与熟羊肉显式进食成立，但全部track标注帧未能可靠辨认目标，故不计入严格完整链；原件及全部追踪帧拼图保留。R15导航修订在离线复现时失败，已拒绝启用，仅作为诊断保留，剩余世界仍用R14。', '',
 '3号仍负责字段映射、掩码重算、准入和版本冻结，本包不替代签收。额度停止后交付已通过部分及缺口，不用mock、挥击、对象消失或满饱食持肉代替成功。', '',
 '复验：`python -B -m evidence.agent2.phase0_v2_supplement.verify --root runs/demo/phase0_v2_supplement`。清单对两个补采目录按repo相对路径排序，UTF-8 JSON、sort_keys=true、ensure_ascii=false、separators=(",",":"),allow_nan=false；排除清单自身、pycache和负载外handoff收据。原始.tmp包含在文件散列中。', '',
 '## 最终外部收据', '', '待完成全量校验、冻结清单与远端回读后追加。']
 (ROOT/'handoff/agent2_phase0_v2.md').write_text('\n'.join(txt)+'\n',encoding='utf8')
 (H/'README.md').write_text('\n'.join(['# Phase 0 V2 补采包（已关闭）','',txt[2],txt[4],'',f"累计{b['reset_attempts']}次启动、{b['charged_macros']}次预扣宏、{b['completed_macros']}个完整动作；新增{len(new)}世界，旧16局原件与签收直接复用。",'', '最终结果、缺口、负载提交和包散列见handoff/agent2_phase0_v2.md。registration.json及live_accounting/ledger.json保存实际预算和首次时钟；restoration/保留历史与恢复登记。','', '原始录制N动作对应N+1边界，未完成调度、已返回子步骤和.tmp片段均保留。老师特权诊断隔离，候选按世界分侧。覆盖不足不等于原始数据校验失败；3号准入另行签收。','', '复验：python -B -m evidence.agent2.phase0_v2_supplement.verify --root runs/demo/phase0_v2_supplement','']) ,encoding='utf8')
 print(json.dumps(dict(receipt='handoff/agent2_phase0_v2.md',new_worlds=len(new),coverage_minimum_targets_met=g['coverage_minimum_targets_met'])))

if __name__=='__main__':main()
