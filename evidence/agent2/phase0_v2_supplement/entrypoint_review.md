# 真实录制入口审查（执行中更新）

负责人在本 chat 明确确认已提交的 runtime 入口，以及24次启动/reset、48,000次宏决策、28,800秒、单实例额度。确认原文、实际额度和源文件绑定已登记于 registration.json，首次登记提交e750bc9。原入口实现提交4607ded，负责人所确认准备收据5eecfb0；runtime.py 的 SHA-256 仍为 a82485e1f3c500679c642b04f1b2a7066c86bd9b69e4b73412ea1b5d86ec4220。

真实入口是 `python -B -m evidence.agent2.phase0_v2_supplement.runtime --kind minerl --seed <计划内种子>`。batch_collect 依次调用同一入口。实际使用已有WSL Ubuntu-24.04、MineRL0.4.4、Python3.8.16、Java8、Xvfb，64×64 RGB、action_repeat8。commands_live.jsonl 索引已经执行的启动组；它依据工具执行记录和持久化账本重建，不冒充逐秒原始终端日志。每局 worker.log、request.json 和 source_snapshot 保留原件。

任务书允许在本 evidence 目录维护录制专用控制器。当前实际版本为revision5（登记cbd85c2），复用冻结旧老师2f82e0e的陆地寻路、跑跳与沿岸游泳。revision2限制无果取材并允许无武器低饱食搜索；revision3复用陆地路径；revision5修复真实004中缺氧时误走陆地挖掘，以及真实005中小动物瞄准容差导致的连续打空。revision4只用于诊断测试，未真实启用。每次仅在原录制关闭、锁清理后维护，保存上一注册与修订原因；所有历史世界保留当时源码。负责人原入口/预算授权保持原文，不冒充其逐版签字。真实总账起始时钟、已用次数、宏计数、官方代码和计划均未重置或放宽。

survive_day正常出生空背包；food<=15且十肉总量0才触发狩猎。先作固定公开扫描，后续实体、射线、网格定向全部teacher_only。Chicken/Rabbit精细瞄准仍依赖老师证据，并不因此成为视觉候选。阶段是老师意图；完整链须另看连续POV，原始命中、拾取、吃下分别依据同对象血量及标准库存/主手/food核对。抢占后恢复的命中和拾取不自动拼成未中断完整链。近敌撤退及沿岸恢复也保留其特权依据。

runtime在环境构造之前核对确认人、出处、入口、源散列、计划和实际上限。真实启动前扣reset、决策前扣宏，失败和未完成动作不返还。全局墙钟从首次真实预留累计，包括中间等待；监督进程覆盖构造/reset/step/close，独立终止自己启动的进程组。实际多次人工结束代表性窗口也保存明确操作原因；底层KeyboardInterrupt记录不是用户取消，更不是自动成功标签。单实例现场检查已执行。旧 record.py 仍是诊断入口，不能替代 runtime。

live_io逐边界保留原POV、67维向量、33位前掩码、标准库存/手持/生命/food、实测survival_steps及老师诊断。N动作对应N+1边界，每个已返回物理子步骤另存，末端未完成调度与.tmp残片保留并独立统计。原始数据不改；分析及候选切片另存。原件散列、前mask合法性和前后态对齐逐局检查，最终全量verify须在关闭采集后执行。

已验证：runtime原13项mock边界/预算/锁/失败检查；revision3的5项、revision4的6项、revision5的8项控制器检查；对应32动作/33边界隔离mock；7项事实分析反例检查。真实004的死亡证明mock不能替代环境效果验证，已留原件并修正。当前真实补采仍在进行，最终覆盖和3号准入尚未完成，不能以测试通过替代完整验收。

正式交付时，source_versions.json和episodes.jsonl将分别标明官方、采集器、老师提交与源码SHA；source_versions中已用git blob逐项核对。最终训练接口、字段映射、掩码重算、准入及版本冻结仍由3号执行。
