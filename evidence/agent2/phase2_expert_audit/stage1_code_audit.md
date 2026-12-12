# 阶段 1：专家与真实调用链审计

基线：`1f39de9b8449d0ad011ceedf4ce53141da6719c0`。DAgger 调用链：`e13a777e83ed9941a15b00ec1ee5b362534d60c1`。任务书固定 `d9076f4`；以用户指定的修正版报告 `039ff9d` 覆盖任务书中的旧报告引用 `0ef296d`。来源字节及 SHA 见 `input_manifest.json`，函数起止位置见 `stage1_probes.json/source_anchors`。

## 真实入口，而非函数名推断

`collector.py:DaggerCollector.__call__ → _intercept → TeacherSidecar.query → begin_boundary → snapshot(raw, teacher.mem), extract(raw) → SupplementTeacher.act(state, priv, mem, tracker)`。DAgger 的 `teacher_controller.py` 与指定基线控制器 Git blob 内容一致。学生模型获得单帧 POV、67 维 vec、33 维 effective mask 和 condition；专家没有获得这些数组的接口，只获得平铺 state、特权字典、自己的 memory/tracker。控制器没有任何 POV 像素访问。不能把“同一 raw 来源”误写成“专家使用与学生相同的信息”。

`SupplementTeacher.act` 的 air 恢复优先于敌人撤退，敌人撤退优先于做饭/吃饭/庇护/准备工具/狩猎/导航。DAgger 查询的是这个完整调度函数，不是按学生 gathering 条件直调 `chop_toward`。教师意图、学生实际 condition 与实际动作须分别审计。采集器的验证/条件问题归 Agent 3，不在本分支修复。

## 五项结论

| 问题 | 代码与执行证据 | 学生可学习性 / 处理 |
|---|---|---|
| P0 chop_toward | controller.py:377–452，直接从 `priv.logs` 选高度 -0.5..3.6 内、未拉黑的最近格子，再由相对坐标算 yaw/pitch。这个“reachable”只是高度筛选，不是路径可达证明，也没有 POV 可见性门槛。射线命中时可直接 chop。探针 `hidden_log_side` 保持公开输入相同、只换隐藏树坐标，得到左右相反转向。 | **不能声称具备基于学生 POV 的树干定位能力**。当前帧中确有可辨识目标且动作方向/结果一致的子集仍可逐条复用；目标在画外/遮挡或只存在于网格的定向标签不准入。将其改为像素定位器属于新能力设计，停止这部分补采规划。|
| P0 原木掉落物 | privileged.py:41–51,81–100,123–129,197–219；实际 EntityTable.from_hero 离线调用把 `type=log, quantity=1` 编码为 11，extract 解码成通用 `item`，树种/物品类型丢失；`nearest_drop` 只看五种肉。探针 log-only 返回 null，混入更远 beef 返回 beef 距离4而非原木距离2。controller wood/craft 没有独立原木掉落拾取目标；hunt:642 的通用 item 只在此前动物 sighting 附近短暂启用。 | **当前专家无法可靠识别和定向拾取原木掉落物**。走动时偶然入包不能证明此能力。只增加 log 编码不能解决学生不可见目标或缺失拾取策略；不得伪称修复后可学。最小修复范围评估留阶段3。|
| P0 combat/retreat | controller.py:1537–1551 查6格内命名敌人、精确相对坐标直接算背离方向，没有视野/遮挡检查；不是转向敌人，而是转到背敌方向再 sprint_jump。探针 `hidden_enemy_side` 同公开输入产生反向转身。Expert.combat:1065 只在 Expert.act combat 任务路径调用；本次 SupplementTeacher.act 并不调用它。fight:1043 对 Creeper逃离、对其他敌人追击同样依赖实体表。 | **通用单帧撤退标签不合格**；只有当前 POV 威胁与可行逃离方向均可验证的子集才可能成立，尚无此能力闭环证据。不得把 Agent 3 未实现可选技能验证当成专家不会返回动作，也不得把会返回动作当成有效撤退。|
| P1 夜间撤退/脱困 | sprint_jump:244 → in_danger/_hazard_ahead → go_home或固定转向。_hazard_ahead:167读取地形网格，6次危险转向后有12次忽略危险冷却；探针 `hazard_cooldown` 相同地形输出危险 true/false。_go:151 有 stuck模4分支；swim_to_shore:204 的干岸选择依赖网格和历史；go_home:194 依赖记下的出生点。敌人消失于6格阈值即退出敌人分支，没有“已脱离且稳定安全”的闭环判据。 | **证据不足，不能从代码保证真实有效**。读取91031611已有回放验证可见威胁、位移和结局；不启动新环境。Manager调度/退出归Agent3，专家网格导航及冷却依赖单列。|
| P1 内部记忆 | reset:83 建立 attempts/blacklist/no_progress/chops/target/wander_steps/随机状态等；chop_toward跨调用递增，失败时拉黑/随机转身。7组同公开输入对照中，隐藏目标/敌人和5组内部记忆分别改变输出；均仍满足宏mask。 | **单帧标签具有不可观测历史依赖**。并非所有历史量都隐藏：学生vec已有缩放ticks、stuck、damage_recent和home方位；但目标尝试数、黑名单、查询次数、chops、搜索路线不在输入中。只保留不受这些隐变量决定且有公开目标证明的行，不把随机/记忆退出动作作为精确单帧正标签。|

## 特权信息对照表

| 信息 | 专家实际使用 | 学生现有输入可见性 | 依据 / 后果 |
|---|---|---|---|
| POV像素 | 否 | 是，64×64×3 | act签名及整个controller无POV像素访问；不得引用“visible goal”注释代替视觉算法。|
| 67维vec | 不直接读vec，读其上游state | 是 | features.py:vectorize；有缩放、clip、one-hot和信息损失；不是state全量。|
| 实体精确坐标/类型 | 是，猎物、肉、敌人、通用item | 否；只有画面中可辨认的局部外观 | privileged.extract/EntityTable，附近32×8×32、最多24项，不限视野/遮挡。|
| ray | 是，方块/实体类型、距离 | 不直接可见；POV中心可能支持类别，不能给精确距离真值 | chop_toward、hunt、fight、_go。|
| grid/logs | 是，21×9×21，含背后/遮挡结构 | 否；只能看到投影表面 | extract、_blocks、_hazard_ahead、swim_to_shore、explore_land。|
| 内部目标/失败记忆 | 是 | attempts/blacklist/no_progress/chops/target等不在vec/condition | 探针对照；随机种子与查询节奏也不在单帧输入。|
| 完整state | 是 | 部分 | x/y/z绝对坐标、table_offset/furnace_offset原始距离不在67维；yaw是sin/cos，pitch缩放，库存log1p；新肉类主手归other。air/life/food等可读。|
| EpisodeMemory | 是 | 部分 | vec有home方向/dist、stuck、damage_recent等，不能笼统称全部隐藏；mem.last_macro与精确table/furnace坐标没有完整编码。|
| TaskTracker | 是，累计collected、events、max_dist等 | 不完整 | 相同当前库存不等于相同历史累计收集；做饭/工具优先级因此可能不同。|
| 教师任务/种子特定偏好 | 是 | condition不编码教师全部调度状态 | SupplementTeacher.__init__物种偏好表，cook_started、cook_prep_done、hunt_started/cool_until；DAgger种子不在偏好表，但时序状态仍在。|

## 阶段门槛

阶段1代码审计完成，9项离线探针通过，MineRL启动0。以上仅证明依赖/缺陷，不证明真实纠正有效。停止隐藏目标定向、原木身份丢失下的拾取、未验证夜间撤退的补采规划；进入阶段2复核现有证据，允许用现有真实前后态缩小可复用子集，不允许用增加样本数掩盖缺陷。
