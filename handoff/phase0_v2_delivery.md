# Phase 0 V2 · 联合交付登记

**当前 `blocked`。独立适配候选可复验，联合签收与训练包冻结待 2 号实际补采包。**

- 任务书提交 `998d81d0137bd4e0e3a29eb51926983789e25949`。执行分支 `agent3/phase0-v2-adapt` 从官方 `3add573f62ec1aad576012ef38c02cc73bac0edb` 创建。旧包 `integration/phase0@2f82e0e` 的 SHA-256 为 `21a71dcd484bdae933e0d4a5372f35ab6a0625044700bca8149a69ef45359089`，规则来源为 `ae1911d`。旧包原版验证器已重新实际加载训练 13,514、验证 6,252 行。
- [候选 schema](../runs/demo/phase0_v2/schema.json) 固定 67 列、33 动作、35 个合法技能阶段配对和指纹。迁移试审按旧快照中的有名字段和所有任务 one-hot 逐项比对，核算补零后可重算/不可证明的旧掩码。旧录制未知主手、掩码依赖缺证库存、以及新版效果已变的 `dig_down`/`seal_above` 均隔离。未发布活跃迁移清单。
- 旧包迁移试审覆盖 54 个世界。可证明新版前掩码的旧行是训练 6,714 / 13,514、验证 931 / 6,252。其余训练 6,800、验证 5,321 行有待更完整的标准前态或移入诊断。计数是行级候选，联合验收还须根据连续窗口重新计数。
- [生命周期和禁用条件](../runs/bc/phase0_manager_v2/rules.md) 记录 1/8 队列、十种肉、狩猎/敌对开关与零样本回退。 [运行日志](../runs/bc/phase0_manager_v2/validation.log) 记录真实测试命令与退出码。
- 目前远端未找到 `agent2/phase0-v2-supplement` 及 `handoff/agent2_phase0_v2.md`。实际补采提交、包散列与对 `ae1911d` 的反向签收均待取得。新版低饱食各侧分母、前 POV 支持、动作前后帧、原生挖掘封顶及新增肉类真实进食继续待核。当前未启用狩猎或敌对迎击，BC 准入表为空。
- 本阶段真实新启动、学生学习交互、optimizer updates、支出均为 0。证据来自冻结的历史包和诊断 mock/合成用例。

```bash
python -B scripts/phase0_v2.py legacy --legacy LEGACY_CHECKOUT
python -B scripts/phase0_v2.py audit --supplement runs/demo/phase0_v2_supplement --legacy LEGACY_CHECKOUT
python -B scripts/phase0_v2.py verify --data runs/demo/phase0_v2
python -B -m unittest discover -s runs/bc/phase0_manager_v2/tests -p 'test_*.py' -v
```

新包接收后按任务书完成原包验证、世界冲突隔离、真实证据复核、条件覆盖统计和统一版本冻结。以后续项目负责人确认的联合提交作为 Phase 1 起点。
