# Phase 1.1 · 任务书 A · Manager 修复与固定权重验证

**执行人是原 Phase 0 Agent，任务阶段为 Phase 1.1。** 修复首木后的生产、停滞恢复、庇护推进与食物触发，发布一套 B 可直接承接的 Manager 和接口。全部验证沿用 Phase 1 第 4 轮 BC 权重。本轮工作只用现有数据、权重和标准观测，Agent 2 与 DAgger 留待其他安排。[任务索引](../README.md) · [B 任务书](conditional-bc.md)

## 1. 基线和文件所有权

在独立 checkout 从 `cf2eb4538774914665974c0b0b424fdbc4200cf5` 开 `phase1-1/manager-fix`。这是已核对的 `agent3/phase1-skill-bc-v2` 本地交付；GitHub 尚无该 Phase 1 分支。启动时记录 HEAD、worktree 和固化版本，其他机器使用团队提供的同提交来源。输入位于该提交的：

- `handoff/agent3_phase1_v2.md`、`handoff/phase1_progress.md`，以及 `runs/bc/phase1_skill_bc_v2/{routes.json,dispatch.json,condition_map.json,protocol.json,lock.json}`。
- `runs/bc/phase1_skill_bc_v2/conditional/bc.pt` 为第 4 轮部署权重，SHA-256 `6ab01d8e523fcef935240fd75b760bc86458304d94377e8ac6f88b498c61d883`。核对前后散列。数据引用 `runs/demo/phase0_v2/`，包 SHA-256 `5b8d57eeab9fc49fa58196e3f91f755a93f3cdd430d111deda69d1a16df8fe9e`。
- `runs/bc/phase1_skill_bc_v2/eval/{development,holdout}/` 的逐宏、标准状态、POV 和启动账。五个完整世界中三局取木，峰值分别 1、2、3 根。9,000 刻等历史设置和 Python 3.8 中止局保留来源。中止局的合法动作序列可复核到制具，但实际逐宏后态和 BC/控制来源均不全。
- 复核确认在 10,800 刻前，共 1,352 个 `craft_planks` 合法边界，978 个仍分派采集或导航，合成分派为 0。当前 `recipe_rule` 同时卡在 `log > reserve_logs` 和首台之前合算 11 板。真实证据优先修调度，再判断低层模型。

**A 独占** `mc_rl/survival_manager.py`、`mc_rl/skill_agent.py`、`scripts/phase1_1_manager.py`、`runs/bc/phase1_1_manager/` 和 `handoff/phase1_1_manager.md`。A 配置专有 `routes.json` 与 `dispatch_epoch04.json`；B 独占模型、训练、派生映射、采样和其候选 dispatch。现有 `scripts/phase1_skill_bc.py` 和旧运行目录留作复现入口，新增验证脚本可复用其回放、结算函数和课程环境。原始数据、课程 `survive_day/`、`mc_rl/tasks.py`、官方 action mask、正式提交及权重无写权限。任务内实现、阈值夹具和已有机器上的有界运行可自行完成；新增环境安装、下载、付费或超额另报。

## 2. 实施顺序与可执行验收

| 步骤 | 必做与通过口径 |
| --- | --- |
| **A1 生产调度** | 改 `recipe_rule` 和 `phase1_day_rule` 的条件。无首台、白天安全、缺板且第 1 根原木使 `craft_planks` 合法时，下一宏边界派发加工。已够 4 板时先制台；背包含台优先合法放台；已知台在远处且材料够时返台，缺料先补缺。按一件需要的工具逐步推进当前合法配方，已有木棍可直走可用工具，工具入包后按挖矿/战斗目标安排装备。资源预留在当前可推进步骤之后生效。用状态序列覆盖 0/1/2/3 根原木、8 板/0 棍、台已携带/台远、低饱食抢占。对明确合法步骤，BC 选错配方或执行后无效果连续最多 2 次，再用同一有效 mask 的目标配方规则回退；放置失败优先换位。测试实际库存、台的位置证据、主手变化和 `action_repeat=1/8` 的结算。 |
| **A2 无进展与回退** | 复用已发动作历史、位置、pitch/yaw、库存变更和目标的进展计时。首版阈值配置化。采集至少 3 次挥砍、累计至少 144 刻且原木未增、水平位移小于 0.6 格才触发换位。对 8 个宏的历史检查单动作和长度 2–4 的重复模式，至少重复两轮且无任务进展，覆盖上下视角交替和持续转向。位移停滞只在试图移动时触发，合法合成/进食、主动挖坑和守夜有专用进展定义。连续 2 次放置未生效后换位/朝向再试。每次循环最多 2 次恢复尝试、每次最多 4 宏，随后退出当前尝试并冷却。测试能打断真实短循环，也能放行一次未产出和合理的长动作。阈值可用已有回放微调一次并记录依据。 |
| **A3 庇护推进** | 分开选址、挖掘、封顶、稳态验证和守夜。主动选址连续 2 次等待且无进展时切换到选址/建造规则；在合法、干地、安全且已有适合信号时沿用已证实的树荫入坑与三格封顶路径。库存扣减和遮天只作代理，真实封顶另核物理放置与可复核回放。未完成或超时换位，稳定后再允许验证与守夜。测试重现 864 次站点 `sneak` 的入口，并证明不会复发为无限等待。 |
| **A4 食物与狩猎** | 按五局 `food=20`、肉量为零的事实，核对原 `life_stats.food`、`snapshot/plain_state`、trace、缺字段默认值、实际世界规则和日志层。用静态值 20/15/5、有/无肉、日落前/后验合法装备、进食和狩猎触发。正常观测为 20 的真实零机会单列。已有 B 方案的 `start_until/continue_until` 及优先级保留并测试，缺氧与急性危险优先；实际进食要求同种肉减少且 food 上升。定位观测错误才修改适配；游戏饥饿机制和配置保持课程原样。 |
| **A5 回放与冻结验证** | 用旧完整 trace 的标准前态复现首次合法制板被跳过的边界，回放只作分派测试。新动作的后果用 mock 或实机实测。用现有 Phase 1 10 项联调及 A 新增的场景，验证合法 mask、Python 3.8、缺氧/掉血、跨局重置、规则和 BC 出手来源。固定第 4 轮权重，做下节两个真机回归，产生 B 可复用的窗口和限制。 |

## 3. 真机预算与阶段完成条件

Phase 1 的 **6 次启动、95,736 游戏刻、约 1,647 秒**已记录，含一次中止。本轮采用单独的冻结评测账，课程在线训练额度此次使用 0 决策/0 局。A 在已有 v1.2.0、MineRL 0.4.4、Python 3.8 的容器或 Linux 运行，64×64、`detector=None`、repeat=1、贪心选动作。

| A 回归世界 | 用途 | 每局上限 |
| --- | --- | ---: |
| `91031347` | Phase 1 曾取到首木，验证首个合法加工及后续制台链 | 13,000 刻 |
| `91031409` | Phase 1 曾规则封顶，验证首木后的调度和黄昏推进 | 13,000 刻 |

A 合计最多 **2 次真实启动、26,000 游戏刻、3,250 次宏决策、30 分钟墙钟，单实例**，任一到顶即停，失败启动照计。无额外付费。首木有机会时，实际记录 `legal_tick → dispatch_tick → macro_tick → inventory/result`。黄昏抢占、无树木/无食物等自然条件写分母。实机若只出现生产链部分行为，交实际现象及复现窗口。能判定路由错误已修复、入口测试均通过、无新的非法动作或安全回退失效，便可冻结并交接；真机因技术依赖阻塞时，用回放/测试交可复验部分，明确 B 的训练重点暂按已知证据。单项技能没有自然机会时无需耗尽额外局数。

## 4. 给 B 的唯一接口交接

A 在 `runs/bc/phase1_1_manager/interface.json` 冻结以下项目，B 可并行提出条件需求，A 在固定权重试跑前锁定可运行的版本，试跑后将实际限制一并封存：

- `contract_version = "phase1.1.v1"`，上游提交、数据 SHA、固定权重 SHA、运行 `routes.json`、动作表/配置散列，旧条件名与 ID 映射。模型调用为 `policy(obs, condition: str) -> float[33]`；`obs` 是当前标准 `pov:uint8[64,64,3]`、`vec:float32[67]`、`mask:bool[33]`。声明用到的细/粗条件、验证不足时的限制、路由安全否决与回退。
- 默认保留已有 `goal:navigation`、`goal:gathering` 和 `goal:shelter`，`goal:shelter` 只用于主动选址或建造，稳态使用原 `shelter/verify` 或规则，`survival/hold_night` 单列。若确需新条件，A 和 B 在冻结前登记训练来源。A 固定权重验证使用已支持的原条件或规则回退，B 候选按同一 contract 的新增 ID 加载。
- `trace` 至少含 `seed, episode_id, macro_step, tick_before, tick_after, requested, actual_condition, action, action_source, course_mask, effective_mask, fallback_reason, progress, success, failure` 与 POV 引用。区别“未触发、被抢占、BC 未选目标动作、已发动作无效果、规则成功、混合成功”。用实际结果说明 B 该优先优化的切片。

## 5. 交付位置与执行入口

从 repo 根提供 A 的新验证入口（不覆盖旧 CLI），接入原 `run_episode` 所用标准接口和回放结构，读新 `--run`、独立权重路径和协议。

```bash
python -B -m unittest discover -s runs/bc/phase1_1_manager/tests -p 'test_*.py' -v
python -B scripts/phase1_1_manager.py replay --run runs/bc/phase1_1_manager
python -B scripts/phase1_1_manager.py eval --run runs/bc/phase1_1_manager --env mock
xvfb-run -a python -B scripts/phase1_1_manager.py eval --run runs/bc/phase1_1_manager --env minerl
```

`runs/bc/phase1_1_manager/` 保存 `interface.json`、`routes.json`、`dispatch_epoch04.json`、`protocol.json`、`lock.json`、测试、回放窗口、`eval/` 日志及预算账。用独立评测锁绑定冻结的旧 checkpoint 和**新** Manager 配置；旧 loader 对旧 routes 散列的检查留在旧入口。给 B 的 `handoff/phase1_1_manager.md` 记录提交、全部散列、短跑结果、失败与复现命令、建议训练切片。B 可在分析期建立分支，正式训练以此冻结提交为父级或合入其完整补丁后再开始。
