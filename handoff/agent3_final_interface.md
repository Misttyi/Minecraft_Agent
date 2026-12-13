# Agent 3 · DAgger1.4 控制修复与接口

基点 850fe5e，包含原始策略 92a577f 和[三个历史案例](dagger14_diagnosis.md)。所有改动隔离在新增模块。沿用冻结的 DAgger1.4 时序参数、空间编码器和 M1.3 安全调度。无模型融合实验，无参数更新。

## 变更

- [资源控制](../mc_rl/agent3_final.py)在第一次挥击前检查时序接触和转向建议，阻止旧空间响应覆盖负接触下的重瞄。负分仅在近期视角、位移、局部 RGB 均值和纹理强度相符，且动作建议和中心响应一致时允许有限例外。双砍保留，实际库存增加和危险抢占可提前结束。跟踪只提供短时一致性证据，无法证明是同一实体。进入恢复后达到水平位移目标即重新感知。采矿继续使用有界换向。没有给动物或煤矿增加不可观测的真值。
- [M1.3](../mc_rl/survival_manager.py)已有 depth、three_deep、start_recovery、recovery_step，缺口在上层调度。用独立站点记忆调用这些函数，避免修改共享管理器。真实开挖坐标为基准，偏出半径即失效，不继承远处矿井的高度。先检查退出，再发动作。同址最多 4 次放置，验证不清空次数；放置消耗、同井深度及不可见天空共同确认成功。换位用已有上限，耗尽后 hold_night。保底守夜并不表示成功封顶。
- 离线运行 python -B -m scripts.agent3_final_check 与 python -B -m unittest discover -s runs/bc/phase1_3_manager/tests -q。M1.3 的 8 项测试通过。[回放结果](../runs/bc/agent3_final/tests.json)含接口单测，Mock 仅检查调用契约。旧工具世界 16 个起始决策仅 1 至 2 个仍准入，区间来自旧日志缺图时对局部一致性的两端假设，不能推断重跑后拿木。7 个重瞄建议均恢复。112 个换位片段中有 80 个可提前恢复感知。对旧封顶轨迹，首次偏离为重新局部开挖；强制固定无进展现场仅 4 次封顶，随后有界换位和保底。回放不能证明实际安置成功。

## 统一接口

从仓库根目录加载。输入为项目标准观测和 AgentEnvView，按真实 survival_steps 传 tick。每局新建实例或显式 reset 并更换视图。完整执行示例参见 scripts/phase3_eval.py 的 episode。

```python
from mc_rl.agent3_final import load_agent
agent = load_agent("survive_day")
action = agent(raw, view, tick=tick)
record = agent.last_transition
```

策略依赖原始 runs/bc/dagger14/bc.pt，交付目录中 bc.pt 是同字节副本。不能将单个时序 state_dict 载入旧的单网络模型。空间、条件、Manager 和掩码依赖须保留。使用 64×64 RGB、67 维向量、33 宏和 39 条件。请勿把旧 61 维接口直接拼接使用。

## 动作记录约束

[边界适配器](../mc_rl/agent3_actions.py)在所有后处理后、宏展开前记录动作。仅在新宏开始的调用读取并保存 last_transition，中间帧该值为空。使用 action 整数和 old_logp，proposed 是最终采样前的控制建议，原始模型建议另见日志 grid。掩码顺序为 course、effective、support，最后一项才是执行分布的支持集。宏在后续帧可能因危险被抢占，按真实执行长度、边界 interrupted、下一观测与终止信号结算；不得把宏内部每帧当作一次新采样。

- 正式推理为确定性。实际宏分布是单点，logp 为 0，不可拿原始网络 logits 给控制器选中的动作补概率。
- 另提供 sample_moves=True 的可选接口，只有合格的移动边界可从合法移动子集抽样。所有其他边界保持单点，不参与 actor 比率。采样发生在最后一步，之后没有动作改写。agent.actor 是可求导的独立时序副本，冻结的路由与控制逻辑始终使用 agent.temporal。演示掩码与执行支持集不应混用。
- 用 distribution(agent.actor, record) 在同一份已保存上下文和支持集上重算概率。保持 actor.eval() 关闭 dropout，梯度仍可计算。不要在更新时重新运行状态机来重建历史分布。接口测试覆盖 58 个采样边界，其中 56 个可采样，17 次偏离控制建议，最终动作均与实际下发一致，回放 logp 误差小于 1e-5。未作真实随机策略评测。
- 这里只交付 Agent 3 的动作与状态接口。没有价值头、回报计算、训练器或跨进程采样实现。后续工作由接收方自行安排。
