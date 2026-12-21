# V15 Final ｜ 4 号交给 1 号

冻结分支 `agent4/v15-final`，父提交 `09c3f335633c2bf1dd145b0c99d22a75487a7eaf`。正式入口是仓库根目录 [submission.py](../submission.py) 中的 `agent`。默认执行全天生存 V1，64×64，action_repeat=1。每局换环境视图后自动重置。沿用受限移动采样。保留 1 号原有基线、集成代码和评测结果，建议在独立目录验证后再合入。

## 1 号接入顺序

在已安装课程依赖的 Linux x86_64 / WSL2 环境中，使用 Python 3.8、支持 weights_only 的 PyTorch 2.x、NumPy 1.x。实机还需要课程兼容的 MineRL 0.4.4、JDK 8 和可用显示环境。包里不含环境、游戏、数据集和训练缓存。已有可用环境不用重装。

```bash
git -c core.autocrlf=false clone --depth 1 --single-branch --branch agent4/v15-final https://github.com/Misttyi/Minecraft_Agent.git Minecraft_V15
cd Minecraft_V15
python -B -m scripts.check_v15
python -B -m unittest discover -s tests -p 'test_agent4_v15.py' -v
python -B -m unittest discover -s tests -p 'test_d14_training.py' -v
```

也可把交接 ZIP 解压到空目录，在含 submission.py 的根目录执行后三条。第一条自检读取历史结果和轨迹，核对冻结模型，并在两个 Mock 世界逐动作比对提交入口与 V15。预期输出 `V15_SUBMISSION_OK`。Windows 用户避免自动转换行尾，否则上游哈希检查会失败。

4 号的解压包在 Windows Python 3.12、PyTorch 2.7.1 下完成离线验证。4 号实测时游戏进程与推理进程分开，WSL 的游戏专用环境缺少 torch，不能单独运行正式评测。正式评测需要同一个解释器能导入 torch 和 minerl。建议在 1 号 Linux 课程环境先完成上述自检。

正式评测由 1 号在真实环境运行以下命令。它调用课程原版 `evaluate(agent)`，已有结果时拒绝覆盖。无桌面环境可在命令前加 `xvfb-run -a`。

```bash
python -B -m scripts.evaluate_v15 --out results/policy.json
```

核对十个种子、存活刻、死亡标记和中位数，保留原始 JSON。再与三条基线、对应消融和真实回放一起交给报告负责人。此交接没有代跑正式接口或生成正式 policy.json。专项复测与正式评测是两份独立证据。分支还保留 Windows 主进程和 WSL Ubuntu 工作者的专项入口 `python -B -u -m presentation.compare_v15`，依赖本机 /opt/minecraft-agent4/env38 与 Windows msvcrt，不是正式评测的前置步骤。

## 模型与文件

- [weights/best.pt](../weights/best.pt) 是第 297 次更新的 DAPG 移动策略，与 `runs/dapg/d14_fixed87/main/final_candidate.pt` 字节一致。SHA-256 为 `25aa0165999ecf6ff3d9a54672ccfa5241ae31c0addafe9879ab95828d47e2c9`。仅在合法移动子集采样，其他动作仍由冻结模型和控制器决定。直接用通用 ActorCritic 或只复制 best.pt 会失败。
- 保留原相对目录。正式推理还会读取 `runs/bc/dagger14/bc.pt`、`phase3_2/bc.pt`、`phase2_dagger_1_2/{bc.pt,selection.json}`、`phase1_1_bc/{conditional/bc.pt,dispatch.json,condition_map.json}`、`phase1_2_manager/routes.json`、`phase0_manager_v2/config.json`（后五项同属 runs/bc）和 `runs/demo/phase0_v2/package_manifest.json`。其中部分用于上游完整性校验。依赖 mc_rl 和 scripts 的源码。交接包保留这些文件。
- [专项入口](../mc_rl/agent4_v15.py) 每局只加载一个控制器。探索、采木、合成、工具用 V8 原版，庇护和全天生存用 V1，入夜用 V11，狩猎用 V14，进食用 V12，火把用 V6。后三项采用 192×192 原始画面，网络输入仍为 64×64。专项能力不能直接当成全天生存中的成功记录。
- [GAE 与 PPO](../mc_rl/ppo.py)、[训练配置与曲线](../runs/dapg/d14_fixed87/main/)、[预算](../runs/dapg/d14_fixed87/main/budget.json)。冻结权重对应实验继承 13,531 决策 / 13 局，新增 75,966 决策 / 87 局，合计 89,497 决策 / 100 局，先达到局数上限。这个账本只对应最终模型路线，未包含其他开发试验。V15 的 100 局为无优化器更新的专项评测。所有固定种子已用于训练及选型，不代表未见世界泛化。不要把其他模型的消融写成 V15 的同条件消融。

## 实测数据与交付边界

[逐局表](../evidence/agent4/v15/comparison.csv) ｜ [汇总](../evidence/agent4/v15/comparison.md) ｜ [完整结果](../evidence/agent4/v15/status.json) ｜ [离线回放选帧](../evidence/agent4/v15/replay.html) ｜ [压缩动作轨迹](../evidence/agent4/v15/traces/) ｜ [评测配置](../evidence/agent4/v15/protocol.json)

固定十种子各十项。十项均分之和 **645/1000**，专项成功 **63/100**。全天生存专项均分 67，中位 23,980 刻，结算仍活且至少 23,800 刻 **7/10**。83、211、307 死亡。十项之和不能换算课程分。狩猎成功 3 局、进食 2 局、火把 2 局。请使用这些实测值，历史择优拼接的 690.5 不作为 V15 成绩。

下载 HTML 到本地打开，包含十项各一例和全天失败一例，按决策边界选帧。可查看狩猎 83、进食 211、火把 11。100 局原始 frames.npz 留在 4 号本地，原始哈希保留在 status.json。选帧展示不能冒充完整回放，1 号需要另核验课程要求的 HTML 回放、基线、报告、看板和 PPT。

这是组内交接包。最终提交需按课程说明第 5 章组装学号目录，保留依赖层级或统一调整加载路径，并在干净的助教发布目录验证。不要覆盖评测端 survive_day 或 mc_rl/tasks.py，不要将整个仓库、训练缓存、其他版本和数据集打入课程提交。正式验收后再冻结最终成绩。
