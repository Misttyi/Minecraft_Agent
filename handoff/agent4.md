# 4号交接与运行状态（2026-12-01）

## 后续更新：wheel已收到，真实GPU训练已启动

此节覆盖下文同日早期的“缺wheel”历史状态。3号提供的minerl-0.4.4+local.1 wheel与构建材料ZIP已按交付哈希核验，内层全部校验通过；只安装预构建wheel，没有重编MineRL。

- wheel SHA256：b03916a7d309586f2c02ee18500f4afe72eef37e83cf21a5cab15a92ea1b4a40。
- 材料ZIP SHA256：125b410dd18b7f6d9b20c1e02fe6d6e7a6a027854301804c3a082a7a0e6c0e22。
- 独立游戏环境pip check通过；NumPy按3号运行清单改为1.23.5，Gym0.17.3，JDK8保持不变。
- 原版MineRL真实reset/一步动作通过；未修改的课程make_env真实reset/一步动作通过，标准观测64x64x3，survival_steps=8、reward=0。
- RTX5070与双WSL真实环境预检32次动作通过、完成局0；该32次决策已保守计入联合训练预算。
- 50项集成测试：49通过、仅可选自创任务跳过。
- 已启动presentation/run_experiments.py，主训练runs/dapg/main，然后串行无BC消融runs/dapg/no_bc；两组各48784决策/47局。与上游及预检共计最多100000决策、99局。
- 两组均从课程阶段3开始，保持早期任务采样。这是相对早期计划的明确调整：已有DAgger初始化，有限局数内优先覆盖survive_day。初始权重、种子、网络、学习率、课程、分配预算相同，仅bc_coef不同。
- 每次更新保存last.pt；主训练未结束前不得把当前检查点当成最终实验结果。主训练有合格best.pt时，管线在两组结束后校验并复制到weights/best.pt。

实时状态见runs/dapg/pipeline_status.json；实际计数以各组metrics.jsonl和结束后的budget_summary.json为准。首512决策已完成更新和检查点保存，训练仍在进行。当前没有固定10种子正式评测成绩，最终PPT仍依赖1/2/3号后续材料。

WSL当前约7.6GiB内存，两实例真实采样出现少量swap，应持续监控；不要同时启动其他Minecraft评测。

训练完成后运行python presentation/summarize_experiments.py，生成evidence/agent4/training_comparison.json和.md，交3号汇总。这里的统计是训练任务结果，不能当固定10种子正式成绩。运行环境和训练通道均已在本机真实验证，不再因缺wheel阻塞。

以下为此前审计与配置记录，其中预算初稿48800和“未安装MineRL”均已被本节最新实际状态替代。

## 当前状态

上游交付审计通过；4号数学实现、集成测试、GPU和WSL跨版本训练通道已验证。真实Minecraft reset、DAPG主训练、消融训练、最终权重与最终PPT尚未完成。阻塞为课程预构建MineRL wheel未提供，不能把mock结果作为真实生存成绩。

当前本地工作分支agent4-dapg，基于3号origin/agent3-imitation的0b7d72a创建；未推送远端，未修改main的提交。mc_rl/imitation.py、expert.py、模型、任务、评测保持队友交付版本。只集成4号ppo.py和新增4号presentation脚本。

## 上游实际核验

- 2号示范8520条：vec=(8520,61)、pov=(8520,64,64,3)、mask=(8520,33)。SHA256与交接一致，输入有限、图像uint8、标签范围及逐行mask均通过。
- BC和真实DAgger两份权重可安全读取，参数有限、CNN61维/33动作配置匹配。
- 在交接声明的相同512条验证样本上重新推理，CPU和RTX5070均复现BC总体0.701171875、稀有0.4615384615；DAgger总体0.734375、稀有0.5。
- DAgger真实权重SHA256：96c93a245b3112e673aa2fa0c832c0a3e0ec68e984672949aa69b877d5626af3。
- 三轮beta为0.5、0.25、0.125；历史、checkpoint.extra和逐局JSONL一致：2400真实决策、5个结算局。
- 联合测试50项：49通过、1项可选自创任务跳过，0失败/错误。包括原先因队友TODO跳过的综合BC/PPO和真实接口测试；此处“接口测试”使用替身环境，不等于真实Minecraft评测。

## 不能忽略的数据限制

- eat仅1条标签，craft_torch和place_torch均为0。不能声称进食和火把已经学会。
- 512条验证样本没有eat、木镐、封顶、火把等类别；稀有准确率50%不代表全部技能50%。craft_stick和craft_table的验证准确率均0，需在真实回放检查合成瓶颈。
- 新增DAgger原始采样NPZ没有随Git交付，因此能交叉核验历史/权重/逐局记录，不能逐行重验全部2400条新标签。
- DAgger混合轨迹含老师接管，不能用混合轨迹技能当纯学生成功证据。真实10种子性能仍未知。
- 这些是质量限制，不是文件损坏；不擅自修改2/3号代码或重新训练其模块。

## GPU与游戏环境

- GPU为NVIDIA GeForce RTX5070 Laptop，8GiB，计算能力12.0。Windows新建独立CUDA虚拟环境，torch2.7.1+cu128实际GPU推理和PPO梯度更新通过。
- CUDA Python路径：C:/Users/hyw_0/Documents/Codex/2026-11-24/c-users-hyw-0-desktop-project/work/agent4_cuda_venv/Scripts/python.exe。
- Ubuntu原来没有MineRL/Java/Python依赖。经用户确认从零配置后，已安装Xvfb、图形库、构建工具，在/opt/minecraft-agent4/env38安装Python3.8.20、JDK1.8.0_514、NumPy1.24.4、Gym0.17.3及游戏依赖，并运行课程NumPy兼容脚本。
- 游戏端没有安装PyTorch，避免旧Python3.8限制5070。新增WSLVecEnv通过本地管道调用原mc_rl.vec_env._worker，Windows负责GPU网络，WSL只负责原TaskEnv/老师/游戏；不改变奖励、任务或最终评测。
- CPU+WSL诊断2048步、7局；GPU+WSL诊断2048步、10局。都按决策上限停止，损失有限、检查点保存成功。日志在runs/dapg/mock_wsl_preflight和mock_cuda_wsl_preflight；诊断权重禁止导出为正式best.pt。
- 诊断含3轮仅价值头预热、1轮正常PPO更新，不能作为长期学习有效性证据。mock与单元测试交互单列，未启动正式训练。

## 真实训练阻塞：缺课程wheel

旧版md第0.5节写发布包附带minerl-0.4.4-cp38-cp38-linux_x86_64.whl，约538MB，且明确不要源码编译。

实际本机课程目录、Downloads及已检查的相关文件未找到该wheel。课程GitHub SeasonMist/Homework2-MC的递归文件树没有whl，Releases API返回空列表。当前v1.2.0说明第0.5节明确改为“课程渠道单独提供，GitHub源码不包含wheel”。

来源：https://github.com/SeasonMist/Homework2-MC/blob/main/Homework2-Minecraft.md

截至本次结束：minerl_available=False。没有执行pip install minerl==0.4.4，没有源码编译MineRL；安装build-essential是准备普通依赖，不代表已编译MineRL。

请从课程群/助教取得wheel，或让3号从其已验证环境提供对应已编译wheel，并给出本地路径。课程v1.2.0公布的SHA256为23cc9124b72fcb6641a8666174aabac4b98f73ece37645e16193f272770c205d；不同来源/版本先核实，不能直接跳过校验。

## 拿到wheel后的顺序

1. 在Ubuntu项目目录运行bash presentation/install_course_wheel.sh /mnt/c/实际路径/minerl-0.4.4-cp38-cp38-linux_x86_64.whl。脚本验证名称、哈希、Python3.8与架构，只安装该wheel，不从PyPI编译。
2. 以Python3.8执行presentation/real_env_smoke38.py，真实reset、一步、close，成功后保存evidence/agent4/real_env_smoke.json。未通过不训练。
3. 再做少量真实跨通道采样诊断，核对pov/向量/合法动作和游戏推进，单列规模；不先启动大预算。
4. 用GPU正式运行DAPG与bc_coef=0消融；收到真实结果后再决定候选权重，交1号评测。
5. 将真实日志交3号报告，取得1号10种子评测、2号技能证据后制作pre.pptx和模拟答辩。

## 预算分配与待执行命令

剩余真实策略交互97600决策、95结算局。为公平比较，暂分配主训练48800步/47局，消融48800步/47局，预留1局。两组相同真实DAgger初始化、随机种子、网络、课程、warmup和超参数，只改变bc_coef。实际训练仍任一上限先到即停。

以下命令仅在wheel与真实reset检查通过后执行。Windows PowerShell，位于仓库根目录：

```powershell
$py = 'C:\Users\hyw_0\Documents\Codex\2026-11-24\c-users-hyw-0-desktop-project\work\agent4_cuda_venv\Scripts\python.exe'
& $py presentation/train_agent4.py --backend wsl --env minerl --run runs/dapg/main --used-decisions 2400 --used-episodes 5 --decision-budget 48800 --episode-budget 47 --num-envs 2 --device cuda
```

消融之前读取主训练budget_summary.json，将实际消耗加到2400/5，再填入used-decisions和used-episodes，使用--mode ablation与独立run目录。初始计划保留默认分阶段课程；若预算结束前未达到survive_day至少3局，将没有合格best.pt，不伪造最终模型。课程调整必须先记录理由并在两组保持一致。

WSL目前仅约7.6GiB可用内存，2实例仍需看真实reset内存；若不足改1实例，两组保持一致。GPU加速网络，不会消除Minecraft的CPU/内存瓶颈。

## 版本与提交提醒

团队当前61维旧框架与课程v1.2.0有模型键名/新增特征差异。训练使用团队一致版本，最终交1号时需要利用3号deliverables/export_course_checkpoint.py导出课程格式，并在未修改的课程框架上实际验证导入与logits一致性。现在尚无最终训练权重，未执行最终导出。

不修改3号report.pdf/dashboard，不把mock成绩写成正式结果，不将整个runs或依赖环境放入最终课程提交包。

## 证据与复跑

- evidence/agent4/upstream_audit_cpu.json、upstream_audit_cuda.json：完整16项审计、模型哈希、验证指标及限制。
- presentation/validation_result.json：50项集成测试输出。
- runs/dapg/mock_cuda_wsl_preflight/budget_summary.json与metrics.jsonl：GPU跨版本诊断。
- presentation/audit_upstream.py：可复跑审计，参数--device cpu或cuda。
- presentation/train_agent4.py、wsl_vec_env.py、wsl_worker38.py：4号训练与适配入口。

目前仅缺运行时wheel这一外部输入，正式训练和最终结果相关交付仍待完成。
