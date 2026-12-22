# 1 号交接 · V15 正式评测

组长学号 524030910097。4 号冻结提交 bde96ffe892b37ca19c25c86d2fd7a368e6c30f1。与组内课程基准 integration/course-v1.2.0 的 3add573f62ec1aad576012ef38c02cc73bac0edb 对比，survive_day/ 和 mc_rl/tasks.py 字节一致。未独立确认助教之后是否有新版本。

## 给 3 号和 4 号的正式成绩

原生 evaluate(agent) 在十个固定世界得到 **8/10，存活中位数 23,968 刻**。使用全天 V1、64×64、action_repeat=1。按 23,800 刻和存活条件统计。固定世界全部参与过训练及选型，这批数据只支持样本内比较。模型对受限移动动作采样，正式入口沿用原始随机行为，重复运行结果可能不同。

|策略|中位刻数|达标局数|
|---|---:|---:|
|空操作|18,040|3/10|
|白天脚本|17,898.5|0/10|
|随机合法宏动作|23,687|5/10|
|V1 关闭 DAPG 移动采样|23,942.5|6/10|
|V15 正式|23,968|8/10|

|种子|11|23|47|83|149|211|307|401|503|607|
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
|正式存活刻|23964|23999|23977|1446|23996|23964|23972|7785|23974|23959|

[原始 JSON](../results/policy.json) · [各组逐种子比较](../evidence/agent1/comparison.csv) · [终局审计](../evidence/agent1/policy_terminal.csv) · [运行日志](../evidence/agent1/policy/run.log)

两局未达标。种子 83 在第 1,446 刻结束，[服务端记录狼攻击致死](../evidence/agent1/policy/mc_2107.log)。401 在第 7,785 刻结束，[服务端记录高处摔落](../evidence/agent1/policy/mc_2111.log)。MineRL 两次报告终局随机观测回退，JSON 仍标 alive=true。勿据此计算零死亡，也勿引用这两局的终局 life、food 作为真实状态。两个 completed_day 都为 false。保留原始文件，未重写字段。其余八局达到阈值且正常结束。

三条基线来自本机 Homework2-MC-main/runs/final3/eval 的 MineRL 0.4.4 历史实测。已核对 30 份独立记录、冻结清单、种子顺序、分辨率、动作重复及汇总。[校验信息](../evidence/agent1/baselines.json)。基线是历史同协议测量，游戏生成和随机动作轨迹没有逐帧配对。

## 同条件消融

[对照组 JSON](../results/no_dapg_actor.json) · [逐种子差值](../evidence/agent1/paired.csv) · [对照终局核验](../evidence/agent1/no_dapg_actor_terminal.csv)

对照组沿用相同的十种子、标准观测、原生 evaluate、阈值、V1、M1.3、DAgger1.4 与合法性约束，设置 sample_moves=False，直接执行控制器提议。正式组采样使用第 297 次更新的移动策略。每组十局，47 和 149 仅正式组达标，其余八个种子的达标状态一致。正式组多两局达标，中位数增加 25.5 刻。禁用移动分支会同时去掉权重与抽样，结果无法单独区分参数更新和随机探索的影响。未关闭其他学习组件，不能称对照组为纯脚本。每种子仅一次，不能推出显著性或未见地图泛化。

对照组的 47、83、149、401 分别被骷髅、狼、僵尸和蜘蛛击杀。四局均伴随终局随机观测回退，原始 alive、life、food 同样不用于死亡判定。两组均保留原生存活刻数、成功标志和中位数。提交用原始结果的 SHA-256 见比较表。

## 技能证据与训练边界

[合成完整回放](../results/replay/craft_83.html) 使用种子 83、采样种子 44717、64×64 原始画面和 original 控制器，首次原木 400 刻、三原木 1,648、木板 1,656、木棍 1,680、工作台 1,688、放置 1,704。独立新录，任务 100/100。所有 1,705 帧均已内嵌，含初始帧。可用 [终帧截图](../evidence/agent1/craft_83.png) 配图。[专项选帧](../results/replay/specialist_highlights.html) 为 4 号的 11 个案例，不能当作完整回放。

4 号专项 100 局中成功 63 局，十项均分之和 645/1000。全天专项 7/10、中位 23,980 刻。仅专项轨迹提供可复核的技能时刻，正式 JSON 无逐帧信息。[全天专项技能表](../evidence/agent1/specialist_chain.csv) 的时刻为首次确认库存或里程碑的宏动作边界，空格代表没有观察到。十局中 9 局有原木、木板、木棍、工作台、木剑和木镐，2 局获得肉，1 局进食，3 局触发庇护里程碑。种子 149 记录了完整链条。勿将专项技能挪作正式组同一局的表现。

冻结路线继承 13,531 决策 / 13 局，DAPG 75,966 决策 / 87 局，总计 89,497 决策 / 100 局。已触及局数上限。该账本仅覆盖最终模型路线，报告需另列历史试验、示范、评测和消融规模。1 号未更新模型。首次并行尝试因 WSL 内存不足导致游戏连接中断，整组作废，改用低内存串行模式。只采纳完整重跑，不拼接不同运行的局次。

## 专项回放补充

[回放目录](../results/replay/00_replay_index.html) 含原逐刻合成示例、原选帧摘要及 14 局专项。保留目录内全部 HTML 后打开目录页，每个播放页也可单独离线打开。专项来自 4 号交接提交 `9f4a8de98940ed7977519a627dfaa25491017f8c`。P0、P1_01 和 P1_02 共 28 局、24,044 帧已核对原包摘要、轨迹和冻结结算。本次没有重新评测或更新模型。

- [全天 149](../results/replay/v15_survive_day_149_macro.html) 包含 1,545 张实测画面。点击第 8,879 刻核对羊肉从 2 到 1、饱食从 18 到 20，[进食截图](../evidence/agent1/day149_8879.png) 可用于报告。第 9,393 刻已有封顶计数，仍可见天空。第 9,633 刻完成前跳并首次满足庇护条件，见[庇护截图](../evidence/agent1/day149_9633.png)。本局结束于 23,999 刻。正式组同种子结束于 23,996 刻。
- [全天 11](../results/replay/v15_survive_day_11_macro.html) 在第 9,330 刻起持续潜行至结束，获得肉后没有记录进食。[全天 83](../results/replay/v15_survive_day_83_macro.html) 为失败对照，专项死亡于第 2,899 刻，不能套用正式组死因。
- 狩猎 83、211 通过肉类库存正增量核对获取。进食 47、211 经持肉、进食动作及库存变化核对。火把 11、149 可复查木镐、圆石、煤、火把与实际放置。其余专项覆盖采木、合成、工具、庇护和入夜。专项合成 83 仅到第 680 刻，和逐刻示例分别录制。
- [数据清单](../evidence/agent1/macro_manifest.json) 记录各页原始摘要、事件时刻及 HTML 哈希。[浏览器验收](../evidence/agent1/macro_qa.json) 记录断网播放、拖动、事件定位、攻击补帧、末帧及窄屏检查。14 局保留全部 8,860 张已有采样，使用无损 WebP 并对解码后的 RGB 逐帧比对。界面分开显示刚执行的宏动作和下一动作，不填补未采样的游戏刻。攻击补帧没有同期完整状态，缺失字段显示为横线。

### 复现方式

在 1 号仓库根目录用 Python 3.8+、NumPy、支持 WebP 的 Pillow 运行以下命令。将第一个路径指向上述提交中的三个分包，输出到独立空目录。仅有 P0 时可去掉 `--comparison` 和 `--curated ReplayCourse` 生成 13 局重点页。

```bash
python -B scripts/build_macro_replays.py ../V15_Transfer/V15_Replay_Handoff ../ReplayReview --comparison --curated ../ReplayCourse
node final/macro_qa.cjs ../ReplayCourse ../ReplayCourse/macro_manifest.json ../CourseQA
```

浏览器测试依赖 Playwright 和本机 Chrome。可通过环境变量 `CHROME_PATH` 指定可执行文件。复核版目录 `ReplayReview` 额外包含狩猎 47、进食 11、火把 47 三个失败案例。课程版目录 `ReplayCourse` 的 HTML 进入待合并包，清单及测试报告仅作组内证据。

## 集成记录

- WSL Ubuntu 22.04，Python 3.8，NumPy 1.24.4，PyTorch 2.4.1 CPU，MineRL 0.4.4，Java 8，Xvfb。离线自检 V15_SUBMISSION_OK，两组回归共 14 项通过。
- 白天基线使用组内真实三基线冻结脚本，保留课程 MacroAgent 展开和 v1.2.0 的 PolicyAgent 签名。交接树原版 expert.py 与 imitation.py 仍是占位。导出包采用本组 frozen/final3 的 Expert 与 3 号 agent3-imitation-code 分支 4fde5a3 的 BC 实现，补足课程接口。这两份通用实现不参与 V15 正式推理，不能据此声称它们生成了 V15 的全部历史训练数据。
- 原始 weights/best.pt 的 SHA-256 为 25aa0165999ecf6ff3d9a54672ccfa5241ae31c0addafe9879ab95828d47e2c9。打包时把必需的前序权重与清单按层级移至 weights/，相应调整加载路径和 Manager 源文件校验值。专项加载移除训练脚本导入副作用，保留每条控制器和原始分辨率。包内 code/ 需覆盖到发布包根目录，包含必要的新算法模块。课程算法源仅在打包副本补回作业标记注释，不改公式。
- 3 号请据此更新 report.pdf、dashboard.html，4 号更新 pre.pptx。三份完成后放入 Minecraft_V15/deliverables/。从 final/ 运行 python -B package_v15.py final 和 WSL 下的 bash check.sh submission。当前 pending/ 为待合并包，缺这三份成品，不能直接提交。
