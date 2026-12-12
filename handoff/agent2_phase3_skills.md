# Agent 2 · Phase 3 专家示范交接

分支 `agent2/phase3-skill-demos`，共同基点 `ce8c649f10cd74a59cb5906618cfd37c443268ae`，任务书 [83fbc808](https://github.com/Misttyi/Minecraft_Agent/blob/83fbc8083446680571392b28fb2cf68e730b1240/handoff/phase3_agent2_request.md)。[数据和代码提交 c9c9d8eff](https://github.com/Misttyi/Minecraft_Agent/commit/c9c9d8effa4ea3857148f48ae92f70ab7ad166bc) 可独立检出。下文的包目录均指 [evidence/agent2/phase3_skill_demos](../evidence/agent2/phase3_skill_demos/)。

**Agent 3 可以开始只读验收。** 比冻结 V2 多 194 行，训练 123、验证 71。其中 130 行来自本轮新实机，64 行来自对旧版原始动作前帧的复核。另 28 行与冻结包重叠，单列索引。原有 Manager、学生权重、课程宏、评分和冻结包均无改动。未训练或评测学生，以下结果只描述专家。

## 建议读取顺序

1. 先在仓库根目录运行下方验证命令。再读 [manifest.jsonl](../evidence/agent2/phase3_skill_demos/manifest.jsonl)，按 [annotations.jsonl](../evidence/agent2/phase3_skill_demos/annotations.jsonl) 的 `(path,row)` 连接，路径相对仓库根目录。各文件为按步号排序的**离散决策**。需要连续历史时，按原始 `trajectory_id,step` 回查。不能把相邻 NPZ 行视为连续游戏步。
2. [train.txt](../evidence/agent2/phase3_skill_demos/train.txt) 122 行动作、[validation.txt](../evidence/agent2/phase3_skill_demos/validation.txt) 69 行动作，包含猎物、木材、工艺、装备、补棍和火把操作。每行索引为一个文件路径。只有 `data/*.npz` 是正式四键输入。
3. **矿物分开接入**。[train_mineral.txt](../evidence/agent2/phase3_skill_demos/train_mineral.txt) 1 行开采，[validation_mineral.txt](../evidence/agent2/phase3_skill_demos/validation_mineral.txt) 1 行校准、1 行开采。原 39 条件不变，含 `gathering/locate`、`gathering/harvest`，用 `resource=coal_ore` 和 `resource_route_required=true` 区分，未做目标映射前勿混入原木桶。掉落煤的移动见下文历史窗口。路由条件、`goal:hunting` 和调度交给 Agent 3。
4. `train_overlap.txt`、`validation_overlap.txt` 分别为 16、12 行复核副本，包含已冻结进食。若已加载 V2，请跳过。两侧世界拆分不变。详细分条件世界数见 [coverage.csv](../evidence/agent2/phase3_skill_demos/coverage.csv)。

|相对冻结包新增|训练行 / 世界|验证行 / 世界|
|---|---:|---:|
|hunting/track|23 / 5|17 / 4|
|hunting/approach|8 / 4|12 / 3|
|hunting/strike|17 / 6|11 / 3|
|hunting/pickup|3 / 3|1 / 1|
|crafting 全阶段|69 / 12|28 / 5|
|gathering 含分离矿物|3 / 3|2 / 1|

训练侧四个追猎阶段加上原 V2 的 2、2、4、1 行后分别为 25、10、21、4 行。没有再堆叠空扫描。仍缺大量可单帧识别的掉落物和不同朝向煤面，尤其不能从单个训练矿面外推稳定找矿。

## 实机分账

本轮仅在本机 WSL2 Ubuntu 24.04 的隔离 Docker 中运行 MineRL 0.4.4。自然出生、正常背包、64×64、repeat 8。共登记 20 次 reset 申请，19 次取得出生观测，其中 5 次无动作筛查，14 次有动作。03 在进程监视器抢占同名 PID 文件时失败，未进入游戏，之后隔离容器日志。共 **6,174 宏、73,249 游戏刻**。受控场景、Mock 采样、学生交互、实机学生评测及优化器更新均为 0。没有动用其他人的训练余额。历史数据不重复计入。

|实际任务|成功 / 全部有动作尝试|结算|
|---|---:|---|
|hunt|1 / 2|13 获 2 块羊肉，生命达标，75 分。01 未接敌。|
|eat|0 / 4|07 获 3 块牛肉得 30 分，直到结束饱食仍为 20。02 死亡，08 未接敌，17 长时间在水域恢复，没有获肉。|
|torch|5 / 8|04、06、16、19 训练，23 验证，均 100 分且放置后库存减少并发现火把格。09 洞穴坠落，11 遇铁矿后采掘进度反复重置，15 渗水后未能离开。|

两位编号加前缀 `962417` 即种子。详见 [ledger.csv](../evidence/agent2/phase3_skill_demos/ledger.csv)、[budget.json](../evidence/agent2/phase3_skill_demos/budget.json)、[events.json](../evidence/agent2/phase3_skill_demos/events.json)。分值和首次刻均来自原 TaskTracker。未达项记为 `[null,0]`。13 拾肉后主动收束，其他提前截断按 cap 记录，结束时按原 tracker 结算末态。17 的最后一个不可拆宏跨过 7,200，实记 7,208 刻，未再发动作。只读重放逐局核对分数、成功、里程碑、事件与累计入包，不用受特权距离影响的稠密奖励代替得分。

## 关键窗口

下列步号从 0 起，`i` 为动作前边界，`i+1` 为动作后。原始分辨率保留在 frames.npz，PNG 为等比例最近邻查看图。

- [07 牛，开阔草地](../evidence/agent2/phase3_skill_demos/contrasts/96241707.png) 在 51 制剑、52 装备，53–59 主动扫视，148→149 进入视野，150 远距接近。151–152 暂失，153 同一 UUID 重获，155、160、181 生命 10→6→2→0。163–172 有遮挡，173 重获，174–175 再瞄准接近。182 前进后牛肉 0→3，死亡动画遮住掉落物，拾取只留公开历史。183 起满饱食禁止吃。
- [13 林下追逐](../evidence/agent2/phase3_skill_demos/contrasts/96241713.png) 在 26 制剑、27 装备，28–29 扫视，30 出现猪目标。106、118 命中猪，之后换目标。148–150 同一只羊生命 8→4→1.35168→0，羊肉 0→2。猪和羊的事件分开，未把挥击次数当作命中。01 的 [空扫描](../evidence/agent2/phase3_skill_demos/contrasts/96241701.png)、05 的羊驼、17 的无木及水域片段保留作对照。
- 原 V2 的 8 个 `survive_day` 世界按原拆分复核。训练 720104、720107、720109、720121，验证 720102、720105、720108、720117。均有同目标生命下降至零和匹配肉种增加。含本轮两条获肉记录，合计训练 6、验证 4 个独立世界有追猎获肉证据。全天片段只计局部事件。训练 720107 第 919–920 步同时有皮革与牛肉，按牛肉类型与入包核对。验证 720105 草坡同一头牛 751、765、781 三次有效命中。720121 旧争议帧 1049、1053 仍未准入。
- 已可吃的例子为训练 720104 在 977 拾鸡肉、978 装备、979 吃下，饱食 14→16。验证 720102 在 676 获猪肉、677 装备、678 吃下，14→17。旧 V2 复核了 7 次装备、11 次耗肉且饱食上升的进食。没有给未触发的本轮 eat 补记成功。
- 满饱食衔接另见 [legacy/verified.json](../evidence/agent2/phase3_skill_demos/legacy/verified.json)。旧 `eat` 训练 3317 与验证 3412 均为 100 分，分别在 123、87 获猪肉，下一宏已装备，满饱食期间未非法吃，饱食自然降至 19 后分别在 530、301 吃至 20。两条的装备发生在下降前。保留 V1 原始回放与冻结 V2 行引用，无新造 67 维输入。
- 火把前置在 04 第 51–52 步及 06 第 95–96 步显式制镐和装备。[16 侧壁](../evidence/agent2/phase3_skill_demos/contrasts/96241716.png) 在 191 采煤后煤未入包，192 入包，193–195 依次补棍、合成、放置。[23 凹面](../evidence/agent2/phase3_skill_demos/contrasts/96241723.png) 在 364 右转、367 采煤，369–371 向同一掉落实体右转两次再前进，煤 0→1，372 补棍，373 合成，374 放置。掉落物与煤纹难以单帧区分，移动只作短历史证据。19 也实测缺棍补料。04、06、19 矿面过暗，开采行隔离。旧 3122 在 235 前进拾煤，3160 在 143 转身时入包，仅作旁证。

## 来源、接口与复现

[protocol.json](../evidence/agent2/phase3_skill_demos/protocol.json) 在首次游戏前登记 24 个独立种子的拆分，未按结果改侧。核对 1.1 roster、SQLite 账本、1.2 协议和预算、91032401/02、V2 轨迹、官方十种子、Agent 2 审计分支、Agent 3 任务书提交及能获取的 Agent 4 远端 `758e29ab`。使用独立 962417xx 段，远端未见更新的 Agent 4 留出声明，无法替代对未发布私有账本的核对。未启动的候选不计消耗。

专家继承基点内的 [SupplementTeacher](../evidence/agent2/phase0_v2_supplement/controller.py)，未覆盖它。新增 [expert.py](../evidence/agent2/phase3_skill_demos/expert.py) 的入口是 `Teacher.decide(env, packet)`。采集器仅在专家进程提取 Malmo 原始 UUID、健康、物品类型和火把格。按相机投影、遮挡与射线约束追踪。失去目标时只使用上次可见位置或重新扫描。初始搜索按区域移动，补料复用 mine_for_light，比较矿格复用 coal_observation。首版深井探索、树前卡住和水域失败均保留。改进了落脚检查、硬矿连续开采、备镐补棍及选址查水。17 的无树绕远另加了缩短找木分支，未取得该调整后的新追猎成功证据。

七项基础能力中，探索、采木、工作台、工具的公共前置有实机证据。庇护、入夜及全天沿用旧专家路线。最终入口用一个留存出生观测做了七任务首个动作合法性回归，不能据此声称七项分数提高。逐局实际版本以 `raw/<seed>/expert.py.txt` 和 `collector.py.txt` 为准，和最终源码有迭代差异。基点源文件指纹见协议，逐局版本见账本。没有把最后的兼容性改动反记为实机成绩。

- [decisions.jsonl.gz](../evidence/agent2/phase3_skill_demos/decisions.jsonl.gz) 共 6,469 行，包括 6,174 条新宏和 295 条复核上下文。按当前帧、公开历史、特权或未核准、无效分为 222、985、5,247、15 行。拒绝依据见 [rejections.csv](../evidence/agent2/phase3_skill_demos/rejections.csv)。投影命中不自动代表视觉可学。通过人工原图审查、同 UUID、角度或距离改进、库存和效果核验后才进正式集合。
- `evidence_ref` 指向包内原始目录。`raw` 的 spawn.json 加 trace.jsonl.gz 依次还原各边界。frames.npz 含动作前后图像、向量、掩码和诊断格网。`reuse` 只摘录旧窗口，原始步号由 steps 数组给出，`boundary` 为压缩后的行号。各 origin.json 含来源 SHA、工具历史和半开区间。不要把 raw、reuse、legacy 或任何旁路字段直接喂给学生。
- 四键分别为 `pov uint8[N,64,64,3]`、`vec float32[N,67]`、`mask bool[N,33]`、`labels int64[N]`。只保存真实任务 one-hot。课程掩码在 NPZ 和旁路均保留，纯专家无学生动作、路由掩码、actual_condition 或接管边界，均置 null。所有 NPZ 禁用 pickle。
- 本机采集使用项目已有 Python 3.8.16、NumPy 1.24.4、MineRL 0.4.4、Zulu Java 8、Xvfb、Mesa。Docker 脚本从 Ubuntu 24.04 本地系统库组装运行镜像，项目运行时 `MC_RUNTIME/{py38,jdk8}` 只读挂载，网络关闭。历史采集形如 `bash evidence/agent2/phase3_skill_demos/docker.sh python -u -m evidence.agent2.phase3_skill_demos.collect 16 torch 610`。该命令会请求真实 reset，已有同名回执会拒绝覆盖。验收无须重跑游戏。原世界包含实体随机行为，同种子不保证逐帧相同。
- 离线复算依赖仓库源文件和 NumPy，重建 PNG 时另需 Pillow。原料摘录脚本 archive.py 接受 `1f39de9` 检出目录，legacy.py 接受含两份已登记 V1 源文件和回放的目录。交付内的原料足够运行 package.py、report.py 重建派生物。二者写文件，验收只需以下只读命令。

```bash
python -B -m evidence.agent2.phase3_skill_demos.verify --frozen
python -B -m unittest -v evidence.agent2.phase3_skill_demos.test_phase3
python -B -m evidence.agent2.phase3_skill_demos.query
```

最后一条演示训练集同前态查询。仅当 POV、vec、mask 完全相同且条件匹配时返回建议动作、意图和证据。验证集、其他输入或缺少矿物路由时拒答。没有调用学生。8 项测试及上述全量校验已通过。另从 Git 归档重算 [SHA256SUMS](../evidence/agent2/phase3_skill_demos/SHA256SUMS) 中全部 227 个文件，清单自身 SHA-256 为 `bf26dc3854822f2e7969bb88ccd7d5d712bae6bd30a68ca995e356e0230e429e`。
