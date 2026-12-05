# Agent 1 交接说明

## 修改范围

- 实现 `mc_rl/agents.py` 的白天脚本，新增 `submission.py`，产出 `results/mock/` 和本交接文件。
- 阅读了课程说明、四人分工、宏动作、标准观测、CLI 和正式评测路径、模型加载和对应测试。评测规格及队友独占文件保持原样。
- 当前本地目录没有 `.git`，无可核验的分支或 commit。任务基于此目录中的代码完成。

## 实现内容

- 完成公共 TODO 1。太阳亮度大于 0.5 时按固定方向扫视并连续挥击。同一方向连续挥击两次保留方块破坏进度，每圈结束做一小段移动寻找下一处可及树木。脚本对动作使用 `action_mask`，按库存补足木板、做木棍和工作台，工作台到手后持续蹲下。天暗时也蹲下，搜索进度随环境切换重置。
- `submission.py` 从文件所在目录的 `weights/best.pt` 加载 CPU 模型，并导出确定性的 `PolicyAgent`。助教把 `code/` 的源码覆盖进原版发布包后，按作业规定直接导入。沿用标准观测、模型动作掩码、宏动作展平及跨种子重置。
- Mock 基线与回放使用固定种子 `11, 23, 47, 83, 149, 211, 307, 401, 503, 607`。提交入口测试使用临时生成的 CNN 权重，未做参数更新。4 号最终权重及其哈希仍待交接。

## 执行命令

本地 PowerShell 中先用现有的默认 Python 执行包装器和接口测试。默认环境的 CLI 因缺少 PyTorch 退出，随后换到本机已安装 PyTorch 的 `Dofbot_2026` 环境继续。

```powershell
python -m unittest discover -s tests -p test_survival.py
python scripts/mcrl.py tables --out results/mock/tables
python scripts/mcrl.py eval --env mock --agent daytime --action-repeat 8 --workers 2 --out results/mock/daytime.json --record
python -m unittest discover -s tests -p test_mc_rl.py -k AgentInterfaceTest
$projectPython = 'C:/Users/LENOVO/anaconda3/envs/Dofbot_2026/python.exe'
$scratch = Join-Path $env:TEMP 'rl-il-agent1-mock-dcf6'
foreach ($baseline in @('daytime', 'noop', 'random_macro')) {
    & $projectPython scripts/mcrl.py eval --env mock --agent $baseline --action-repeat 8 --workers 2 --run (Join-Path $scratch $baseline) --out "results/mock/$baseline.json" --record
}
& $projectPython -m unittest discover -s tests -p test_mc_rl.py -k ScoreTableTest -k MacroTest -k TaskEnvTest -k AgentInterfaceTest -k PPOMathTest -k CurriculumTest -k test_policy_agent_matches_eval_interface
& $projectPython scripts/mcrl.py tables --out (Join-Path $scratch 'tables')
```

随后通过本地 Python 检查以下行为。

1. 在临时目录放置 `submission.py` 和测试用 CNN 检查点，从另一目录导入。以 Mock 替换 MineRL 环境工厂，用原版 `survive_day.eval.evaluate` 各跑一遍动作重复 1 和 8 的 10 个固定种子。检查底层动作键、非法合成掩码、跨局清空、合成单次触发及最终朝向。
2. 在每个固定种子预置两根原木，分别用动作重复 1 和 8 检查白天脚本的配方顺序、动作掩码及蹲下。动作掩码只在选择新宏动作时检查。
3. 用 `mc_rl.evaluate.run_eval_episode` 对 30 局 Mock 基线重录轨迹，逐局核对评测 JSON 中除墙钟时间外的字段。从回放抽取技能链及首次观测刻数，用 `render_replay` 生成两个回放样例。

## 验收结果

- `test_survival.py` 14 项通过。`AgentInterfaceTest` 单独运行 2 项通过。组合检查共 27 项，24 项通过，3 项因 2／4 号的老师、GAE 和 PPO 损失 TODO 跳过。`test_policy_agent_matches_eval_interface` 在组合检查中通过。课程得分表导出成功。
- 三份 Mock JSON 的固定种子和动作重复已复核。两个 HTML 回放的帧与轨迹一一对应，内嵌 JavaScript 通过语法检查，技能表中的回放链接指向现有文件。
- 两种动作重复的白天合成测试共 20 局。两根原木预置场景中，合成以 `planks → planks → stick → crafting_table` 的顺序在第 0、8、16、24 刻各触发一次，随后蹲下。亮度等于 0.5 时蹲下。
- 临时 CNN 加载验证中 `callable(agent)` 为 `True`。两个动作重复协议分别跑过 10 个 64 刻的 Mock 片段，均完成合法动作、跨种子重置和节奏核对。
- Mock 的白天脚本有 7/10 局完成工作台。`noop`、`daytime`、`random_macro` 的存活中位数分别为 13902.5、13967.5、24000 刻，以 `survival_steps >= 23800` 计算的达标数分别为 0、0、10。
- 本轮 1 号计费训练为 0 决策、0 局。两轮冻结 Mock 基线共 60 局，自然结算。每轮白天和随机宏动作分别选择 11672 与 17670 次宏动作，空操作分别有 17500 次底层动作调用。其余短测为固定步长或由测试用例控制，无参数更新。
- 当前 Windows 没有可用的 WSL Linux 发行版，已检查的本地 Python 环境没有 MineRL，项目中也没有课程 Linux wheel。真实三基线、CLI 策略评测和正式十种子评测尚未启动。尚缺队友的冻结权重、消融候选、最终报告、看板、PPT、交接件和组长学号，最终压缩包待集成。

## 交付产物

| 路径 | 用途 |
| --- | --- |
| `mc_rl/agents.py` | CLI 白天脚本基线和原有评测接口 |
| `submission.py` | 助教正式评测的学生策略入口，读取 `weights/best.pt` |
| `results/mock/noop.json`、`results/mock/daytime.json`、`results/mock/random_macro.json` | 三条基线的 Mock 十种子 JSON |
| `results/mock/skills.md` | 独立及按序完成种子数、首次观测刻中位数、证据限制和回放索引 |
| `results/mock/replay/` | 种子 11 的白天脚本与随机宏动作回放 |

## 下游注意事项

- 在本轮训练权重交付后核对 SHA-256、结构和训练来源。正式入口使用 CPU 上的冻结模型，固定动作重复 1，由原版 `evaluate` 负责新建每局环境。
- CLI 默认采样，正式入口按作业模板取最大概率动作。下面的 CLI 对比显式统一动作重复为 1，使用相同十种子。冻结策略的 CLI 成绩和正式成绩各自保留，报告中的达标数从 `survival_steps` 计算。
- 先用回放和 JSON 核对首次完成时刻、技能证据与死因，再交给 2、3 号。现有 CLI 不记录全量库存或逐刻事件，动作直方图只能说明曾选择动作。工具合成、留肉、黄昏开挖深度与火把等需结合带证据的轨迹或人工复核。若看板引用回放，核对解压后相对路径能打开。
- 加载失败时依次检查助教覆盖布局、`weights/best.pt` 文件名及 SHA-256、检查点的 `config` 和 `state_dict`，再核对 PyTorch 版本。Python 3.8 环境须使用课程对应的 MineRL 版本和 JDK 8。

### 收到真实环境和交付件后的命令

在满足作业环境要求的 Linux 中操作。两并发为起始配置。

```bash
export JAVA_HOME="$CONDA_PREFIX"
export PATH="$JAVA_HOME/bin:$PATH"
xvfb-run -a python -c 'from survive_day import make_env; e = make_env(11, action_repeat=8, strip_reward=True); print(sorted(e.reset())); e.close()'

for kind in noop daytime random_macro; do
  xvfb-run -a python scripts/mcrl.py eval --agent "$kind" --action-repeat 1 \
    --workers 2 --record --run "results/cli/$kind" --out "results/$kind.json" || exit 1
done

sha256sum weights/best.pt
python -c 'from submission import agent; print(callable(agent))'
xvfb-run -a python scripts/mcrl.py eval --agent policy --checkpoint weights/best.pt \
  --action-repeat 1 --workers 2 --record --run results/cli/dapg --out results/cli/dapg.json
xvfb-run -a python -c 'from submission import agent; from survive_day.eval import evaluate, write_report; write_report(evaluate(agent), "results/policy.json")'
```

用同一 CLI 参数分别评测 3 号的 BC 或 DAgger 和 4 号提供的冻结消融。为每个模型单独指定 `--checkpoint`、`--run` 和 `--out`，保存权重哈希、种子、存活中位数、达标数、死因、实际宏动作决策数及技能证据。用现有回放整理多种子技能链，统计原木余量、进食后留肉、局末饥饿值、庇护时刻和深度。

### 最终打包核验

1. 逐一确认 `results/{policy,noop,daytime,random_macro}.json` 的每个固定种子恰好出现一次。`results/policy.json` 来自正式 `evaluate`。
2. 选取真实 DAPG CLI 回放 HTML 复制到 `results/replay/`，并把 3 号最终看板复制为 `results/dashboard.html`。检查看板、报告、PPT 和至少一局回放能打开。
3. 以组长学号为唯一顶层目录，放入 `submission.py`、`weights/best.pt`、四个算法源码 `code/mc_rl/{agents,expert,imitation,ppo}.py`、上述 `results/` 文件及来自 3、4 号的 `report.pdf` 与 `pre.pptx`。按此文件清单打成 `组长学号.zip`，解压后覆盖到课程原版目录复查导入、哈希和结果结构。
4. 包内排除 `results/mock/`、CLI 中间文件、`runs/`、训练数据、临时权重、客户端和缓存。
