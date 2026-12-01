# 2 号 lwy · 老师与真实示范返工 v1

[质量报告](../evidence/agent2/repair_v1/data_quality.md) · [逐局清单](../runs/demo/repair_v1/episodes.jsonl) · [关键帧](../evidence/agent2/repair_v1/skills.png) · [文件校验值](../evidence/agent2/repair_v1/SHA256SUMS)

## 3 号如何读取

本轮老师在 9 个训练世界种子上完成 38 局，共 13,586 条新决策。五个优先任务各有至少 3 个种子成功。推荐训练用 21 局、5,197 条，验证用 9 局、3,756 条，其余 8 局、4,633 条保留作诊断。新增 3 次确认进食，训练侧两次、验证侧一次。验证种子 1124、1154、1162 按整种子留出，1162 是为了覆盖稀有进食标签而选定。

从项目根目录读取。每个新 NPZ 对应一次独立真实回合；同种子的重复尝试使用 `_r2` 或 `_r3` 后缀。原始合并示范仍为 8520 条，SHA-256 为 `fc3194e4cbbc38e44545b33bea986351258fa761d3040149e2c4780dcd0911ea`。

```python
from pathlib import Path
from mc_rl.imitation import load_demos

root = Path("runs/demo/repair_v1")
train_paths = (root / "train.txt").read_text().splitlines()
valid_paths = (root / "validation.txt").read_text().splitlines()
new_train = load_demos(train_paths)
new_valid = load_demos(valid_paths)
original = load_demos(["runs/demo/demo_0.npz"])
```

把 `new_train` 拼到 3 号**已有训练子集**一次。保留之前从 `original` 划出的验证样本及其索引。新增验证单独用 `new_valid`；整局或同一种子的重复尝试留在同一侧。原框架训练函数内部仍可能随机拆行，3 号需要在指标计算时显式使用指定的整局验证集。诊断清单中的回合参与采集成功率统计，已从推荐训练路径剔除。不要把全目录通配符与上述清单重复传入。

## 实现与复验

基于 `main@4a097a2`。最终老师代码在 `mc_rl/expert.py`，提交 `e4ab57d` 与 `7425608` 中的老师文件完全相同。逐局清单的 `teacher_revision` 给出采集该局时使用的版本。

- `a22b0fa` 在准星命中树干时也检查库存增量，打通工具链共用的工作台返程，并在猎物离开观测范围后短暂返回最后目击点。
- `bcda65d` 根据三维距离判断能否瞄准。真实网格显示有原木、准星却未命中时调整位置；树叶遮挡时允许清除。此调整来自 1112 采木失败回放。
- `7425608` 对持剑追猎加入短绕障，避免绕开危险后下一拍又立即转回。在进食课程中可向远处目标疾跑。保存先装备木剑、攻击按下再松开、先装备肉再进食的动作顺序。
- `3356c9f` 试验了持肉且饱食时按前方地形选路。三个复跑种子均获得并装备肉，到结束时饥饿值仍为 20，进食成功 0/3。`e4ab57d` 撤回了这项试验。三份 `_r3` 回放保留作诊断。最终采用的老师有 `eat_1112_r2` 和 `hunt_1162` 的成功记录。

## 实际运行方式

使用 WSL2 Ubuntu、课程 MineRL 0.4.4、Python 3.8、JDK 8 和 Xvfb，单进程一实例，最多三个同时运行。以下命令汇总各批次的任务、种子及试次。复现特定历史批次时，保留交付版采集脚本，从逐局清单所列提交取出相应的 `mc_rl/expert.py`。

```bash
d="$HOME/.local/share/mc-lwy"
export JAVA_HOME="$d/jdk8"
export PATH="$d/py38/bin:$JAVA_HOME/bin:$PATH"
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
# 第一轮：1112、1118、1130；第二轮：1113、1124
for seed in 1112 1118 1130 1113 1124; do
  xvfb-run -a python scripts/collect_agent2_repair.py "$seed" wood craft tools hunt eat
done
# 筛查自然出生点；日志包含只 reset 未执行决策的世界
xvfb-run -a python scripts/collect_agent2_repair.py 1150 eat --screen-seeds 16 --limit 3
for seed in 1116 1872; do
  xvfb-run -a python scripts/collect_agent2_repair.py "$seed" hunt eat
done
for seed in 1112 1118 1154; do
  xvfb-run -a python scripts/collect_agent2_repair.py "$seed" eat --trial 2
done
xvfb-run -a python scripts/collect_agent2_repair.py 1162 hunt
for seed in 1116 1154 1872; do
  xvfb-run -a python scripts/collect_agent2_repair.py "$seed" eat --trial 3
done
python -m scripts.audit_agent2_repair --holdout 1124 1154 1162
sha256sum -c evidence/agent2/repair_v1/SHA256SUMS
```

采集脚本自动跳过已有逐局记录。复跑数据应写在独立检出。只打开回放可运行 `python scripts/mcrl.py render --npz evidence/agent2/repair_v1/replays/eat_1162.npz`。原老师的专项 mock 测试两项均通过。返工最终运行 `python -m unittest discover -s tests`，43 项中 39 项通过，4 项由框架跳过。整个返工只有脚本老师环境交互，学生训练新增 0 决策步、0 局；最终学习策略的成绩仍须由 1 号评测。
