# 2 号 lwy → 3 号 lqr · 示范数据 v3

3 号可以用这一版继续 BC 与 DAgger。代码和数据在 `agent2-handoff-v3` 分支，分支包含前一版 `repair_v1`。本次交付包含采木、工具、狩猎、进食四项真实 MineRL 示范。

## 先读这三份清单

| 用途 | 完整回合 | 决策样本 | 确认进食 |
| --- | ---: | ---: | ---: |
| [新增训练集](../runs/demo/foraging_v3/train.txt) | 27 | 5,462 | 6 |
| [新增验证集](../runs/demo/foraging_v3/validation.txt) | 11 | 2,969 | 4 |
| [诊断留档](../runs/demo/foraging_v3/diagnostic.txt) | 44 | 28,819 | 0 |

训练集包含采木 8 局、工具 8 局、狩猎 5 局、进食 6 局。验证集含这四项各 2、2、3、4 局。验证种子为 1728、1729、1824、1922、2121，同一种子的所有入选任务都在同一侧。原始 8,520 条与 v1 的既有训练、验证划分继续沿用。本轮两个新增集合与两份旧数据的世界种子均无交集。[逐局文件、校验值及入选原因](../runs/demo/foraging_v3/episodes.jsonl) · [每个动作的计数](../evidence/agent2/foraging_v3/handoff_counts.json)

在 3 号现有工作分支的仓库根目录执行下列命令，可以只取本轮的新数据和说明，继续使用自己的训练代码。

```bash
git fetch origin agent2-handoff-v3
git restore --source=FETCH_HEAD -- runs/demo/foraging_v3 handoff/agent2_foraging_v3.md
```

用项目原加载器直接读取。将新增训练集加入既有训练数据一次，把新增验证集用于单独评估。每个样本含 64×64 RGB 画面、61 维标准向量、33 项动作掩码和一个老师标签。目录内还保存了诊断样本，加载训练时以清单为准。

```python
from pathlib import Path
from mc_rl.imitation import load_demos

root = Path("runs/demo/foraging_v3")
train = load_demos((root / "train.txt").read_text().splitlines())
valid = load_demos((root / "validation.txt").read_text().splitlines())
assert len(train["labels"]) == 5462
assert len(valid["labels"]) == 2969
```
