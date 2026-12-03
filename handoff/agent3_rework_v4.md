# 3 号 lqr · v4 恢复示范返工

在 3 号上一版 `78e7364` 上合入 2 号 `agent2-recovery-v4@e9efdf0`，保留其采集器、逐局证据和清单。学生仍使用标准观测。训练和评测代码仍沿用团队的 64×64 RGB、61 维向量、33 项动作掩码。

## 数据与训练结果

2 号记录了 24 个真实老师回合。普通狩猎 5/6 局有肉，进食 4/8 局实际吃下，工具 5/6 局成功，定向失联狩猎 2/4 局完成整局任务。工具样本包含放台缺料后回原台制具。找回动物的部分失败原局只使用经过核验的找回片段。详见[2 号交接](agent2_recovery_v4.md)。

3 号按清单核对文件 SHA-256、样本形状、合法动作标签和种子划分。训练新增 12 份、2,949 条，验证 5 份、1,163 条。验证种子只用于选点后的比较。原示范、repair_v1、foraging_v3 的 18,667 条训练样本仍用于防止遗忘，合计 21,616 条。训练对已核验的命中、拾肉、装备、进食、找回片段及返台补料增加两次抽取。满饱食期间的长时间移动保留在常规训练采样内。以 v3 修复候选为初始权重，离线训练 12 个 epoch，按旧留出块、v1 和 v3 开发指标选择第 9 轮。

| v4 留出指标 | v3 候选 | v4 候选 |
| --- | ---: | ---: |
| 1,163 条全部动作一致率 | 17.80% | 19.43% |
| 82 条稀有动作一致率 | 26.83% | 28.05% |
| 按动作类别平均 | 26.91% | 30.17% |
| 找回动作区间 | 2/40 | 3/40 |
| 缺料补回原台区间 | 24/129 | 26/129 |
| 返台后的制具动作 | 0/2 | 1/2 |
| 装备肉事件对应动作 | 0/1 | 0/1 |

留出集按种子隔离，但选自有明确技能证据的少量老师轨迹。这里的一致率衡量对老师动作的预测，完整任务成功以真实回合的库存、事件和里程碑为准。老师能利用动物个体位置和老师专用的搜索状态；学生输入只有标准特征和画面，因此单靠 BC 未必能复现老师的找回策略。

开发集上，v3 示范动作一致率从 26.10% 升至 28.26%，但原始示范留出块从 75.39% 降至 73.05%。本轮选择来自离线开发指标，交接时应保留两个候选供统一评测。

真实回放显示瓶颈会随模型改变。v4 的 `tools_2800` 在 1864 游戏刻拿到第三根原木，到 3144 刻已把材料全做成 24 根木棍，背包中原木、木板和工作台均为 0。这局需要解决的是给工作台保留木板，以及材料用尽后恢复采集。此前 v3 在种子 2302 的重复放台是另一个失败场景。

## 真实技能对照

在两个新种子 2800、2801 上，两个冻结模型各跑 6 局。工具、狩猎、进食均为 **v3 0/2、v4 0/2**。工具的分数在种子 2800 从 0 变为 10，来自采到三根原木。两版狩猎和进食局均未取得肉。v4 的狩猎 2800 一直没离开出生点，狩猎 2801 的采样回放里主要是反复摆正视角。现有结果支持保留 v4 作为对照候选，最终采用哪个版本仍需正式评测。

后续若再补数据，优先给出学生当前能看到的画面下如何接近猎物并捡肉，以及在可做工作台时保留木板的示范。通过现有失败回放定位状态即可开始定向补采。v4 已验证的三类恢复段仍可继续使用。

## 交付产物

- [团队格式候选](../runs/bc/rework_v4/bc.pt)，SHA-256 `ecb8aa4a887a36e50baf621da05beed2063263843104957c953cd837ec38617c`。
- [课程 v1.2.0 格式](../runs/bc/rework_v4/bc_v1.2.0.pt)，SHA-256 `a5b76a02f5431f9275c45fd30d2688aa45c1f9f58ad45990fa9718ef8e87b7d1`。[课程格式前向核验](../runs/bc/rework_v4/course_export_check.json)中 107 条观测的 logits、价值输出和贪心动作一致。正式十种子仍需在课程评测入口验收。
- [阶段报告](../deliverables/report_agent3_rework_v4.pdf)、[看板](../deliverables/agent3_rework_v4_dashboard.html)、[训练与真实结果汇总](../runs/bc/rework_v4/summary.json)、[逐局结果和回放](../runs/eval/rework_v4/)。

原台账已使用 77,261 次策略训练决策、99 个已结束训练回合。本轮新增在线训练为 0。技能试跑使用冻结权重，规模与参数另见汇总及报告。正式集成时由 1 号沿用统一十种子和课程接口对照新旧候选。

## 复现

在仓库根目录、已有 NumPy 和 PyTorch 的 Python 环境执行。若重训，请换一个新的输出目录。输出文件的实际 SHA-256 应从本次运行记录读取。

```bash
python scripts/train_agent3_rework.py --recovery-v4 \
  --init runs/bc/rework_v3/dapg_repair/bc.pt --run runs/bc/rework_v4_repeat \
  --epochs 12 --batch-size 256 --lr 0.00005 --balance 0.5 --seed 0 --device cpu
python -m unittest scripts.test_agent3_rework scripts.test_agent2_v4 -v
python deliverables/build_agent3_v4.py
python deliverables/build_agent3_report.py --v4
```

真实评估需要可运行的 Linux MineRL 0.4.4、Python 3.8、JDK 8、Xvfb。两份权重分别在相同的任务和种子上运行。下例使用独立输出目录，避免覆盖交付的原始结果。回放可用 `python scripts/mcrl.py render --npz 回放文件.npz` 生成 HTML。

```bash
for model in v3_baseline v4_candidate; do
  if [ "$model" = v3_baseline ]; then
    checkpoint=runs/bc/rework_v3/dapg_repair/bc.pt
  else
    checkpoint=runs/bc/rework_v4/bc.pt
  fi
  for task in tools hunt eat; do
    for seed in 2800 2801; do
      xvfb-run -a python scripts/eval_agent3_rework.py \
        --env minerl --record --task "$task" --seed "$seed" --checkpoint "$checkpoint" \
        --output "runs/eval/rework_v4_repeat/${model}/${task}_${seed}.json"
    done
  done
done
```
