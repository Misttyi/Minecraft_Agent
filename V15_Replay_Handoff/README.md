# V15 原始回放交接 · 4 号 → 1 号

[专项时间轴、判定条件与 HTML 接入说明](handoff/agent4_replay.md) · [逐局目录](manifest.json) · [校验结论](validation_summary.md) · [逐局校验数据](validation.json) · [分包大小与摘要](packages.json) · [压缩包 SHA-256](SHA256SUMS.txt)

**原始画面找回 100/100 局。P0 指定 13 局全部找到，可独立下载。** P1 两包含 15 局对照，其余五包含 72 局。归档共 618,077,208 字节。8 个包分别解压到空目录校验通过，合并复验也通过。未启动游戏、训练或更新参数，未改动既有分支。该目录是证据交接材料，不应整包加入课程提交 ZIP。

## 先看全天专项 149

仅需表中第一包。解压，在 V15_Replay_P0 目录运行以下命令。需要 Python 3.8+、NumPy，无需 MineRL 或 CUDA。

```bash
python -B verify_replay_package.py
python -B read_replay.py survive_day 149 --tick 8879
python -B read_replay.py survive_day 149 --tick 9633
```

预期 PASS 13 episodes 8668 frames []。8879 时羊肉从 2 减至 1，饱食度从 18 回到 20。9633 时首次满足庇护条件，动作是 forward_jump。十个检查点及前后帧号见交接说明。建议随后取 hunt 83/211、eat 47/211、torch 11/149 对照多种子结果。

## 获取全部数据

请在新目录操作。若仓库需要登录，使用有读取权限的 Git 凭据。进入分支内的 V15_Replay_Handoff 后运行合并脚本，最后一个参数须为尚不存在的目录。

```bash
git -c core.autocrlf=false clone --depth 1 --single-branch --branch agent4/v15-replay-handoff https://github.com/Misttyi/Minecraft_Agent.git V15_Transfer
cd V15_Transfer/V15_Replay_Handoff
python -B unpack_replays.py ../../V15_All
cd ../../V15_All
python -B verify_replay_package.py
```

脚本逐包校验大小和 SHA-256，提取一份公共材料和 100 局独立数据，再自动执行全量校验。最后一行可单独复验。预期 PASS 100 episodes 62973 frames []。根目录 SHA256SUMS.txt 针对 8 个压缩包，index/SHA256SUMS.txt 对应统一目录。单包自带各自的内部校验清单。不要手动覆盖各包的 manifest.json。全量 manifest.json 的 files 相对于合并目录，part 指向单独压缩包。

## 范围与限制

explore、wood、craft、tools、hunt、eat、shelter、nightfall、survive_day、torch 各 10 局。每项种子均为 11、23、47、83、149、211、307、401、503、607。固定种子曾用于训练，不能当作未见世界。每局含原样复制的 frames.npz、trace.jsonl.gz、result.json 和新增的 metadata.json。公共材料含配置、冻结成绩、源文件哈希、日志、录制及解析源码。权重沿用 1 号分支的 weights/best.pt，SHA-256 为 `25aa0165999ecf6ff3d9a54672ccfa5241ae31c0addafe9879ab95828d47e2c9`。

- 全部 100 局按宏动作边界录制。62,209 个宏动作加 100 张初始画面和 664 张攻击补充采样，共 62,973 张 RGB。预定采样点缺失为 0，逐刻连续录像为 0 局。相对逐刻口径未录 578,109 个时刻。死亡时的 info.error 未留存，终帧噪声筛查没有报警，无法完全排除随机回退。
- 用 ticks（int32）对齐 pov（uint8）。hunt、eat、torch 为 192×192，其他为 64×64。边界显示刚完成的动作、状态和新增事件。攻击中间帧不提前显示动作结算值。没有逐刻底层动作或完整观测，不能填补缺帧。课程完整示例仍用 1 号独立录制的 results/replay/craft_83.html。专项应标明“宏动作边界及攻击补充采样”。
- 专项总分 645/1000，63/100 局成功，全天专项 7/10、中位 23,980 刻。正式评测为 8/10、中位 23,968 刻，两组分开报告。冻结来源 agent4/v15-final 的 bde96ffe892b37ca19c25c86d2fd7a368e6c30f1，交接基点 agent1/final 的 65a4ddc3c3f2de2c99d6c1b0fe7ff7adac5b8912。

## 独立下载与校验清单

|压缩包|局数|字节|SHA-256|
|---|---:|---:|---|
|[V15_Replay_P0.zip](https://github.com/Misttyi/Minecraft_Agent/raw/92da62f8783fdc7a8f93f4c8927f3632c8289f6e/V15_Replay_Handoff/V15_Replay_P0.zip)|13|71,439,595|`024051b1308bb6a2c8cf26e0a1b42776cb664792bad7eb0555c344cfc9d580f8`|
|[V15_Replay_P1_01.zip](https://github.com/Misttyi/Minecraft_Agent/raw/92da62f8783fdc7a8f93f4c8927f3632c8289f6e/V15_Replay_Handoff/V15_Replay_P1_01.zip)|5|79,610,523|`6ae323813a8e5fc6223a8383cfd57a4a04cb7d8f93bf365f8c3c3577fdfcda58`|
|[V15_Replay_P1_02.zip](https://github.com/Misttyi/Minecraft_Agent/raw/92da62f8783fdc7a8f93f4c8927f3632c8289f6e/V15_Replay_Handoff/V15_Replay_P1_02.zip)|10|69,686,982|`d245a6a7f1b9772b7944628fe45a428346edd2337af35c9e55b7edb21e9d2784`|
|[V15_Replay_Remainder_01.zip](https://github.com/Misttyi/Minecraft_Agent/raw/92da62f8783fdc7a8f93f4c8927f3632c8289f6e/V15_Replay_Handoff/V15_Replay_Remainder_01.zip)|4|79,668,924|`d9761632cce25d4763f6f8644c40867a3433eef33f7b9a2050a0129d3c9cc922`|
|[V15_Replay_Remainder_02.zip](https://github.com/Misttyi/Minecraft_Agent/raw/92da62f8783fdc7a8f93f4c8927f3632c8289f6e/V15_Replay_Handoff/V15_Replay_Remainder_02.zip)|4|79,672,731|`dd5e9057822a73c917ce39341d8a8173b5f0bb1cf69e52032da59bce9e533e28`|
|[V15_Replay_Remainder_03.zip](https://github.com/Misttyi/Minecraft_Agent/raw/92da62f8783fdc7a8f93f4c8927f3632c8289f6e/V15_Replay_Handoff/V15_Replay_Remainder_03.zip)|5|79,658,676|`59998720a271d533810c2f8bae8f72f8a8f4382aa966874b3b1fa27d90c74298`|
|[V15_Replay_Remainder_04.zip](https://github.com/Misttyi/Minecraft_Agent/raw/92da62f8783fdc7a8f93f4c8927f3632c8289f6e/V15_Replay_Handoff/V15_Replay_Remainder_04.zip)|7|79,686,651|`b1447c7c155e4fef132ac33f6a36007c7dcd489076fe4fc15fc142abcb33f021`|
|[V15_Replay_Remainder_05.zip](https://github.com/Misttyi/Minecraft_Agent/raw/92da62f8783fdc7a8f93f4c8927f3632c8289f6e/V15_Replay_Handoff/V15_Replay_Remainder_05.zip)|52|78,653,126|`7af3741fa73ad21b43690ccd1052d32efb61bfb1db9a18bdb355d67ba16e4591`|
