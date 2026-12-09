# 本轮真实采集统计

| 场景 | 尝试 | 成功 | 失败 | 尝试训练 / 验证世界 | 成功训练 / 验证世界 | 连续回放 |
|---|---:|---:|---:|---:|---:|---|
| 连续挥空后取得首木 | 9 | 5 | 4 | 7 / 2 | 4 / 1 | [3958](replays/first_log_3958_obstacle.html) · [3955](replays/first_log_3955_offset.html) |
| 一根原木后继续攒木到合成 | 12 | 7 | 5 | 6 / 4 | 3 / 3 | [3958](replays/stockpile_3958_direct.html) · [3955](replays/stockpile_3955_offset.html) |
| 岸上绕行后采木 | 8 | 3 | 5 | 3 / 2 | 2 / 1 | [3958](replays/avoid_to_log_3958_obstacle.html) · [3951](replays/avoid_to_log_3951_range.html) |
| 落水后上岸并采到木 | 8 | 3 | 5 | 3 / 4 | 1 / 1 | [3972](replays/swim_to_log_3972_shore_entry.html) · [3965](replays/swim_to_log_3965_water.html) |
| 缺料补木、料齐合成并放台 | 12 | 8 | 4 | 6 / 4 | 3 / 4 | [3958](replays/materials_3958_direct.html) · [3951](replays/materials_3951_range.html) |
| 首次放置失败后换位放台 | 9 | 5 | 4 | 5 / 4 | 2 / 3 | [3958](replays/table_retry_3958_obstacle.html) · [3951](replays/table_retry_3951_range.html) |
| 首次放置即成功 | 8 | 3 | 5 | 3 / 4 | 2 / 1 | [3958](replays/table_direct_3958_direct.html) · [3953](replays/table_direct_3953_water.html) |

每次进入一类场景按一局计数；成功训练和验证世界数按种子去重。计数条件见[交接说明](README.md)。下载 HTML 后可离线逐帧查看。
