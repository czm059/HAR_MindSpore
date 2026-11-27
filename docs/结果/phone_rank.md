# 手机数据可演示性排名

数据目录：`C:\Users\崔紫萌\Desktop\机器学习小组作业\小组成员的数据采集`｜文件数 54｜评估通路：RF 26 维（胸戴 4 类 798 窗）+ CNN 部署模型（7 类）

> 评分 = 最长连续正确区间(秒) × 该区间平均置信度；只看 4 类内的段。

| # | 文件 | 被试 | 真实 | 位置 | RF 正确 | RF 连续 | RF 置信 | CNN 正确 | CNN 连续 | RMS比 | 评分 |
|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | P02_run_front_pocket_2026-11-27T10-23-28-740Z.csv | P02 | jog | front_pocket | 10/10 | 30s | 0.85 | 10/10 | 30s | 1.48 | 30.0 |
| 2 | P04_bike_front_pocket_2026-11-25T09-19-34-360Z.csv | P04 | bike | front_pocket | 6/10 | 12s | 0.44 | 10/10 | 30s | 0.85 | 29.9 |
| 3 | P03_run_front_pocket_2026-11-27T02-56-37-374Z.csv | P03 | jog | front_pocket | 10/10 | 30s | 0.85 | 10/10 | 30s | 0.91 | 29.9 |
| 4 | P01_stairs_front_pocket_2026-11-25T08-46-40-969Z.csv | P01 | stairs | front_pocket | 1/10 | 3s | 0.53 | 10/10 | 30s | 2.23 | 29.8 |
| 5 | P01_walk_bag_other_2026-11-27T05-29-21-456Z.csv | P01 | walk | bag_other | 10/10 | 30s | 0.88 | 10/10 | 30s | 1.19 | 29.7 |
| 6 | P04_run_front_pocket_2026-11-27T04-35-54-280Z.csv | P04 | jog | front_pocket | 10/10 | 30s | 0.82 | 10/10 | 30s | 0.96 | 29.6 |
| 7 | P02_stairs_hand_swing_2026-11-25T14-18-28-015Z.csv | P02 | stairs | hand_swing | 1/10 | 3s | 0.61 | 10/10 | 30s | 2.0 | 28.8 |
| 8 | P02_walk_front_pocket_2026-11-25T14-03-58-411Z.csv | P02 | walk | front_pocket | 10/10 | 30s | 0.93 | 0/10 | 0s | 0.81 | 27.9 |
| 9 | P02_stairs_front_pocket_2026-11-25T14-19-43-718Z.csv | P02 | stairs | front_pocket | 8/10 | 21s | 0.55 | 10/10 | 30s | 1.47 | 27.3 |
| 10 | P01_stairs_hand_viewing_2026-11-25T05-50-47-861Z.csv | P01 | stairs | hand_viewing | 3/10 | 6s | 0.53 | 10/10 | 30s | 1.33 | 27.3 |
| 11 | P01_bike_bag_other_2026-11-25T05-45-17-746Z.csv | P01 | bike | bag_other | 10/10 | 30s | 0.75 | 10/10 | 30s | 0.53 | 27.2 |
| 12 | P04_walk_hand_viewing_2026-11-25T08-51-33-935Z.csv | P04 | walk | hand_viewing | 10/10 | 30s | 0.90 | 0/10 | 0s | 0.96 | 26.9 |
| 13 | P01_run_hand_swing_2026-11-25T09-41-41-752Z.csv | P01 | jog | hand_swing | 10/10 | 30s | 0.77 | 10/10 | 30s | 0.9 | 26.5 |
| 14 | P01_bike_front_pocket_2026-11-25T08-59-57-264Z.csv | P01 | bike | front_pocket | 10/10 | 30s | 0.87 | 3/10 | 3s | 0.37 | 26.2 |
| 15 | P03_run_front_pocket_2026-11-27T02-57-34-315Z.csv | P03 | jog | front_pocket | 10/10 | 30s | 0.85 | 9/10 | 15s | 0.86 | 25.5 |
| 16 | P02_bike_bag_other_2026-11-25T14-15-56-917Z.csv | P02 | bike | bag_other | 10/10 | 30s | 0.83 | 1/10 | 3s | 0.54 | 24.9 |
| 17 | P04_bike_hand_viewing_2026-11-25T09-18-31-920Z.csv | P04 | bike | hand_viewing | 10/10 | 30s | 0.80 | 0/10 | 0s | 1.38 | 24.1 |
| 18 | P02_bike_mixed_2026-11-25T14-11-15-515Z.csv | P02 | bike | mixed | 2/10 | 3s | 0.50 | 8/10 | 24s | 1.9 | 23.9 |
| 19 | P01_bike_hand_viewing_2026-11-25T05-44-07-894Z.csv | P01 | bike | hand_viewing | 10/10 | 30s | 0.78 | 9/10 | 27s | 0.62 | 23.5 |
| 20 | P04_run_hand_swing_2026-11-27T04-41-18-770Z.csv | P04 | jog | hand_swing | 10/10 | 30s | 0.77 | 2/10 | 3s | 1.28 | 23.0 |
| 21 | P04_run_hand_swing_2026-11-27T04-42-06-076Z.csv | P04 | jog | hand_swing | 10/10 | 30s | 0.76 | 0/10 | 0s | 1.33 | 22.9 |
| 22 | P03_walk_front_pocket_2026-11-27T02-55-05-066Z.csv | P03 | walk | front_pocket | 6/10 | 6s | 0.59 | 9/10 | 27s | 0.98 | 21.8 |
| 23 | P02_run_hand_swing_2026-11-25T14-22-41-358Z.csv | P02 | jog | hand_swing | 10/10 | 30s | 0.72 | 3/10 | 6s | 1.16 | 21.7 |
| 24 | P01_walk_hand_viewing_2026-11-25T05-38-38-373Z.csv | P01 | walk | hand_viewing | 10/10 | 30s | 0.67 | 0/10 | 0s | 1.03 | 20.1 |
| 25 | P04_stairs_front_pocket_2026-11-27T08-19-38-381Z.csv | P04 | stairs | front_pocket | 9/10 | 27s | 0.73 | 7/10 | 21s | 1.27 | 19.7 |
| 26 | P01_stairs_bag_other_2026-11-27T08-07-37-562Z.csv | P01 | stairs | bag_other | 8/10 | 24s | 0.74 | 0/10 | 0s | 0.92 | 17.8 |
| 27 | P01_bike_hand_swing_2026-11-25T09-00-47-687Z.csv | P01 | bike | hand_swing | 8/10 | 21s | 0.80 | 5/10 | 9s | 1.83 | 16.8 |
| 28 | P04_stairs_front_pocket_2026-11-27T08-18-21-718Z.csv | P04 | stairs | front_pocket | 9/10 | 21s | 0.68 | 7/10 | 12s | 0.86 | 14.4 |
| 29 | P01_run_bag_other_2026-11-27T08-15-43-052Z.csv | P01 | jog | bag_other | 9/10 | 18s | 0.79 | 4/10 | 6s | 0.66 | 14.2 |
| 30 | P04_bike_bag_other_2026-11-26T01-11-38-773Z.csv | P04 | bike | bag_other | 9/10 | 18s | 0.73 | 0/10 | 0s | 0.83 | 13.2 |
| 31 | P01_walk_front_pocket_2026-11-25T05-42-05-619Z.csv | P01 | walk | front_pocket | 9/10 | 18s | 0.71 | 0/10 | 0s | 1.33 | 12.8 |
| 32 | P04_bike_bag_other_2026-11-26T01-12-59-704Z.csv | P04 | bike | bag_other | 9/10 | 27s | 0.47 | 0/10 | 0s | 0.76 | 12.7 |
| 33 | P03_walk_front_pocket_2026-11-27T02-53-59-237Z.csv | P03 | walk | front_pocket | 9/10 | 27s | 0.46 | 0/10 | 0s | 0.93 | 12.5 |
| 34 | P04_bike_hand_viewing_2026-11-25T09-17-43-316Z.csv | P04 | bike | hand_viewing | 8/10 | 15s | 0.75 | 0/10 | 0s | 0.9 | 11.2 |
| 35 | P02_bike_front_pocket_2026-11-25T14-09-13-663Z.csv | P02 | bike | front_pocket | 4/10 | 12s | 0.69 | 1/10 | 3s | 1.86 | 8.2 |
| 36 | P01_walk_hand_swing_2026-11-25T05-36-53-339Z 2.csv | P01 | walk | hand_swing | 8/10 | 18s | 0.43 | 0/10 | 0s | 1.85 | 7.7 |
| 37 | P01_stairs_front_pocket_2026-11-27T05-28-06-703Z.csv | P01 | stairs | front_pocket | 2/10 | 3s | 0.49 | 5/10 | 9s | 1.86 | 7.5 |
| 38 | P04_bike_hand_viewing_2026-11-26T01-15-28-881Z.csv | P04 | bike | hand_viewing | 5/10 | 9s | 0.77 | 0/10 | 0s | 1.1 | 6.9 |
| 39 | P03_stairs_front_pocket_2026-11-27T03-00-14-742Z.csv | P03 | stairs | front_pocket | 6/10 | 12s | 0.57 | 2/10 | 6s | 1.26 | 6.8 |
| 40 | P04_walk_hand_swing_2026-11-25T08-52-22-806Z.csv | P04 | walk | hand_swing | 4/10 | 9s | 0.59 | 0/10 | 0s | 1.09 | 5.3 |
| 41 | P01_walk_mixed_2026-11-25T05-52-16-957Z.csv | P01 | walk | mixed | 7/10 | 9s | 0.56 | 2/10 | 6s | 1.97 | 5.3 |
| 42 | P04_bike_front_pocket_2026-11-25T09-21-08-733Z.csv | P04 | bike | front_pocket | 0/10 | 0s | 0.00 | 2/10 | 6s | 0.71 | 4.8 |
| 43 | P02_bike_hand_viewing_2026-11-25T14-10-12-041Z.csv | P02 | bike | hand_viewing | 7/10 | 9s | 0.45 | 0/10 | 0s | 0.68 | 4.0 |
| 44 | P02_walk_hand_viewing_2026-11-25T14-01-42-232Z.csv | P02 | walk | hand_viewing | 3/10 | 6s | 0.52 | 0/10 | 0s | 0.45 | 3.1 |
| 45 | P03_stairs_front_pocket_2026-11-27T03-01-58-273Z.csv | P03 | stairs | front_pocket | 4/10 | 6s | 0.49 | 1/10 | 3s | 1.24 | 3.0 |
| 46 | P04_stairs_bag_other_2026-11-27T08-20-52-166Z.csv | P04 | stairs | bag_other | 2/10 | 3s | 0.78 | 0/10 | 0s | 1.82 | 2.4 |
| 47 | P04_bike_mixed_2026-11-25T09-23-55-335Z.csv | P04 | bike | mixed | 2/10 | 3s | 0.48 | 1/10 | 3s | 1.65 | 1.4 |
| 48 | P02_run_hand_viewing_2026-11-25T14-23-34-216Z.csv | P02 | jog | hand_viewing | 0/10 | 0s | 0.00 | 1/10 | 3s | 0.33 | 1.4 |
| 49 | P01_run_hand_viewing_2026-11-25T09-42-26-879Z.csv | P01 | jog | hand_viewing | 0/10 | 0s | 0.00 | 0/10 | 0s | 0.3 | 0.0 |
| 50 | P02_stairs_bag_other_2026-11-27T11-03-10-301Z.csv | P02 | stairs | bag_other | 0/10 | 0s | 0.00 | 0/10 | 0s | 1.18 | 0.0 |
| 51 | P04_bike_hand_swing_2026-11-25T09-22-14-441Z.csv | P04 | bike | hand_swing | 0/10 | 0s | 0.00 | 0/10 | 0s | 1.51 | 0.0 |
| 52 | P04_bike_hand_swing_2026-11-25T09-23-00-116Z.csv | P04 | bike | hand_swing | 0/10 | 0s | 0.00 | 0/10 | 0s | 1.15 | 0.0 |

## 每类候选（RF 优先，连续 ≥18s 才列）

- **walk**：
  - `P02_walk_front_pocket_2026-11-25T14-03-58-411Z.csv`（P02，front_pocket） RF 10/10 连 30s 置信 0.93｜CNN 连 0s｜—
  - `P04_walk_hand_viewing_2026-11-25T08-51-33-935Z.csv`（P04，hand_viewing） RF 10/10 连 30s 置信 0.90｜CNN 连 0s｜—
  - `P01_walk_bag_other_2026-11-27T05-29-21-456Z.csv`（P01，bag_other） RF 10/10 连 30s 置信 0.88｜CNN 连 30s｜✅ 双通路都过
- **stairs**：
  - `P04_stairs_front_pocket_2026-11-27T08-19-38-381Z.csv`（P04，front_pocket） RF 9/10 连 27s 置信 0.73｜CNN 连 21s｜✅ 双通路都过
  - `P01_stairs_bag_other_2026-11-27T08-07-37-562Z.csv`（P01，bag_other） RF 8/10 连 24s 置信 0.74｜CNN 连 0s｜—
  - `P04_stairs_front_pocket_2026-11-27T08-18-21-718Z.csv`（P04，front_pocket） RF 9/10 连 21s 置信 0.68｜CNN 连 12s｜—
- **bike**：
  - `P01_bike_front_pocket_2026-11-25T08-59-57-264Z.csv`（P01，front_pocket） RF 10/10 连 30s 置信 0.87｜CNN 连 3s｜—
  - `P02_bike_bag_other_2026-11-25T14-15-56-917Z.csv`（P02，bag_other） RF 10/10 连 30s 置信 0.83｜CNN 连 3s｜—
  - `P04_bike_hand_viewing_2026-11-25T09-18-31-920Z.csv`（P04，hand_viewing） RF 10/10 连 30s 置信 0.80｜CNN 连 0s｜—
- **jog**：
  - `P03_run_front_pocket_2026-11-27T02-57-34-315Z.csv`（P03，front_pocket） RF 10/10 连 30s 置信 0.85｜CNN 连 15s｜—
  - `P02_run_front_pocket_2026-11-27T10-23-28-740Z.csv`（P02，front_pocket） RF 10/10 连 30s 置信 0.85｜CNN 连 30s｜✅ 双通路都过
  - `P03_run_front_pocket_2026-11-27T02-56-37-374Z.csv`（P03，front_pocket） RF 10/10 连 30s 置信 0.85｜CNN 连 30s｜✅ 双通路都过

## 推荐演示组合

**同一被试 `P04`**：4 类齐全，最短连续 27s（演示时可以说这是一段连续的日常记录：走路 → 上楼梯 → 骑车 → 跑步）

- walk   `P04_walk_hand_viewing_2026-11-25T08-51-33-935Z.csv`（hand_viewing） RF 10/10 连 30s 置信 0.90
- stairs `P04_stairs_front_pocket_2026-11-27T08-19-38-381Z.csv`（front_pocket） RF 9/10 连 27s 置信 0.73
- bike   `P04_bike_hand_viewing_2026-11-25T09-18-31-920Z.csv`（hand_viewing） RF 10/10 连 30s 置信 0.80
- jog    `P04_run_front_pocket_2026-11-27T04-35-54-280Z.csv`（front_pocket） RF 10/10 连 30s 置信 0.82

拼接命令（时间自动连续）：
```powershell
python scripts/09_segment_timeline.py --files "$PHONE/P04_walk_hand_viewing_2026-11-25T08-51-33-935Z.csv" "$PHONE/P04_stairs_front_pocket_2026-11-27T08-19-38-381Z.csv" "$PHONE/P04_bike_hand_viewing_2026-11-25T09-18-31-920Z.csv" "$PHONE/P04_run_front_pocket_2026-11-27T04-35-54-280Z.csv" --name demo
```
