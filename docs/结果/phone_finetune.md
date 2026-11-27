# 手机数据微调对照实验

数据目录：`C:\Users\崔紫萌\Desktop\机器学习小组作业\小组成员的数据采集`｜胸戴 4 类 798 窗｜手机 52 段

> 三种协议只改「训练集里放谁」，模型与特征完全一致。演示封存段在任何协议下都不参与训练。

## 1. 协议对照（RF 26 维）

| 协议 | 训练集 | 测试段数 | 逐窗准确率 | 整段准确率 |
|---|---|---:|---:|---:|
| P0 不微调 | 胸戴 798 窗 | 15 | 75.3% (113/150) | 12/15 (80%) |
| P1a 混合微调 | 胸戴 798 窗 + 手机 35 段 | 15 | 84.0% (126/150) | 13/15 (87%) |
| P1b 本人微调 | 胸戴 + **本人**其他手机段 | 15 | 82.0% (123/150) | 13/15 (87%) |
| P2 跨被试（合计） | 胸戴 + 其他被试手机 | 52 | 71.5% (372/520) | 39/52 (75%) |
| P2 跨被试（只算封存 10 段） | 胸戴 + 其他被试手机 | 15 | 79.3% (119/150) | 12/15 (80%) |

**怎么读这张表**：P0→P1a/P1b 的差值就是「把手机数据加进训练」的收益；P1 与 P2 的差距就是「个性化」与「真泛化」的差距。

## 2. 微调到底改了什么（P0 → P1a 逐段对比）

| 文件 | 真实 | 位置 | 微调前 | 微调后 | 变化 |
|---|---|---|---:|---:|---|
| P01_run_bag_other_2026-11-27T08-15-43-… | jog | bag_other | 9/10 | 8/10 | -1 |
| P02_stairs_bag_other_2026-11-27T11-03-… | stairs | bag_other | 0/10 | 1/10 | +1 |
| P03_walk_front_pocket_2026-11-27T02-53… | walk | front_pocket | 5/10 | 8/10 | +3 |
| P03_stairs_front_pocket_2026-11-27T03-… | stairs | front_pocket | 6/10 | 10/10 | +4 |
| P04_stairs_bag_other_2026-11-27T08-20-… | stairs | bag_other | 2/10 | 8/10 | +6 |

**结论**：微调不是「数据越多越好」。训练里有什么**位置**，决定了测试时哪种位置能认——本实验里训练的手机楼梯只有「手持」姿势，而测试的是「前裤袋」楼梯，于是楼梯段反而崩掉；这正是报告 §9 那条结论（微调数据必须覆盖测试时的位置与类别）的定量复现。要提升，必须按缺少的「位置 × 类别」组合补录数据。

## 3. P1a 混合微调 逐段明细

| 文件 | 被试 | 真实 | 位置 | 窗正确 | 段结论 |
|---|---|---|---|---:|---|
| P01_walk_bag_other_2026-11-27T05-29-21-4… | P01 | walk | bag_other | 10/10 | ✅ |
| P01_stairs_bag_other_2026-11-27T08-07-37… | P01 | stairs | bag_other | 7/10 | ✅ |
| P01_bike_bag_other_2026-11-25T05-45-17-7… | P01 | bike | bag_other | 10/10 | ✅ |
| P01_run_bag_other_2026-11-27T08-15-43-05… | P01 | jog | bag_other | 8/10 | ✅ |
| P02_walk_front_pocket_2026-11-25T14-03-5… | P02 | walk | front_pocket | 10/10 | ✅ |
| P02_stairs_bag_other_2026-11-27T11-03-10… | P02 | stairs | bag_other | 1/10 | ❌(walk) |
| P02_bike_bag_other_2026-11-25T14-15-56-9… | P02 | bike | bag_other | 10/10 | ✅ |
| P02_run_front_pocket_2026-11-27T10-23-28… | P02 | jog | front_pocket | 10/10 | ✅ |
| P03_walk_front_pocket_2026-11-27T02-53-5… | P03 | walk | front_pocket | 8/10 | ✅ |
| P03_stairs_front_pocket_2026-11-27T03-00… | P03 | stairs | front_pocket | 10/10 | ✅ |
| P03_run_front_pocket_2026-11-27T02-56-37… | P03 | jog | front_pocket | 10/10 | ✅ |
| P04_walk_hand_swing_2026-11-25T08-52-22-… | P04 | walk | hand_swing | 4/10 | ❌(bike) |
| P04_stairs_bag_other_2026-11-27T08-20-52… | P04 | stairs | bag_other | 8/10 | ✅ |
| P04_bike_bag_other_2026-11-26T01-11-38-7… | P04 | bike | bag_other | 10/10 | ✅ |
| P04_run_front_pocket_2026-11-27T04-35-54… | P04 | jog | front_pocket | 10/10 | ✅ |

## 4. P2 跨被试 逐段明细（RF）

| 文件 | 被试 | 真实 | 位置 | 窗正确 | 段结论 |
|---|---|---|---|---:|---|
| P01_bike_bag_other_2026-11-25T05-45-17-7… | P01 | bike | bag_other | 10/10 | ✅ |
| P01_bike_front_pocket_2026-11-25T08-59-5… | P01 | bike | front_pocket | 10/10 | ✅ |
| P01_bike_hand_swing_2026-11-25T09-00-47-… | P01 | bike | hand_swing | 7/10 | ✅ |
| P01_bike_hand_viewing_2026-11-25T05-44-0… | P01 | bike | hand_viewing | 10/10 | ✅ |
| P01_run_bag_other_2026-11-27T08-15-43-05… | P01 | jog | bag_other | 8/10 | ✅ |
| P01_run_hand_swing_2026-11-25T09-41-41-7… | P01 | jog | hand_swing | 10/10 | ✅ |
| P01_run_hand_viewing_2026-11-25T09-42-26… | P01 | jog | hand_viewing | 0/10 | ❌(walk) |
| P01_stairs_bag_other_2026-11-27T08-07-37… | P01 | stairs | bag_other | 8/10 | ✅ |
| P01_stairs_front_pocket_2026-11-25T08-46… | P01 | stairs | front_pocket | 7/10 | ✅ |
| P01_stairs_front_pocket_2026-11-27T05-28… | P01 | stairs | front_pocket | 10/10 | ✅ |
| P01_stairs_hand_viewing_2026-11-25T05-50… | P01 | stairs | hand_viewing | 6/10 | ✅ |
| P01_walk_bag_other_2026-11-27T05-29-21-4… | P01 | walk | bag_other | 10/10 | ✅ |
| P01_walk_front_pocket_2026-11-25T05-42-0… | P01 | walk | front_pocket | 2/10 | ❌(stairs) |
| P01_walk_hand_swing_2026-11-25T05-36-53-… | P01 | walk | hand_swing | 2/10 | ❌(jog) |
| P01_walk_hand_viewing_2026-11-25T05-38-3… | P01 | walk | hand_viewing | 10/10 | ✅ |
| P01_walk_mixed_2026-11-25T05-52-16-957Z.… | P01 | walk | mixed | 0/10 | ❌(stairs) |
| P02_bike_bag_other_2026-11-25T14-15-56-9… | P02 | bike | bag_other | 10/10 | ✅ |
| P02_bike_front_pocket_2026-11-25T14-09-1… | P02 | bike | front_pocket | 6/10 | ✅ |
| P02_bike_hand_viewing_2026-11-25T14-10-1… | P02 | bike | hand_viewing | 10/10 | ✅ |
| P02_bike_mixed_2026-11-25T14-11-15-515Z.… | P02 | bike | mixed | 6/10 | ✅ |
| P02_run_front_pocket_2026-11-27T10-23-28… | P02 | jog | front_pocket | 10/10 | ✅ |
| P02_run_hand_swing_2026-11-25T14-22-41-3… | P02 | jog | hand_swing | 10/10 | ✅ |
| P02_run_hand_viewing_2026-11-25T14-23-34… | P02 | jog | hand_viewing | 5/10 | ✅ |
| P02_stairs_bag_other_2026-11-27T11-03-10… | P02 | stairs | bag_other | 2/10 | ❌(walk) |
| P02_stairs_front_pocket_2026-11-25T14-19… | P02 | stairs | front_pocket | 10/10 | ✅ |
| P02_stairs_hand_swing_2026-11-25T14-18-2… | P02 | stairs | hand_swing | 2/10 | ❌(walk) |
| P02_walk_front_pocket_2026-11-25T14-03-5… | P02 | walk | front_pocket | 10/10 | ✅ |
| P02_walk_hand_viewing_2026-11-25T14-01-4… | P02 | walk | hand_viewing | 0/10 | ❌(bike) |
| P03_run_front_pocket_2026-11-27T02-56-37… | P03 | jog | front_pocket | 10/10 | ✅ |
| P03_run_front_pocket_2026-11-27T02-57-34… | P03 | jog | front_pocket | 10/10 | ✅ |
| P03_stairs_front_pocket_2026-11-27T03-00… | P03 | stairs | front_pocket | 9/10 | ✅ |
| P03_stairs_front_pocket_2026-11-27T03-01… | P03 | stairs | front_pocket | 8/10 | ✅ |
| P03_walk_front_pocket_2026-11-27T02-53-5… | P03 | walk | front_pocket | 1/10 | ❌(bike) |
| P03_walk_front_pocket_2026-11-27T02-55-0… | P03 | walk | front_pocket | 0/10 | ❌(bike) |
| P04_bike_bag_other_2026-11-26T01-11-38-7… | P04 | bike | bag_other | 10/10 | ✅ |
| P04_bike_bag_other_2026-11-26T01-12-59-7… | P04 | bike | bag_other | 10/10 | ✅ |
| P04_bike_front_pocket_2026-11-25T09-19-3… | P04 | bike | front_pocket | 10/10 | ✅ |
| P04_bike_front_pocket_2026-11-25T09-21-0… | P04 | bike | front_pocket | 6/10 | ✅ |
| P04_bike_hand_swing_2026-11-25T09-22-14-… | P04 | bike | hand_swing | 2/10 | ❌(stairs) |
| P04_bike_hand_swing_2026-11-25T09-23-00-… | P04 | bike | hand_swing | 3/10 | ❌(stairs) |
| P04_bike_hand_viewing_2026-11-25T09-17-4… | P04 | bike | hand_viewing | 10/10 | ✅ |
| P04_bike_hand_viewing_2026-11-25T09-18-3… | P04 | bike | hand_viewing | 10/10 | ✅ |
| P04_bike_hand_viewing_2026-11-26T01-15-2… | P04 | bike | hand_viewing | 9/10 | ✅ |
| P04_bike_mixed_2026-11-25T09-23-55-335Z.… | P04 | bike | mixed | 3/10 | ❌(stairs) |
| P04_run_front_pocket_2026-11-27T04-35-54… | P04 | jog | front_pocket | 10/10 | ✅ |
| P04_run_hand_swing_2026-11-27T04-41-18-7… | P04 | jog | hand_swing | 10/10 | ✅ |
| P04_run_hand_swing_2026-11-27T04-42-06-0… | P04 | jog | hand_swing | 10/10 | ✅ |
| P04_stairs_bag_other_2026-11-27T08-20-52… | P04 | stairs | bag_other | 8/10 | ✅ |
| P04_stairs_front_pocket_2026-11-27T08-18… | P04 | stairs | front_pocket | 8/10 | ✅ |
| P04_stairs_front_pocket_2026-11-27T08-19… | P04 | stairs | front_pocket | 10/10 | ✅ |
| P04_walk_hand_swing_2026-11-25T08-52-22-… | P04 | walk | hand_swing | 4/10 | ❌(stairs) |
| P04_walk_hand_viewing_2026-11-25T08-51-3… | P04 | walk | hand_viewing | 10/10 | ✅ |

## 5. 说明

- 封存测试集 15 段，其中 2 段同时是网页演示段：P02_bike_bag_other_2026-11-25T14-15-56-917Z.csv, P02_walk_front_pocket_2026-11-25T14-03-58-411Z.csv。这些段在 P0/P1/P2 中均未参与训练。
- 训练用手机段 35 段（已排除封存段与演示段）。
