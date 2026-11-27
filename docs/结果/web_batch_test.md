# 网页端批量测试结果（组员手机数据）

服务：`http://127.0.0.1:8000`｜数据：`C:\Users\崔紫萌\Desktop\机器学习小组作业\小组成员的数据采集`｜共 54 段

> 每段都走完整链路：重采样 50Hz → 3 秒窗/1 秒步 → 26 维特征 → RF → 静止强度规则 → 平滑 → 合并短段。

## 1. 总体

| 指标 | 结果 |
|---|---:|
| 运动段：单段结论正确 | 40/52 (77%) |
| 运动段：时间线主导标签正确 | 40/52 (77%) |
| 运动段：真实标签的时间覆盖率 | 平均 77%（中位 100%） |
| 类外段（静止）：模型会误判为某个运动，不参与准确率 | 2 段 |

## 2. 按活动类别

| 类别 | 段数 | 单段正确 | 时间线主导正确 | 覆盖率均值 |
|---|---:|---:|---:|---:|
| walk | 11 | 9/11 (82%) | 9/11 (82%) | 82% |
| stairs | 12 | 9/12 (75%) | 9/12 (75%) | 75% |
| bike | 18 | 13/18 (72%) | 13/18 (72%) | 72% |
| jog | 11 | 9/11 (82%) | 9/11 (82%) | 82% |

## 3. 按佩戴位置

| 位置 | 段数 | 单段正确 | 覆盖率均值 | 中位 RMS |
|---|---:|---:|---:|---:|
| bag_other | 9 | 8/9 (89%) | 89% | 1.78 |
| front_pocket | 19 | 17/19 (89%) | 89% | 2.44 |
| hand_swing | 10 | 6/10 (60%) | 60% | 3.97 |
| hand_viewing | 11 | 8/11 (73%) | 73% | 1.38 |
| mixed | 3 | 1/3 (33%) | 33% | 1.90 |

## 4. 按被试

| 被试 | 段数 | 单段正确 | 时间线主导正确 |
|---|---:|---:|---:|
| P01 | 16 | 14/16 (88%) | 14/16 (88%) |
| P02 | 12 | 7/12 (58%) | 7/12 (58%) |
| P03 | 6 | 6/6 (100%) | 6/6 (100%) |
| P04 | 18 | 13/18 (72%) | 13/18 (72%) |

## 5. 逐段明细

| 文件 | 被试 | 真实 | 位置 | RMS | 单段结论 | 时间线 | 覆盖率 |
|---|---|---|---|---:|---|---|---:|
| P01_bike_bag_other_2026-11-25T05-45-17-746… | P01 | bike | bag_other | 0.54 | ✅ | 0-30s bike(0.79) | 100% |
| P01_bike_front_pocket_2026-11-25T08-59-57-… | P01 | bike | front_pocket | 0.37 | ✅ | 0-30s bike(0.85) | 100% |
| P01_bike_hand_swing_2026-11-25T09-00-47-68… | P01 | bike | hand_swing | 1.84 | ✅ | 0-30s bike(0.56) | 100% |
| P01_bike_hand_viewing_2026-11-25T05-44-07-… | P01 | bike | hand_viewing | 0.62 | ✅ | 0-30s bike(0.75) | 100% |
| P02_bike_bag_other_2026-11-25T14-15-56-917… | P02 | bike | bag_other | 0.55 | ✅ | 0-30s bike(0.84) | 100% |
| P02_bike_front_pocket_2026-11-25T14-09-13-… | P02 | bike | front_pocket | 1.87 | ✅ | 0-30s bike(0.46) | 100% |
| P02_bike_hand_viewing_2026-11-25T14-10-12-… | P02 | bike | hand_viewing | 0.68 | ✅ | 0-30s bike(0.44) | 100% |
| P02_bike_mixed_2026-11-25T14-11-15-515Z.cs… | P02 | bike | mixed | 1.90 | ❌(walk) | 0-30s walk(0.46) | 0% |
| P04_bike_bag_other_2026-11-26T01-11-38-773… | P04 | bike | bag_other | 0.84 | ✅ | 0-30s bike(0.67) | 100% |
| P04_bike_bag_other_2026-11-26T01-12-59-704… | P04 | bike | bag_other | 0.76 | ✅ | 0-30s bike(0.49) | 100% |
| P04_bike_front_pocket_2026-11-25T09-19-34-… | P04 | bike | front_pocket | 0.85 | ✅ | 0-30s bike(0.42) | 100% |
| P04_bike_front_pocket_2026-11-25T09-21-08-… | P04 | bike | front_pocket | 0.71 | ❌(stairs) | 0-30s stairs(0.66) | 0% |
| P04_bike_hand_swing_2026-11-25T09-22-14-44… | P04 | bike | hand_swing | 1.51 | ❌(stairs) | 0-30s stairs(0.75) | 0% |
| P04_bike_hand_swing_2026-11-25T09-23-00-11… | P04 | bike | hand_swing | 1.16 | ❌(stairs) | 0-30s stairs(0.63) | 0% |
| P04_bike_hand_viewing_2026-11-25T09-17-43-… | P04 | bike | hand_viewing | 0.91 | ✅ | 0-30s bike(0.66) | 100% |
| P04_bike_hand_viewing_2026-11-25T09-18-31-… | P04 | bike | hand_viewing | 1.38 | ✅ | 0-30s bike(0.75) | 100% |
| P04_bike_hand_viewing_2026-11-26T01-15-28-… | P04 | bike | hand_viewing | 1.11 | ✅ | 0-30s bike(0.42) | 100% |
| P04_bike_mixed_2026-11-25T09-23-55-335Z.cs… | P04 | bike | mixed | 1.66 | ❌(stairs) | 0-30s stairs(0.61) | 0% |
| P01_run_bag_other_2026-11-27T08-15-43-052Z… | P01 | jog | bag_other | 5.41 | ✅ | 0-30s jog(0.74) | 100% |
| P01_run_hand_swing_2026-11-25T09-41-41-752… | P01 | jog | hand_swing | 7.41 | ✅ | 0-30s jog(0.71) | 100% |
| P01_run_hand_viewing_2026-11-25T09-42-26-8… | P01 | jog | hand_viewing | 2.45 | ❌(walk) | 0-30s walk(0.57) | 0% |
| P02_run_front_pocket_2026-11-27T10-23-28-7… | P02 | jog | front_pocket | 12.16 | ✅ | 0-30s jog(0.85) | 100% |
| P02_run_hand_swing_2026-11-25T14-22-41-358… | P02 | jog | hand_swing | 9.55 | ✅ | 0-30s jog(0.73) | 100% |
| P02_run_hand_viewing_2026-11-25T14-23-34-2… | P02 | jog | hand_viewing | 2.71 | ❌(walk) | 0-30s walk(0.46) | 0% |
| P03_run_front_pocket_2026-11-27T02-56-37-3… | P03 | jog | front_pocket | 7.46 | ✅ | 0-30s jog(0.86) | 100% |
| P03_run_front_pocket_2026-11-27T02-57-34-3… | P03 | jog | front_pocket | 7.10 | ✅ | 0-30s jog(0.86) | 100% |
| P04_run_front_pocket_2026-11-27T04-35-54-2… | P04 | jog | front_pocket | 7.89 | ✅ | 0-30s jog(0.81) | 100% |
| P04_run_hand_swing_2026-11-27T04-41-18-770… | P04 | jog | hand_swing | 10.55 | ✅ | 0-30s jog(0.77) | 100% |
| P04_run_hand_swing_2026-11-27T04-42-06-076… | P04 | jog | hand_swing | 10.90 | ✅ | 0-30s jog(0.76) | 100% |
| P01_stairs_bag_other_2026-11-27T08-07-37-5… | P01 | stairs | bag_other | 1.78 | ✅ | 0-30s stairs(0.66) | 100% |
| P01_stairs_front_pocket_2026-11-25T08-46-4… | P01 | stairs | front_pocket | 4.31 | ✅ | 0-30s stairs(0.33) | 100% |
| P01_stairs_front_pocket_2026-11-27T05-28-0… | P01 | stairs | front_pocket | 3.61 | ❌(walk) | 0-30s walk(0.41) | 0% |
| P01_stairs_hand_viewing_2026-11-25T05-50-4… | P01 | stairs | hand_viewing | 2.58 | ✅ | 0-30s stairs(0.57) | 100% |
| P02_stairs_bag_other_2026-11-27T11-03-10-3… | P02 | stairs | bag_other | 2.29 | ❌(walk) | 0-30s walk(0.72) | 0% |
| P02_stairs_front_pocket_2026-11-25T14-19-4… | P02 | stairs | front_pocket | 2.84 | ✅ | 0-30s stairs(0.50) | 100% |
| P02_stairs_hand_swing_2026-11-25T14-18-28-… | P02 | stairs | hand_swing | 3.86 | ❌(walk) | 0-30s walk(0.46) | 0% |
| P03_stairs_front_pocket_2026-11-27T03-00-1… | P03 | stairs | front_pocket | 2.44 | ✅ | 0-30s stairs(0.54) | 100% |
| P03_stairs_front_pocket_2026-11-27T03-01-5… | P03 | stairs | front_pocket | 2.40 | ✅ | 0-30s stairs(0.41) | 100% |
| P04_stairs_bag_other_2026-11-27T08-20-52-1… | P04 | stairs | bag_other | 3.53 | ✅ | 0-30s stairs(0.61) | 100% |
| P04_stairs_front_pocket_2026-11-27T08-18-2… | P04 | stairs | front_pocket | 1.67 | ✅ | 0-30s stairs(0.68) | 100% |
| P04_stairs_front_pocket_2026-11-27T08-19-3… | P04 | stairs | front_pocket | 2.46 | ✅ | 0-30s stairs(0.68) | 100% |
| P01_static_hand_viewing_2026-11-25T07-59-3… | P01 | static | hand_viewing | 0.06 | ❌(bike) | 0-30s bike(0.86) | 0% |
| P02_static_bag_other_2026-11-25T13-59-54-4… | P02 | static | bag_other | 0.00 | ❌(stairs) | 0-30s stairs(0.71) | 0% |
| P01_walk_bag_other_2026-11-27T05-29-21-456… | P01 | walk | bag_other | 2.64 | ✅ | 0-30s walk(0.79) | 100% |
| P01_walk_front_pocket_2026-11-25T05-42-05-… | P01 | walk | front_pocket | 2.94 | ✅ | 0-30s walk(0.61) | 100% |
| P01_walk_hand_swing_2026-11-25T05-36-53-33… | P01 | walk | hand_swing | 4.09 | ✅ | 0-30s walk(0.37) | 100% |
| P01_walk_hand_viewing_2026-11-25T05-38-38-… | P01 | walk | hand_viewing | 2.28 | ✅ | 0-30s walk(0.54) | 100% |
| P01_walk_mixed_2026-11-25T05-52-16-957Z.cs… | P01 | walk | mixed | 4.36 | ✅ | 0-30s walk(0.39) | 100% |
| P02_walk_front_pocket_2026-11-25T14-03-58-… | P02 | walk | front_pocket | 1.78 | ✅ | 0-30s walk(0.77) | 100% |
| P02_walk_hand_viewing_2026-11-25T14-01-42-… | P02 | walk | hand_viewing | 1.01 | ❌(stairs) | 0-30s stairs(0.72) | 0% |
| P03_walk_front_pocket_2026-11-27T02-53-59-… | P03 | walk | front_pocket | 2.06 | ✅ | 0-30s walk(0.42) | 100% |
| P03_walk_front_pocket_2026-11-27T02-55-05-… | P03 | walk | front_pocket | 2.17 | ✅ | 0-30s walk(0.47) | 100% |
| P04_walk_hand_swing_2026-11-25T08-52-22-80… | P04 | walk | hand_swing | 2.41 | ❌(stairs) | 0-30s stairs(0.61) | 0% |
| P04_walk_hand_viewing_2026-11-25T08-51-33-… | P04 | walk | hand_viewing | 2.14 | ✅ | 0-30s walk(0.69) | 100% |

## 6. 失败清单（按 RMS 从低到高：强度不足多半是物理原因）

| 文件 | 真实 | 位置 | RMS | 被判成 |
|---|---|---|---:|---|
| P02_static_bag_other_2026-11-25T13-59-54-4… | static | bag_other | 0.00 | stairs |
| P01_static_hand_viewing_2026-11-25T07-59-3… | static | hand_viewing | 0.06 | bike |
| P04_bike_front_pocket_2026-11-25T09-21-08-… | bike | front_pocket | 0.71 | stairs |
| P02_walk_hand_viewing_2026-11-25T14-01-42-… | walk | hand_viewing | 1.01 | stairs |
| P04_bike_hand_swing_2026-11-25T09-23-00-11… | bike | hand_swing | 1.16 | stairs |
| P04_bike_hand_swing_2026-11-25T09-22-14-44… | bike | hand_swing | 1.51 | stairs |
| P04_bike_mixed_2026-11-25T09-23-55-335Z.cs… | bike | mixed | 1.66 | stairs |
| P02_bike_mixed_2026-11-25T14-11-15-515Z.cs… | bike | mixed | 1.90 | walk |
| P02_stairs_bag_other_2026-11-27T11-03-10-3… | stairs | bag_other | 2.29 | walk |
| P04_walk_hand_swing_2026-11-25T08-52-22-80… | walk | hand_swing | 2.41 | stairs |
| P01_run_hand_viewing_2026-11-25T09-42-26-8… | jog | hand_viewing | 2.45 | walk |
| P02_run_hand_viewing_2026-11-25T14-23-34-2… | jog | hand_viewing | 2.71 | walk |
| P01_stairs_front_pocket_2026-11-27T05-28-0… | stairs | front_pocket | 3.61 | walk |
| P02_stairs_hand_swing_2026-11-25T14-18-28-… | stairs | hand_swing | 3.86 | walk |

