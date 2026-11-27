# 逐被试误差分析

## 1. 逐被试精度（LOSO，每格=该被试做测试折时的正确率）

| 被试 | 1D-CNN | MLP | BiLSTM | CNN+增强 | LogisticRegression | SVM | RandomForest | GradientBoosting |
|---|---|---|---|---|---|---|---|---|
| S1 | 102/140 (73%) | 79/140 (56%) | 112/140 (80%) | 103/140 (74%) | 107/140 (76%) | 107/140 (76%) | 133/140 (95%) | 127/140 (91%) |
| S10 | 80/140 (57%) | 77/140 (55%) | 116/140 (83%) | 82/140 (59%) | 99/140 (71%) | 101/140 (72%) | 113/140 (81%) | 109/140 (78%) |
| S2 | 123/140 (88%) | 72/140 (51%) | 95/140 (68%) | 123/140 (88%) | 99/140 (71%) | 105/140 (75%) | 120/140 (86%) | 124/140 (89%) |
| S3 | 120/140 (86%) | 69/140 (49%) | 130/140 (93%) | 120/140 (86%) | 113/140 (81%) | 116/140 (83%) | 133/140 (95%) | 129/140 (92%) |
| S4 | 120/140 (86%) | 74/140 (53%) | 125/140 (89%) | 20/140 (14%) | 108/140 (77%) | 99/140 (71%) | 112/140 (80%) | 104/140 (74%) |
| S5 | 128/140 (91%) | 71/140 (51%) | 136/140 (97%) | 20/140 (14%) | 99/140 (71%) | 102/140 (73%) | 107/140 (76%) | 105/140 (75%) |
| S6 | 120/140 (86%) | 72/140 (51%) | 138/140 (99%) | 120/140 (86%) | 91/140 (65%) | 95/140 (68%) | 122/140 (87%) | 122/140 (87%) |
| S7 | 118/138 (86%) | 75/138 (54%) | 127/138 (92%) | 118/138 (86%) | 97/138 (70%) | 91/138 (66%) | 109/138 (79%) | 108/138 (78%) |
| S8 | 75/140 (54%) | 62/140 (44%) | 23/140 (16%) | 75/140 (54%) | 99/140 (71%) | 94/140 (67%) | 89/140 (64%) | 81/140 (58%) |
| S9 | 120/140 (86%) | 72/140 (51%) | 113/140 (81%) | 120/140 (86%) | 94/140 (67%) | 102/140 (73%) | 106/140 (76%) | 101/140 (72%) |

## 2. 各模型最好/最差被试

- 1D-CNN: 最好 S5 (91%)，最差 S8 (54%)
- MLP: 最好 S1 (56%)，最差 S8 (44%)
- BiLSTM: 最好 S6 (99%)，最差 S8 (16%)
- CNN+增强: 最好 S2 (88%)，最差 S4 (14%)
- LogisticRegression: 最好 S3 (81%)，最差 S6 (65%)
- SVM: 最好 S3 (83%)，最差 S7 (66%)
- RandomForest: 最好 S1 (95%)，最差 S8 (64%)
- GradientBoosting: 最好 S3 (92%)，最差 S8 (58%)

## 3. 各模型最易混类别对（LOSO 汇总混淆矩阵 top-3）

- 1D-CNN: sit→stand×99, walk→stairs×40, stand→sit×39
- MLP: stairs→walk×192, stand→sit×168, lie→sit×147
- BiLSTM: stairs→jog×48, jog→stairs×39, stairs→bike×26
- CNN+增强: sit→stand×119, walk→stand×40, walk→stairs×40
- LogisticRegression: sit→lie×72, stand→sit×66, stand→lie×66
- SVM: lie→stand×104, sit→stand×90, stand→lie×62
- RandomForest: sit→stand×79, stand→sit×53, sit→lie×30
- GradientBoosting: sit→stand×84, stand→sit×67, lie→stand×38

## 4. 手机真机验证（23 段，真实标签见 data/phone_labels.json）

模型类别: stand, sit, lie, walk, stairs, bike, jog，轴对齐: True

| 文件 | 被试 | 真实 | 窗口 | 正确 | 预测分布 |
|---|---|---|---|---|---|
| P02_bike_bag_other_2026-11-25T14-15-56… | P02 | bike | 10 | 1 | bike×1, stairs×9 |
| P02_bike_front_pocket_2026-11-25T14-09… | P02 | bike | 10 | 1 | bike×1, stairs×9 |
| P02_bike_hand_viewing_2026-11-25T14-10… | P02 | bike | 10 | 0 | lie×1, sit×7, stairs×2 |
| P02_bike_mixed_2026-11-25T14-11-15-515… | P02 | bike | 10 | 8 | bike×8, lie×2 |
| P02_run_hand_swing_2026-11-25T14-22-41… | P02 | jog | 10 | 3 | jog×3, stairs×7 |
| P02_run_hand_viewing_2026-11-25T14-23-… | P02 | jog | 10 | 1 | jog×1, walk×9 |
| P02_stairs_front_pocket_2026-11-25T14-… | P02 | stairs | 10 | 10 | stairs×10 |
| P02_stairs_hand_swing_2026-11-25T14-18… | P02 | stairs | 10 | 10 | stairs×10 |
| P02_static_bag_other_2026-11-25T13-59-… | P02 | static | 10 | 0 | stand×10 |
| P02_walk_front_pocket_2026-11-25T14-03… | P02 | walk | 10 | 0 | stairs×10 |
| P02_walk_hand_viewing_2026-11-25T14-01… | P02 | walk | 10 | 0 | sit×10 |
| P04_bike_bag_other_2026-11-26T01-11-38… | P04 | bike | 10 | 0 | stairs×10 |
| P04_bike_bag_other_2026-11-26T01-12-59… | P04 | bike | 10 | 0 | sit×7, stairs×3 |
| P04_bike_front_pocket_2026-11-25T09-19… | P04 | bike | 10 | 10 | bike×10 |
| P04_bike_front_pocket_2026-11-25T09-21… | P04 | bike | 10 | 2 | bike×2, jog×8 |
| P04_bike_hand_swing_2026-11-25T09-22-1… | P04 | bike | 10 | 0 | sit×1, stairs×3, walk×6 |
| P04_bike_hand_swing_2026-11-25T09-23-0… | P04 | bike | 10 | 0 | walk×10 |
| P04_bike_hand_viewing_2026-11-25T09-17… | P04 | bike | 10 | 0 | sit×9, walk×1 |
| P04_bike_hand_viewing_2026-11-25T09-18… | P04 | bike | 10 | 0 | sit×2, stairs×2, walk×6 |
| P04_bike_hand_viewing_2026-11-26T01-15… | P04 | bike | 10 | 0 | sit×4, walk×6 |
| P04_bike_mixed_2026-11-25T09-23-55-335… | P04 | bike | 10 | 1 | bike×1, jog×2, stairs×6, walk×1 |
| P04_walk_hand_swing_2026-11-25T08-52-2… | P04 | walk | 10 | 0 | jog×10 |
| P04_walk_hand_viewing_2026-11-25T08-51… | P04 | walk | 10 | 0 | stairs×10 |
