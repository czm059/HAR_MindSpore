# 模型侧改进实验（部署链路：胸戴 3 秒训练 + 手机 2 秒推理）

手机 52 段｜胸戴 798 窗｜特征 20 维

| 方案 | 整段正确率 | 分类别 |
|---|---:|---|
| A RF300（现状） | 77%（40/52） | bike:13/18 jog:9/11 stairs:9/12 walk:9/11 |
| B RF300+balanced | 73%（38/52） | bike:13/18 jog:9/11 stairs:9/12 walk:7/11 |
| C RF300+自定义权重 | 71%（37/52） | bike:13/18 jog:9/11 stairs:9/12 walk:6/11 |
| F 软投票 RF+SVM+GBDT | 69%（36/52） | bike:13/18 jog:9/11 stairs:7/12 walk:7/11 |
| G 软投票 RF+SVM | 69%（36/52） | bike:13/18 jog:9/11 stairs:6/12 walk:8/11 |
| E GBDT | 63%（33/52） | bike:11/18 jog:9/11 stairs:7/12 walk:6/11 |
| D SVM(rbf) | 60%（31/52） | bike:13/18 jog:4/11 stairs:6/12 walk:8/11 |

**最优：A RF300（现状）（77%）**

