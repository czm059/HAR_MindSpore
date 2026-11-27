# -*- coding: utf-8 -*-
"""Global paths and experiment settings shared by the project scripts."""
import os
from pathlib import Path

# ---------- 路径 ----------
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
OUTPUT_DIR = ROOT / "outputs"
FIG_DIR = OUTPUT_DIR / "figures"
RESULT_DIR = OUTPUT_DIR / "results"

# 数据集：UCI mHealth（doi:10.24432/C5TW22）。可用 HAR_DATASET_ZIP 指定任意路径。
_ZIP_CANDIDATES = [
    DATA_DIR / "mhealth-uci.zip",
    ROOT.parent / "a机器学习1122" / "mhealth-uci.zip",
]
_DATASET_ENV = os.environ.get("HAR_DATASET_ZIP")
if _DATASET_ENV:
    _dataset_path = Path(_DATASET_ENV).expanduser()
    DATASET_ZIP = (_dataset_path if _dataset_path.is_absolute() else ROOT / _dataset_path).resolve()
else:
    DATASET_ZIP = next((p for p in _ZIP_CANDIDATES if p.exists()), _ZIP_CANDIDATES[0])

# 手机真机数据目录（P*.csv，每文件单一活动/单一被试）。
# 优先环境变量 HAR_PHONE_DIR，其次仓库上一级的「小组成员的数据采集」，
# 兼容旧交接机的 a机器学习1122 目录。
_PHONE_CANDIDATES = [
    ROOT.parent / "小组成员的数据采集",
    ROOT.parent / "a机器学习1122",
]
_PHONE_ENV = os.environ.get("HAR_PHONE_DIR")
if _PHONE_ENV:
    PHONE_DIR = Path(_PHONE_ENV).expanduser().resolve()
else:
    PHONE_DIR = next((p for p in _PHONE_CANDIDATES if p.is_dir()), _PHONE_CANDIDATES[0])

# 手机 CSV 的 label 列写法与模型类别名的对应关系。
# P02 的 label 列写 run，模型类别集里对应 jog；新数据按同一约定标注即可。
LABEL_ALIAS = {"run": "jog"}


def normalize_label(label: str) -> str:
    """把手机数据里的标签写法统一成模型类别名（run -> jog）。"""
    return LABEL_ALIAS.get(label, label)

# ---------- 信号参数 ----------
RATE = 50                      # 采样率 Hz（胸戴三轴加速度计）
WINDOW_SECONDS = 3             # 窗口长度（秒）
WINDOW = RATE * WINDOW_SECONDS  # 窗口长度（采样点）= 150

# ---------- 活动映射（README 中 L1~L12 的编号即标签码） ----------
ACTIVITY_MAP = {
    0: "rest",        # README 未列 0 号段，推测为休息/过渡段（甲：看波形确认后可改名或剔除）
    1: "stand",       # L1 站立
    2: "sit",         # L2 坐姿放松
    3: "lie",         # L3 平躺
    4: "walk",        # L4 步行
    5: "stairs",      # L5 爬楼梯
    6: "waist_bend",  # L6 弯腰
    7: "arm_elev",    # L7 手臂前抬
    8: "knee_bend",   # L8 屈膝下蹲
    9: "bike",        # L9 骑车
    10: "jog",        # L10 慢跑
    11: "run",        # L11 快跑
    12: "jump",       # L12 前后跳
}

# 当前阶段使用的类别子集（7 类：3 静态 + 4 运动，含 stairs；
# 已验证 10 个被试全部覆盖这 7 类（subject6 楼梯 18 窗），LOSO 可行，共 1398 窗口）
USE_LABELS = {1: "stand", 2: "sit", 3: "lie", 4: "walk", 5: "stairs", 9: "bike", 10: "jog"}

# ---------- 训练默认值 ----------
# 实测（2026-11）：lr=1e-3 全批量下 40 epoch 不够（MLP val acc 仅 0.67），80 epoch 达 0.99+
SEED = 42
EPOCHS = 80
LEARNING_RATE = 1e-3

# ---------- 并行度 ----------
# sklearn/joblib 的 n_jobs。默认 -1（上游行为）；在禁止创建命名管道的受限环境
# （如 DSH 沙箱、部分 CI 容器）里会报 PermissionError [WinError 5]，
# 此时用环境变量 HAR_N_JOBS=1 关闭并行即可，不影响结果的可复现性。
N_JOBS = int(os.environ.get("HAR_N_JOBS", "-1"))

# ---------- 特征配置 ----------
# 逐轴 std/ZCR 这 6 维对传感器朝向敏感；手机揣口袋朝向随机，实测去掉后
# 跨设备整段准确率 59% -> 62%（scripts/14_feature_ablation.py），胸戴本域不受影响。
# 置 True 可回到 26 维（含逐轴特征）的上游配置。
FEATURE_AXIS = False
FEATURE_DIM = 26 if FEATURE_AXIS else 20

# ---------- 部署推理的窗口参数 ----------
# 训练窗口固定 3 秒（FEATURE 依据）；但推理用 2 秒窗 / 0.5 秒步长实测更好：
# 段级正确 67%->73%、单活动录音的平均段数 2.08->1.63、演示边界误差 4.0->2.8 秒。
# 见 scripts/19_decode_grid.py 与 21_window_match.py 的对照结果。
INFER_WINDOW_S = 2.0
INFER_STRIDE_S = 0.5
# 短录音（< 该秒数）按「单段识别」处理：只给一个结论，不做分段
SINGLE_MODE_MAX_S = 60.0
# 置信度低于该值的判定标记为「低置信」：不改变标签，但提示人工复核
LOW_CONF_THRESHOLD = 0.55

# ---------- 输出目录 ----------
for _d in (OUTPUT_DIR, FIG_DIR, RESULT_DIR):
    _d.mkdir(parents=True, exist_ok=True)
