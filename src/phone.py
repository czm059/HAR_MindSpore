# -*- coding: utf-8 -*-
"""
手机真机数据的共用处理链
====================================================
05 / 06 / 09 / 10 / 12 都需要「读手机 CSV -> 重采样 50Hz -> 重力轴对齐 ->
切 3 秒窗」这套动作，统一放在这里，避免各脚本各写一份。

约定（与训练数据保持一致）：
  - 手机原始采样率约 60 Hz，统一重采样到 50 Hz（np.interp）
  - 重力轴对齐：把 |直流| 最大的轴换到 x 并翻成负值（胸戴约定 x 均值 ≈ -9.8）
  - 不重叠 3 秒窗（150 采样点）
  - 特征提取用**未对齐**的原始数据：模值特征本身方位不变
"""
import csv
from pathlib import Path

import numpy as np
from scipy import signal as sp

from config import PHONE_DIR, RATE, WINDOW, normalize_label

CLS4 = ["walk", "stairs", "bike", "jog"]
OUT_OF_SET = {"static"}      # 类外活动（静态交给 GPS 判定）


def read_phone(path):
    """读手机 CSV -> dict(t, xyz, label, participant, position)"""
    path = Path(path)
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"空文件: {path.name}")
    t = np.array([float(r["time_s"]) for r in rows])
    xyz = np.array([[float(r["ax_m_s2"]), float(r["ay_m_s2"]), float(r["az_m_s2"])]
                    for r in rows])
    labels = sorted({(r.get("label") or "").strip() for r in rows})
    parts = sorted({(r.get("participant") or "").strip() for r in rows})
    return dict(
        path=path,
        t=t,
        xyz=xyz,
        label=normalize_label(labels[0] if labels else ""),
        raw_label=labels[0] if labels else "",
        participant=parts[0] if parts else "",
        position=(rows[0].get("position") or "").strip(),
    )


def resample50(t, xyz):
    """任意采样率 -> 50 Hz"""
    t_new = np.arange(0.0, t[-1] + 1e-9, 1.0 / RATE)
    return np.stack([np.interp(t_new, t, xyz[:, c]) for c in range(3)], axis=1).astype(np.float32)


def align_axes(xyz):
    """重力轴对齐到 x 并翻负号（胸戴约定）"""
    dc = xyz.mean(axis=0)
    g = int(np.argmax(np.abs(dc)))
    order = [g] + [i for i in range(3) if i != g]
    aligned = xyz[:, order].copy()
    if aligned[:, 0].mean() > 0:
        aligned[:, 0] = -aligned[:, 0]
    return aligned


def split_windows(xyz_t3):
    """(T,3) -> (N,3,WINDOW)，不足一窗返回空数组"""
    n = len(xyz_t3) // WINDOW
    if n == 0:
        return np.zeros((0, 3, WINDOW), dtype=np.float32)
    return np.stack([xyz_t3[i * WINDOW:(i + 1) * WINDOW] for i in range(n)]).transpose(0, 2, 1)


def hp_rms(xyz_t3):
    """0.5~8 Hz 带通模值 RMS（m/s²），运动强度，方位不变"""
    mag = np.linalg.norm(xyz_t3, axis=1)
    b, a = sp.butter(2, [0.5 / (RATE / 2), 8.0 / (RATE / 2)], btype="band")
    return float(np.sqrt(np.mean(sp.filtfilt(b, a, mag) ** 2)))


def load_phone_dir(data_dir=None, include_out_of_set=False):
    """
    扫描目录下 P*.csv，返回 [(meta_dict, windows_raw, windows_aligned), ...]
    windows_raw 用于提特征（方位不变），windows_aligned 用于喂 CNN。
    类外活动（static）默认跳过。
    """
    data_dir = Path(data_dir) if data_dir else Path(PHONE_DIR)
    out = []
    for path in sorted(data_dir.glob("P*.csv")):
        meta = read_phone(path)
        if not include_out_of_set and meta["label"] in OUT_OF_SET:
            continue
        if meta["label"] not in CLS4:
            continue
        xyz50 = resample50(meta["t"], meta["xyz"])
        out.append((meta, split_windows(xyz50), split_windows(align_axes(xyz50))))
    return out


def load_phone_dir_windows(data_dir=None, win_s=2.0, stride_s=0.5):
    """按指定窗口/步长切手机数据（用于与部署链路一致的特征提取）

    返回 [(meta, windows_raw, windows_aligned), ...]，窗口形状 (N,3,win)
    """
    data_dir = Path(data_dir) if data_dir else Path(PHONE_DIR)
    win, stride = int(win_s * RATE), int(stride_s * RATE)
    out = []
    for path in sorted(data_dir.glob("P*.csv")):
        meta = read_phone(path)
        if meta["label"] in OUT_OF_SET or meta["label"] not in CLS4:
            continue
        xyz50 = resample50(meta["t"], meta["xyz"])
        aligned = align_axes(xyz50)

        def cut(sig):
            n = (len(sig) - win) // stride + 1
            if n <= 0:
                return np.zeros((0, 3, win), dtype=np.float32)
            idx = np.arange(n)[:, None] * stride + np.arange(win)[None, :]
            return sig[idx].transpose(0, 2, 1)

        out.append((meta, cut(xyz50), cut(aligned)))
    return out