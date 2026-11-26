# -*- coding: utf-8 -*-
"""
长片段活动时间线推理（供 CLI 与网页服务共用）
====================================================
把 09_segment_timeline.py 里的「滑窗 -> 逐窗预测 -> 时序平滑 -> 合并时间段」
抽成纯函数，网页端（app.py）与命令行脚本用同一套实现，保证结果一致。

流程：
  1. 输入任意长度、任意采样率的 (t, xyz) 或已重采样的 50Hz xyz
  2. 滑动窗口：窗口 3 秒 / 步长 1 秒 -> 1 秒时间分辨率
  3. 每窗提取 26 维模值特征（方位不变）-> 随机森林 -> 标签 + 置信度
  4. ±1 窗多数投票平滑
  5. 连续同标签合并为时间段；短于 min_seg 的并入置信度更高的邻段
"""
from pathlib import Path

import numpy as np
from scipy import signal as sp
from sklearn.ensemble import RandomForestClassifier

from config import N_JOBS, RATE, REST_RMS, WINDOW
from src.dataset import load_raw_windows
from src.features import extract_features
from src.phone import resample50

CLS4 = ["walk", "stairs", "bike", "jog"]
REST = "rest"
ALL_LABELS = CLS4 + [REST]


def bandpass_mag(xyz: np.ndarray, lo: float = 0.5, hi: float = 8.0) -> np.ndarray:
    """0.5~8 Hz 带通后的模值序列（方位不变，反映运动强度）"""
    mag = np.linalg.norm(xyz, axis=1)
    b, a = sp.butter(2, [lo / (RATE / 2), hi / (RATE / 2)], btype="band")
    return sp.filtfilt(b, a, mag)


def window_rms(xyz: np.ndarray, win: int, stride: int) -> np.ndarray:
    """逐窗运动强度（带通模值的 RMS），与滑窗一一对应"""
    bp = bandpass_mag(xyz)
    if len(bp) < win:
        return np.zeros(0)
    n = (len(bp) - win) // stride + 1
    idx = np.arange(n)[:, None] * stride + np.arange(win)[None, :]
    return np.sqrt((bp[idx] ** 2).mean(axis=1))


def train_rf(n_estimators: int = 300, seed: int = 42):
    """胸戴 4 类部署集上训练随机森林（26 维模值特征）"""
    names7 = ["stand", "sit", "lie", "walk", "stairs", "bike", "jog"]
    idx4 = [names7.index(c) for c in CLS4]
    X, y, _, _ = load_raw_windows()
    m = np.isin(y, idx4)
    F = extract_features(X[m], subset="extended")
    y4 = np.array([idx4.index(int(v)) for v in y[m]])
    return RandomForestClassifier(n_estimators=n_estimators, random_state=seed,
                                  n_jobs=N_JOBS).fit(F, y4)


def sliding_windows(xyz_t3: np.ndarray, win: int = WINDOW, stride: int = RATE) -> np.ndarray:
    """(T,3) -> (N,3,win) 滑动窗口"""
    if len(xyz_t3) < win:
        return np.zeros((0, 3, win), dtype=np.float32)
    n = (len(xyz_t3) - win) // stride + 1
    idx = np.arange(n)[:, None] * stride + np.arange(win)[None, :]
    return xyz_t3[idx].transpose(0, 2, 1)


def smooth_labels(lab: np.ndarray, k: int = 3) -> np.ndarray:
    """±k//2 窗多数投票（消除边界单窗抖动）"""
    out = lab.copy()
    for i in range(len(lab)):
        lo, hi = max(0, i - k // 2), min(len(lab), i + k // 2 + (k % 2))
        vals, cnts = np.unique(lab[lo:hi], return_counts=True)
        out[i] = vals[int(cnts.argmax())]
    return out


def merge_short(segs, min_seg: float):
    """过短的段并入置信度更高的邻段（保留邻段的标签，短段被吸收）

    两处易错点：
      1. 删除的必须是「被吸收的短段」，不能删邻段（旧版 pop(min(i,j)) 会误删邻段）；
      2. 合并后的标签必须取**邻段**的标签，而不是短段的——否则一个 3 秒的抖动
         段就能把后面 30 秒的段改名（实测出现过「跑步段被 3 秒楼梯抖动改成楼梯」）。
    置信度按窗数加权平均。
    """
    segs = [dict(s) for s in segs]
    while len(segs) > 1:
        durs = [s["end_s"] - s["start_s"] for s in segs]
        i = int(np.argmin(durs))
        if durs[i] >= min_seg:
            break
        prev, nxt = (segs[i - 1] if i > 0 else None), (segs[i + 1] if i + 1 < len(segs) else None)
        j = (i + 1) if prev is None else ((i - 1) if nxt is None else
                                         (i - 1 if prev["confidence"] >= nxt["confidence"] else i + 1))
        keep, drop = segs[j], segs[i]          # keep = 邻段（保留标签），drop = 短段
        tot = keep["n_windows"] + drop["n_windows"]
        keep["confidence"] = round(
            (keep["confidence"] * keep["n_windows"] + drop["confidence"] * drop["n_windows"]) / tot, 3)
        keep["n_windows"] = tot
        keep["start_s"] = min(keep["start_s"], drop["start_s"])
        keep["end_s"] = max(keep["end_s"], drop["end_s"])
        segs.pop(i)
    return segs


def predict_timeline(rf, xyz50: np.ndarray, stride_s: float = 1.0, win_s: float = 3.0,
                     min_seg: float = 5.0, k: int = 3, rest_rms: float = REST_RMS):
    """
    xyz50: 已重采样到 50Hz 的 (T,3) 原始（未对齐）信号
    返回 dict(duration, segments, per_window, window_s, stride_s)

    静止（rest）不交给模型：每窗先算运动强度，低于 rest_rms 直接判静止。
    这样站着不动时不会得到一个自信的错误运动标签（模型没有拒识能力）。
    """
    stride = int(stride_s * RATE)
    win = int(win_s * RATE)
    W = sliding_windows(xyz50, win, stride)
    if len(W) == 0:
        return dict(duration=round(len(xyz50) / RATE, 1), segments=[], per_window=[],
                    window_s=win_s, stride_s=stride_s, rest_rms=rest_rms)
    F = extract_features(W, subset="extended")
    proba = rf.predict_proba(F)
    pred = proba.argmax(axis=1).astype(int)
    conf = proba.max(axis=1)

    # 静止判定：运动强度低于阈值 -> 覆盖模型结论
    wrms = window_rms(xyz50, win, stride)
    still = wrms < rest_rms
    code = pred.copy()
    code[still] = len(CLS4)                      # rest 的编码
    conf = conf.copy()
    conf[still] = np.clip(1.0 - wrms[still] / max(rest_rms, 1e-9), 0.0, 1.0)

    lab = smooth_labels(code, k=k)

    t_start = np.arange(len(lab)) * stride_s
    t_end = t_start + win_s
    segs, i = [], 0
    while i < len(lab):
        j = i
        while j + 1 < len(lab) and lab[j + 1] == lab[i]:
            j += 1
        segs.append({"start_s": round(float(t_start[i]), 1), "end_s": round(float(t_end[j]), 1),
                     "label": ALL_LABELS[int(lab[i])],
                     "confidence": round(float(conf[i:j + 1].mean()), 3),
                     "n_windows": int(j - i + 1)})
        i = j + 1
    segs = merge_short(segs, min_seg)
    per_window = [{"t_s": round(float(t), 1), "label": ALL_LABELS[int(l)], "conf": round(float(c), 3),
                   "rms": round(float(m), 3)}
                  for t, l, c, m in zip(t_start, lab, conf, wrms)]
    return dict(duration=round(float(len(xyz50) / RATE), 1), segments=segs,
                per_window=per_window, window_s=win_s, stride_s=stride_s, rest_rms=rest_rms)


def classify_segment(rf, xyz50: np.ndarray, rest_rms: float = REST_RMS):
    """单段识别：整段窗口多数投票 + 平均置信度；整段强度不足时直接判静止"""
    W = sliding_windows(xyz50, WINDOW, WINDOW)   # 不重叠，便于整段投票
    if len(W) == 0:
        return dict(label="", confidence=0.0, windows=0, votes={}, per_window=[])
    wrms = window_rms(xyz50, WINDOW, WINDOW)
    if len(wrms) and float(np.median(wrms)) < rest_rms:
        return dict(label=REST, confidence=round(float(np.clip(1.0 - np.median(wrms) / rest_rms, 0, 1)), 3),
                    windows=int(len(W)), votes={REST: int(len(W))}, correct_windows=int(len(W)),
                    per_window=[{"label": REST, "conf": 0.0} for _ in range(len(W))],
                    median_rms=round(float(np.median(wrms)), 3))
    F = extract_features(W, subset="extended")
    proba = rf.predict_proba(F)
    pred = proba.argmax(axis=1)
    conf = proba.max(axis=1)
    uniq, cnt = np.unique(pred, return_counts=True)
    best = int(uniq[int(cnt.argmax())])
    votes = {CLS4[int(u)]: int(c) for u, c in zip(uniq, cnt)}
    per_window = [{"label": CLS4[int(p)], "conf": round(float(c), 3)}
                  for p, c in zip(pred, conf)]
    sel = pred == best
    return dict(label=CLS4[best],
                confidence=round(float(conf[sel].mean()), 3),
                windows=int(len(pred)),
                votes=votes,
                correct_windows=int(sel.sum()),
                per_window=per_window)
