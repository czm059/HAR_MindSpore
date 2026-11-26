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
from sklearn.ensemble import RandomForestClassifier

from config import FEATURE_AXIS, N_JOBS, RATE, WINDOW
from src.dataset import load_raw_windows
from src.features import extract_features
from src.phone import resample50

CLS4 = ["walk", "stairs", "bike", "jog"]


def train_rf(n_estimators: int = 300, seed: int = 42):
    """胸戴 4 类部署集上训练随机森林（26 维模值特征）"""
    names7 = ["stand", "sit", "lie", "walk", "stairs", "bike", "jog"]
    idx4 = [names7.index(c) for c in CLS4]
    X, y, _, _ = load_raw_windows()
    m = np.isin(y, idx4)
    F = extract_features(X[m], subset="extended", axis_features=FEATURE_AXIS)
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


def coalesce(segs):
    """合并相邻且标签相同的时间段（平滑后可能把同一活动切成两段）"""
    out = []
    for s in segs:
        if out and out[-1]["label"] == s["label"]:
            tot = out[-1]["n_windows"] + s["n_windows"]
            out[-1]["confidence"] = round(
                (out[-1]["confidence"] * out[-1]["n_windows"]
                 + s["confidence"] * s["n_windows"]) / tot, 3)
            out[-1]["n_windows"] = tot
            out[-1]["end_s"] = max(out[-1]["end_s"], s["end_s"])
        else:
            out.append(dict(s))
    return out


def merge_short(segs, min_seg: float):
    """过短的段并入置信度更高的邻段（保留邻段的标签，短段被吸收）

    两处易错点：
      1. 删除的必须是「被吸收的短段」，不能删邻段（旧版 pop(min(i,j)) 会误删邻段，
         表现为时间线开头整段消失）；
      2. 合并后的标签必须取**邻段**的标签，而不是短段的——否则一个 3 秒的抖动
         段能把后面 30 秒的段改名（实测出现过「跑步段被 3 秒楼梯抖动改成楼梯」）。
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
                     min_seg: float = 5.0, k: int = 3):
    """
    xyz50: 已重采样到 50Hz 的 (T,3) 原始（未对齐）信号
    返回 dict(duration, segments, per_window, window_s, stride_s)
    """
    stride = int(stride_s * RATE)
    win = int(win_s * RATE)
    W = sliding_windows(xyz50, win, stride)
    if len(W) == 0:
        return dict(duration=round(len(xyz50) / RATE, 1), segments=[], per_window=[],
                    window_s=win_s, stride_s=stride_s)
    F = extract_features(W, subset="extended", axis_features=FEATURE_AXIS)
    proba = rf.predict_proba(F)
    pred = proba.argmax(axis=1)
    conf = proba.max(axis=1)
    lab = smooth_labels(pred, k=k)

    t_start = np.arange(len(lab)) * stride_s
    t_end = t_start + win_s
    segs, i = [], 0
    while i < len(lab):
        j = i
        while j + 1 < len(lab) and lab[j + 1] == lab[i]:
            j += 1
        segs.append({"start_s": round(float(t_start[i]), 1), "end_s": round(float(t_end[j]), 1),
                     "label": CLS4[lab[i]], "confidence": round(float(conf[i:j + 1].mean()), 3),
                     "n_windows": int(j - i + 1)})
        i = j + 1
    # 先合并同标签，再吸收过短段，最后再合并一次（吸收后可能出现新的相邻同标签）
    segs = merge_short(coalesce(segs), min_seg)
    segs = coalesce(segs)
    per_window = [{"t_s": round(float(t), 1), "label": CLS4[int(l)], "conf": round(float(c), 3)}
                  for t, l, c in zip(t_start, lab, conf)]
    return dict(duration=round(float(len(xyz50) / RATE), 1), segments=segs,
                per_window=per_window, window_s=win_s, stride_s=stride_s)


def classify_segment(rf, xyz50: np.ndarray):
    """单段识别：整段窗口多数投票 + 平均置信度（网页「单段」模式用）"""
    W = sliding_windows(xyz50, WINDOW, WINDOW)   # 不重叠，便于整段投票
    if len(W) == 0:
        return dict(label="", confidence=0.0, windows=0, votes={}, per_window=[])
    F = extract_features(W, subset="extended", axis_features=FEATURE_AXIS)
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
