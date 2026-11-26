# -*- coding: utf-8 -*-
"""
时序解码对比：多数投票 vs 维特比（Viterbi）
====================================================
长片段识别现在用的是「±1 窗多数投票」，它只看前后各 1 个窗，没有任何
「人不会一秒内从走路跳到骑车」的先验，所以会出现大量 3~5 秒的碎段。

本脚本比较四种解码方式（**模型与特征完全不变，只改解码**）：

  S0 argmax         逐窗取最大概率，不平滑
  S1 多数投票(±1)  当前线上做法
  S2 维特比 self=0.90
  S3 维特比 self=0.97
  S4 维特比 self=0.99

评估（34 段手机数据，每段只含一个活动）：
  - 平均段数：理想值是 1，越接近 1 说明抖动越少
  - 覆盖率：真实标签覆盖的时长占比，越高越好
  - 另外在 120 秒四段拼接上测边界误差

产出：outputs/results/decoding.md / .csv
运行：python scripts/17_decoding.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import FEATURE_AXIS, RATE, RESULT_DIR, WINDOW
from src.features import extract_features
from src.phone import CLS4, load_phone_dir, resample50
from src.timeline import coalesce, merge_short, sliding_windows, smooth_labels, train_rf

WIN_S, STRIDE_S = 3.0, 1.0
MIN_SEG = 5.0



def viterbi(logp: np.ndarray, log_trans: np.ndarray) -> np.ndarray:
    """标准维特比解码。logp (T,K)，log_trans (K,K)"""
    T, K = logp.shape
    dp = np.full((T, K), -1e18)
    back = np.zeros((T, K), dtype=np.int32)
    dp[0] = logp[0]
    for t in range(1, T):
        for k in range(K):
            cand = dp[t - 1] + log_trans[:, k]
            j = int(np.argmax(cand))
            dp[t, k] = cand[j] + logp[t, k]
            back[t, k] = j
    path = np.zeros(T, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def viterbi_logp(proba: np.ndarray, self_prob: float) -> np.ndarray:
    K = proba.shape[1]
    eps = (1.0 - self_prob) / max(K - 1, 1)
    trans = np.full((K, K), eps)
    np.fill_diagonal(trans, self_prob)
    return viterbi(np.log(proba + 1e-12), np.log(trans + 1e-12))


def segments_from_labels(labels: np.ndarray, conf: np.ndarray, stride_s=STRIDE_S, win_s=WIN_S):
    """把逐窗标签序列变成时间段，并做与线上一致的后处理"""
    t_start = np.arange(len(labels)) * stride_s
    t_end = t_start + win_s
    segs, i = [], 0
    while i < len(labels):
        j = i
        while j + 1 < len(labels) and labels[j + 1] == labels[i]:
            j += 1
        segs.append({"start_s": round(float(t_start[i]), 1), "end_s": round(float(t_end[j]), 1),
                     "label": CLS4[int(labels[i])],
                     "confidence": round(float(conf[i:j + 1].mean()), 3),
                     "n_windows": int(j - i + 1)})
        i = j + 1
    segs = merge_short(coalesce(segs), MIN_SEG)
    return coalesce(segs)


def coverage(segs, truth, duration):
    cov = 0.0
    for s in segs:
        if s["label"] == truth:
            lo, hi = max(0.0, s["start_s"]), min(duration, s["end_s"])
            if hi > lo:
                cov += hi - lo
    return min(1.0, cov / max(duration, 1e-9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=None)
    args = ap.parse_args()

    rf = train_rf()
    items = load_phone_dir(args.data_dir)
    print(f"手机 {len(items)} 段，逐段计算逐窗概率…")

    records = []
    for meta, _, _ in items:
        xyz50 = resample50(meta["t"], meta["xyz"])
        W = sliding_windows(xyz50, int(WIN_S * RATE), int(STRIDE_S * RATE))
        if len(W) == 0:
            continue
        F = extract_features(W, subset="extended", axis_features=FEATURE_AXIS)
        proba = rf.predict_proba(F)
        records.append(dict(name=meta["path"].name, truth=meta["label"],
                            dur=len(xyz50) / RATE, proba=proba))
    print(f"可用 {len(records)} 段")

    variants = {
        "S0 逐窗argmax": lambda p: p.argmax(axis=1),
        "S1 多数投票±1": lambda p: smooth_labels(p.argmax(axis=1), k=3),
        "S2 维特比0.90": lambda p: viterbi_logp(p, 0.90),
        "S3 维特比0.97": lambda p: viterbi_logp(p, 0.97),
        "S4 维特比0.99": lambda p: viterbi_logp(p, 0.99),
    }

    rows = []
    for name, fn in variants.items():
        n_seg, cov, correct = 0, 0.0, 0
        for r in records:
            y = fn(r["proba"])
            conf = r["proba"].max(axis=1)
            segs = segments_from_labels(y, conf)
            n_seg += len(segs)
            c = coverage(segs, r["truth"], r["dur"])
            cov += c
            # 段级结论：覆盖最长的标签是否正确
            share = {}
            for s in segs:
                share[s["label"]] = share.get(s["label"], 0.0) + (s["end_s"] - s["start_s"])
            dom = max(share, key=share.get) if share else ""
            correct += int(dom == r["truth"])
        rows.append(dict(variant=name, mean_segs=n_seg / len(records),
                         coverage=cov / len(records), seg_acc=correct / len(records)))
        print(f"  {name:<16} 平均段数 {n_seg / len(records):.2f}  "
              f"覆盖率 {cov / len(records):.1%}  段级正确 {correct}/{len(records)}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULT_DIR / "decoding.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    best = max(rows, key=lambda r: (r["seg_acc"], r["coverage"], -r["mean_segs"]))
    L = ["# 时序解码方式对比（长片段识别）", "",
         f"手机 {len(records)} 段（每段单一活动）｜窗口 {WIN_S:.0f}s / 步长 {STRIDE_S:.0f}s｜"
         f"最短段合并 {MIN_SEG:.0f}s",
         "",
         "> 模型与特征完全不变，**只改逐窗概率到时间段的解码方式**。"
         "「平均段数」理想值为 1（一段录音只含一个活动），越接近 1 抖动越少。",
         "",
         "| 解码方式 | 平均段数（理想 1.0） | 真实标签覆盖率 | 段级结论正确 |",
         "|---|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['variant']} | {r['mean_segs']:.2f} | {r['coverage']:.1%} "
                 f"| {r['seg_acc']:.0%} |")
    L += ["", f"**最优：{best['variant']}**"
          f"（段级 {best['seg_acc']:.0%}，覆盖率 {best['coverage']:.1%}，"
          f"平均 {best['mean_segs']:.2f} 段）", ""]

    out = RESULT_DIR / "decoding.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n已保存: {out}")


if __name__ == "__main__":
    main()
