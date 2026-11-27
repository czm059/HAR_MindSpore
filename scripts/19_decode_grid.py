# -*- coding: utf-8 -*-
"""
解码策略 / 窗口参数 网格搜索
====================================================
目标：解决「单活动录音被切成多段」同时不牺牲覆盖率。

维度：
  窗口/步长 (win_s, stride_s)：(2,0.5) / (3,1) / (4,1)
  解码方式：
    argmax          逐窗取最大
    vote3           ±1 窗多数投票（线上现状）
    sticky_0.10     迟滞：新标签概率需超过当前标签 0.10 才切换
    sticky_0.20
    sticky_0.30
    viterbi_0.99    时序解码

指标（52 段单活动录音 + 120 秒四活动演示）：
  平均段数（理想 1.0）、段级正确率、真实标签覆盖率、演示边界误差

产出：outputs/results/decode_grid.md / .csv
运行：python scripts/19_decode_grid.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import FEATURE_AXIS, RATE, RESULT_DIR
from src.features import extract_features
from src.phone import CLS4, load_phone_dir, resample50
from src.timeline import coalesce, merge_short, smooth_labels, train_rf

MIN_SEG = 5.0
DEMO = [
    "P02_walk_front_pocket_2026-11-25T14-03-58-411Z.csv",
    "P02_stairs_front_pocket_2026-11-25T14-19-43-718Z.csv",
    "P02_bike_bag_other_2026-11-25T14-15-56-917Z.csv",
    "P02_run_front_pocket_2026-11-27T10-23-28-740Z.csv",
]
DEMO_TRUTH = [30.0, 60.0, 90.0]
WINDOWS = [(2.0, 0.5), (3.0, 1.0), (4.0, 1.0)]
DECODERS = ["argmax", "vote3", "sticky_0.10", "sticky_0.20", "sticky_0.30", "viterbi_0.99"]


def windows_of(xyz, win_s, stride_s):
    win, stride = int(win_s * RATE), int(stride_s * RATE)
    n = (len(xyz) - win) // stride + 1
    if n <= 0:
        return np.zeros((0, 3, win), dtype=np.float32)
    idx = np.arange(n)[:, None] * stride + np.arange(win)[None, :]
    return xyz[idx].transpose(0, 2, 1)


def sticky(proba, margin):
    """迟滞解码：只有别的标签概率超过当前标签 margin 时才切换"""
    path = np.zeros(len(proba), dtype=int)
    cur = int(proba[0].argmax())
    for t in range(len(proba)):
        best = int(proba[t].argmax())
        if best != cur and proba[t, best] > proba[t, cur] + margin:
            cur = best
        path[t] = cur
    return path


def viterbi(proba, self_prob):
    K = proba.shape[1]
    eps = (1 - self_prob) / (K - 1)
    trans = np.full((K, K), eps)
    np.fill_diagonal(trans, self_prob)
    logp, logt = np.log(proba + 1e-12), np.log(trans + 1e-12)
    T = len(logp)
    dp = np.full((T, K), -1e18)
    back = np.zeros((T, K), dtype=np.int32)
    dp[0] = logp[0]
    for t in range(1, T):
        for k in range(K):
            cand = dp[t - 1] + logt[:, k]
            j = int(np.argmax(cand))
            dp[t, k] = cand[j] + logp[t, k]
            back[t, k] = j
    path = np.zeros(T, dtype=np.int32)
    path[-1] = int(np.argmax(dp[-1]))
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return path


def decode(proba, name, k=3):
    if name == "argmax":
        return proba.argmax(axis=1)
    if name == "vote3":
        return smooth_labels(proba.argmax(axis=1), k=k)
    if name.startswith("sticky_"):
        return sticky(proba, margin=float(name.split("_")[1]))
    if name.startswith("viterbi_"):
        return viterbi(proba, self_prob=float(name.split("_")[1]))
    raise ValueError(name)


def to_segments(labels, proba, stride_s, win_s):
    conf = proba.max(axis=1)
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
    return coalesce(merge_short(coalesce(segs), MIN_SEG))


def coverage(segs, truth, dur):
    cov = 0.0
    for s in segs:
        if s["label"] == truth:
            lo, hi = max(0.0, s["start_s"]), min(dur, s["end_s"])
            cov += max(0.0, hi - lo)
    return min(1.0, cov / max(dur, 1e-9))


def main():
    ap = argparse.ArgumentParser()
    args = ap.parse_args()

    rf = train_rf()
    items = {m["path"].name: m for m, _, _ in load_phone_dir()}
    print(f"手机 {len(items)} 段；窗口配置 {WINDOWS}；解码 {DECODERS}")

    # 预处理：每个窗口配置下，算好所有样本的 proba
    cache = {}
    for win_s, stride_s in WINDOWS:
        recs = []
        for name, m in items.items():
            xyz = resample50(m["t"], m["xyz"])
            W = windows_of(xyz, win_s, stride_s)
            if len(W) == 0:
                continue
            proba = rf.predict_proba(extract_features(W, subset="extended",
                                                      axis_features=FEATURE_AXIS))
            recs.append(dict(name=name, truth=m["label"], dur=len(xyz) / RATE, proba=proba))
        demo_parts = [resample50(items[n]["t"], items[n]["xyz"]) for n in DEMO if n in items]
        demo_xyz = np.concatenate(demo_parts)
        Wd = windows_of(demo_xyz, win_s, stride_s)
        demo_proba = rf.predict_proba(extract_features(Wd, subset="extended",
                                                      axis_features=FEATURE_AXIS))
        cache[(win_s, stride_s)] = (recs, demo_proba)
        print(f"  已缓存 ({win_s}s/{stride_s}s)：{len(recs)} 段 + 演示")

    rows = []
    for (win_s, stride_s), (recs, demo_proba) in cache.items():
        for dec in DECODERS:
            n_seg = ok = 0
            cov = 0.0
            for r in recs:
                labels = decode(r["proba"], dec)
                segs = to_segments(labels, r["proba"], stride_s, win_s)
                n_seg += len(segs)
                cov += coverage(segs, r["truth"], r["dur"])
                share = {}
                for s in segs:
                    share[s["label"]] = share.get(s["label"], 0.0) + (s["end_s"] - s["start_s"])
                dom = max(share, key=share.get) if share else ""
                ok += int(dom == r["truth"])
            dl = decode(demo_proba, dec)
            dsegs = to_segments(dl, demo_proba, stride_s, win_s)
            bounds = [s["end_s"] for s in dsegs[:-1]]
            errs = [round(b - t, 1) for b, t in zip(bounds, DEMO_TRUTH)]
            mae = float(np.mean(np.abs(errs))) if len(errs) == len(DEMO_TRUTH) else float("nan")
            rows.append(dict(win_s=win_s, stride_s=stride_s, decoder=dec,
                             mean_segs=n_seg / len(recs), seg_acc=ok / len(recs),
                             coverage=cov / len(recs), demo_segs=len(dsegs),
                             demo_err=errs, demo_mae=mae))
            print(f"  win={win_s} stride={stride_s} {dec:<12} "
                  f"段数 {n_seg/len(recs):.2f} 段级 {ok/len(recs):.0%} "
                  f"覆盖 {cov/len(recs):.0%} 演示 {len(dsegs)}段 MAE {mae:.1f}s")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULT_DIR / "decode_grid.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            r = dict(r)
            r["demo_err"] = "|".join(str(x) for x in r["demo_err"])
            w.writerow(r)

    # 综合评分：段级正确为主，其次覆盖率，再次段数接近 1
    best = max(rows, key=lambda r: (round(r["seg_acc"], 2), round(r["coverage"], 2),
                                    -abs(r["mean_segs"] - 1)))
    L = ["# 解码策略 / 窗口参数 网格", "",
         f"52 段单活动手机录音 + 120 秒四活动演示｜最短段合并 {MIN_SEG:.0f}s",
         "",
         "> 「平均段数」越接近 1 越好（单活动录音不该被切碎）；"
         "「段级」「覆盖」越高越好；「演示 MAE」是四段拼接的边界平均误差。",
         "",
         "| 窗口 | 步长 | 解码 | 平均段数 | 段级正确 | 覆盖率 | 演示段数 | 边界 MAE |",
         "|---:|---:|---|---:|---:|---:|---:|---:|"]
    for r in sorted(rows, key=lambda r: (-r["seg_acc"], r["mean_segs"])):
        L.append(f"| {r['win_s']:.0f}s | {r['stride_s']:.1f}s | {r['decoder']} "
                 f"| {r['mean_segs']:.2f} | {r['seg_acc']:.0%} | {r['coverage']:.0%} "
                 f"| {r['demo_segs']} | {r['demo_mae']:.1f}s |")
    L += ["", f"**综合最优**：win={best['win_s']:.0f}s / stride={best['stride_s']:.1f}s / "
              f"{best['decoder']}（段级 {best['seg_acc']:.0%}、覆盖 {best['coverage']:.0%}、"
              f"平均 {best['mean_segs']:.2f} 段、演示 MAE {best['demo_mae']:.1f}s）", ""]
    out = RESULT_DIR / "decode_grid.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n综合最优: win={best['win_s']:.0f}s stride={best['stride_s']:.1f}s "
          f"{best['decoder']} 段级 {best['seg_acc']:.0%} 段数 {best['mean_segs']:.2f}")
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
