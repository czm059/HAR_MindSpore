# -*- coding: utf-8 -*-
"""
训练窗口长度 × 推理窗口长度 的匹配实验
====================================================
动机：网格搜索发现「2 秒窗 + 0.5 秒步长」的推理效果明显好于原来的 3 秒窗，
但当时模型是在 3 秒胸戴窗上训练的——训练/推理窗口不一致。
本脚本比较「训练窗口 = 推理窗口」与「不一致」两种情况，决定最终配置。

评估：52 段单活动手机录音（段级正确率、平均段数、覆盖率）+ 120 秒演示边界误差。
"""
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import FEATURE_AXIS, N_JOBS, RATE, RESULT_DIR, SEED
from src.dataset import load_raw_windows
from src.features import extract_features
from src.phone import CLS4, load_phone_dir, resample50
from src.timeline import coalesce, merge_short, smooth_labels

MIN_SEG = 5.0
DEMO = [
    "P02_walk_front_pocket_2026-11-25T14-03-58-411Z.csv",
    "P02_stairs_front_pocket_2026-11-25T14-19-43-718Z.csv",
    "P02_bike_bag_other_2026-11-25T14-15-56-917Z.csv",
    "P02_run_front_pocket_2026-11-27T10-23-28-740Z.csv",
]
DEMO_TRUTH = [30.0, 60.0, 90.0]


def windows_of(xyz, win_s, stride_s):
    win, stride = int(win_s * RATE), int(stride_s * RATE)
    n = (len(xyz) - win) // stride + 1
    if n <= 0:
        return np.zeros((0, 3, win), dtype=np.float32)
    idx = np.arange(n)[:, None] * stride + np.arange(win)[None, :]
    return xyz[idx].transpose(0, 2, 1)


def segments(labels, proba, stride_s, win_s):
    conf = proba.max(axis=1)
    t0 = np.arange(len(labels)) * stride_s
    t1 = t0 + win_s
    segs, i = [], 0
    while i < len(labels):
        j = i
        while j + 1 < len(labels) and labels[j + 1] == labels[i]:
            j += 1
        segs.append({"start_s": round(float(t0[i]), 1), "end_s": round(float(t1[j]), 1),
                     "label": CLS4[int(labels[i])],
                     "confidence": round(float(conf[i:j + 1].mean()), 3),
                     "n_windows": int(j - i + 1)})
        i = j + 1
    return coalesce(merge_short(coalesce(segs), MIN_SEG))


def coverage(segs, truth, dur):
    return min(1.0, sum(max(0.0, min(dur, s["end_s"]) - max(0.0, s["start_s"]))
                        for s in segs if s["label"] == truth) / max(dur, 1e-9))


def main():
    items = {m["path"].name: m for m, _, _ in load_phone_dir()}
    # 手机逐窗特征（按推理窗口缓存）
    phone_cache = {}
    for win_s, stride_s in [(2.0, 0.5), (3.0, 1.0)]:
        recs = []
        for name, m in items.items():
            xyz = resample50(m["t"], m["xyz"])
            W = windows_of(xyz, win_s, stride_s)
            recs.append(dict(name=name, truth=m["label"], dur=len(xyz) / RATE,
                             F=extract_features(W, subset="extended", axis_features=FEATURE_AXIS)))
        demo_xyz = np.concatenate([resample50(items[n]["t"], items[n]["xyz"]) for n in DEMO])
        Wd = windows_of(demo_xyz, win_s, stride_s)
        Fd = extract_features(Wd, subset="extended", axis_features=FEATURE_AXIS)
        phone_cache[(win_s, stride_s)] = (recs, Fd, demo_xyz)
        print(f"手机特征缓存完成 ({win_s}s/{stride_s}s)")

    rows = []
    for train_win in (2, 3):
        Xc, yc, _, names = load_raw_windows(window=train_win * RATE)
        idx4 = [names.index(c) for c in CLS4]
        m4 = np.isin(yc, idx4)
        Fc = extract_features(Xc[m4], subset="extended", axis_features=FEATURE_AXIS)
        y4 = np.array([idx4.index(int(v)) for v in yc[m4]])
        rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=N_JOBS).fit(Fc, y4)
        print(f"\n训练窗口 {train_win}s：胸戴 {int(m4.sum())} 窗，特征 {Fc.shape[1]} 维")

        for (win_s, stride_s), (recs, Fd, demo_xyz) in phone_cache.items():
            n_seg = ok = 0
            cov = 0.0
            for r in recs:
                proba = rf.predict_proba(r["F"])
                lab = smooth_labels(proba.argmax(axis=1), k=3)
                segs = segments(lab, proba, stride_s, win_s)
                n_seg += len(segs)
                cov += coverage(segs, r["truth"], r["dur"])
                share = {}
                for s in segs:
                    share[s["label"]] = share.get(s["label"], 0.0) + (s["end_s"] - s["start_s"])
                ok += int(max(share, key=share.get) == r["truth"])
            proba_d = rf.predict_proba(Fd)
            lab_d = smooth_labels(proba_d.argmax(axis=1), k=3)
            segs_d = segments(lab_d, proba_d, stride_s, win_s)
            bounds = [s["end_s"] for s in segs_d[:-1]]
            mae = float(np.mean([abs(b - t) for b, t in zip(bounds, DEMO_TRUTH)])) \
                if len(bounds) == 3 else float("nan")
            tag = "一致" if int(win_s) == train_win else "不一致"
            rows.append(dict(train=train_win, win=win_s, stride=stride_s, match=tag,
                             seg_acc=ok / len(recs), mean_segs=n_seg / len(recs),
                             coverage=cov / len(recs), demo_segs=len(segs_d), mae=mae))
            print(f"  推理 {win_s}s/{stride_s}s（{tag}）：段级 {ok/len(recs):.0%}  "
                  f"段数 {n_seg/len(recs):.2f}  覆盖 {cov/len(recs):.0%}  "
                  f"演示 {len(segs_d)} 段 MAE {mae:.1f}s")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    L = ["# 训练/推理窗口长度匹配实验", "",
         "| 训练窗口 | 推理窗口 | 步长 | 是否一致 | 段级正确 | 平均段数 | 覆盖率 | 演示段数 | 边界 MAE |",
         "|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['train']}s | {r['win']:.0f}s | {r['stride']:.1f}s | {r['match']} "
                 f"| {r['seg_acc']:.0%} | {r['mean_segs']:.2f} | {r['coverage']:.0%} "
                 f"| {r['demo_segs']} | {r['mae']:.1f}s |")
    best = max(rows, key=lambda r: (round(r["seg_acc"], 2), -r["mean_segs"], round(r["coverage"], 2)))
    L += ["", f"**最优**：训练 {best['train']}s / 推理 {best['win']:.0f}s / 步长 {best['stride']:.1f}s"
              f"（{best['match']}）：段级 {best['seg_acc']:.0%}、{best['mean_segs']:.2f} 段、"
              f"覆盖 {best['coverage']:.0%}、MAE {best['mae']:.1f}s", ""]
    out = RESULT_DIR / "window_match.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    (RESULT_DIR / "window_match.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2),
                                                  encoding="utf-8")
    print(f"\n最优: 训练{best['train']}s/推理{best['win']:.0f}s/{best['stride']}s 段级{best['seg_acc']:.0%}")
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
