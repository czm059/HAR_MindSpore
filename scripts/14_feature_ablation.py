# -*- coding: utf-8 -*-
"""
特征/对齐方式消融：为「手机真实数据」找更准的配置
====================================================
只改特征侧，不动模型（都是 26 或 20 维 + 同一个随机森林）：

  A. 26 维 + 原始轴（当前线上配置）
  B. 20 维 + 原始轴      —— 去掉对朝向敏感的逐轴 std/ZCR
  C. 26 维 + 重力轴对齐  —— 先按重力方向对齐，再提特征
  D. 20 维 + 重力轴对齐

评估两件事：
  1. 手机数据：用「只在胸戴上训练」的模型逐段预测（整段多数投票），
     这是跨设备泛化的真实指标；
  2. 胸戴 4 类 LOSO：确认改特征没有把本域精度搞坏。

产出：outputs/results/feature_ablation.md / .csv
运行：python scripts/14_feature_ablation.py
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import LeaveOneGroupOut, cross_val_predict

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import N_JOBS, PHONE_DIR, RESULT_DIR, SEED
from src.dataset import load_raw_windows
from src.features import extract_features
from src.phone import CLS4, load_phone_dir

VARIANTS = [
    ("A 26维+原始轴", 26, False),
    ("B 20维+原始轴", 20, False),
    ("C 26维+重力对齐", 26, True),
    ("D 20维+重力对齐", 20, True),
]


def chest_4class():
    X, y, people, names = load_raw_windows()
    idx4 = [names.index(c) for c in CLS4]
    m = np.isin(y, idx4)
    return X[m], np.array([idx4.index(int(v)) for v in y[m]]), people[m]


def phone_segments(data_dir):
    """[(name, windows(N,3,W), truth_idx, participant, position)]"""
    out = []
    for meta, w_raw, w_align in load_phone_dir(data_dir):
        for tag, W in (("raw", w_raw), ("aligned", w_align)):
            pass
        out.append(dict(name=meta["path"].name, raw=w_raw, aligned=w_align,
                        y=CLS4.index(meta["label"]), participant=meta["participant"],
                        position=meta["position"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(PHONE_DIR))
    args = ap.parse_args()

    Xc, yc, groups = chest_4class()
    segs = phone_segments(args.data_dir)
    print(f"胸戴 {len(yc)} 窗，手机 {len(segs)} 段")

    rows = []
    for name, dim, align in VARIANTS:
        axis_features = dim == 26
        # 胸戴：训练集（胸戴本身就是重力在 x 的约定，不需要再对齐）
        Fc = extract_features(Xc, subset="extended", axis_features=axis_features)
        assert Fc.shape[1] == dim, f"{name}: 维度 {Fc.shape[1]} != {dim}"

        # 1) 手机跨设备：胸戴训练 -> 手机整段投票
        rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=N_JOBS).fit(Fc, yc)
        n_seg_ok = n_win_ok = n_win = 0
        per_class = {c: [0, 0] for c in CLS4}
        for s in segs:
            W = s["aligned"] if align else s["raw"]
            Fp = extract_features(W, subset="extended", axis_features=axis_features)
            proba = rf.predict_proba(Fp)
            pred = proba.argmax(axis=1)
            uniq, cnt = np.unique(pred, return_counts=True)
            vote = int(uniq[int(cnt.argmax())])
            ok = vote == s["y"]
            n_seg_ok += int(ok)
            per_class[CLS4[s["y"]]][1] += 1
            per_class[CLS4[s["y"]]][0] += int(ok)
            n_win_ok += int((pred == s["y"]).sum())
            n_win += len(pred)

        # 2) 胸戴 4 类 LOSO（确认本域精度没被搞坏）
        pred_c = cross_val_predict(
            RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=N_JOBS),
            Fc, yc, groups=groups, cv=LeaveOneGroupOut())
        chest_loso = float((pred_c == yc).mean())

        rows.append(dict(variant=name, dim=dim, align=align,
                         phone_seg=f"{n_seg_ok}/{len(segs)}",
                         phone_seg_acc=n_seg_ok / len(segs),
                         phone_win_acc=n_win_ok / n_win,
                         chest_loso=chest_loso,
                         per_class=", ".join(f"{c}:{v[0]}/{v[1]}" for c, v in per_class.items())))
        print(f"  {name:<16} 手机整段 {n_seg_ok}/{len(segs)} ({n_seg_ok/len(segs):.0%})  "
              f"逐窗 {n_win_ok/n_win:.1%}  胸戴LOSO {chest_loso:.2%}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULT_DIR / "feature_ablation.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    best = max(rows, key=lambda r: (r["phone_seg_acc"], r["chest_loso"]))
    L = ["# 特征 / 对齐方式 消融（目标：提升真实手机数据准确率）", "",
         f"手机 {len(segs)} 段（3 人，4 类）｜胸戴 {len(yc)} 窗（4 类部署集）",
         "",
         "> 模型固定为随机森林（300 棵），只改特征维度与是否做重力轴对齐。"
         "手机数据**不参与训练**，因此测的是跨设备泛化。",
         "",
         "| 配置 | 维度 | 手机整段准确率 | 手机逐窗准确率 | 胸戴 4 类 LOSO | 分类别（整段） |",
         "|---|---:|---:|---:|---:|---|"]
    for r in rows:
        L.append(f"| {r['variant']} | {r['dim']} | {r['phone_seg']} ({r['phone_seg_acc']:.0%}) "
                 f"| {r['phone_win_acc']:.1%} | {r['chest_loso']:.1%} | {r['per_class']} |")
    L += ["", f"**最优配置**：{best['variant']}"
          f"（手机整段 {best['phone_seg_acc']:.0%}，胸戴 LOSO {best['chest_loso']:.1%}）", ""]
    out = RESULT_DIR / "feature_ablation.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n最优: {best['variant']}  手机整段 {best['phone_seg_acc']:.0%}")
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
