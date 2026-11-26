# -*- coding: utf-8 -*-
"""
按佩戴位置建模的对比实验
====================================================
现状（G0）：一个全局模型，只用胸戴数据训练，所有位置混在一起评估 -> 整段 62%。
但实测位置差异极大（背包 100%、手持摆动 50%），说明「位置」是一条强先验，
而用户自己明明知道手机在哪。本实验比较四种用法：

  G0 只用胸戴（现状）
  G1 胸戴 + 所有位置的手机段（不加位置信息，即"全量微调"）
  G2 胸戴 + 所有位置手机段 + **位置 one-hot 特征**（用户先在界面里选位置）
  P1 **按位置分开建模**：每个位置一个模型，只喂胸戴 + 该位置的手机段

评估协议：留一段测试（leave-one-segment-out）——对每个手机段，
训练集里都**不含**这一段（G0 只用胸戴；G1/G2 用其余手机段；P1 用同位置的其余段）。
这样得到的数字代表"用户提供了几段校准数据后，这个位置能有多准"。

产出：outputs/results/position_models.md / .csv
运行：python scripts/16_position_models.py
"""
import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import FEATURE_AXIS, N_JOBS, PHONE_DIR, RESULT_DIR, SEED
from src.dataset import load_raw_windows
from src.features import extract_features
from src.phone import CLS4, load_phone_dir

POSITIONS = ["front_pocket", "bag_other", "hand_swing", "hand_viewing", "mixed"]
POS_CN = {"front_pocket": "前裤袋", "bag_other": "背包", "hand_swing": "手持摆动",
          "hand_viewing": "手持看屏", "mixed": "混合"}


def chest_4class():
    X, y, _, names = load_raw_windows()
    idx4 = [names.index(c) for c in CLS4]
    m = np.isin(y, idx4)
    return X[m], np.array([idx4.index(int(v)) for v in y[m]])


def feat(windows):
    return extract_features(windows, subset="extended", axis_features=FEATURE_AXIS)


def onehot(pos):
    v = np.zeros(len(POSITIONS), dtype=np.float32)
    if pos in POSITIONS:
        v[POSITIONS.index(pos)] = 1.0
    return v


def add_pos(F, pos):
    """给特征矩阵拼上位置 one-hot（同一段的所有窗共享位置）"""
    oh = np.tile(onehot(pos), (len(F), 1))
    return np.concatenate([F, oh], axis=1)


def vote(pred_idx):
    uniq, cnt = np.unique(pred_idx, return_counts=True)
    return int(uniq[int(cnt.argmax())])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(PHONE_DIR))
    args = ap.parse_args()

    Xc, yc = chest_4class()
    Fc = feat(Xc)
    print(f"胸戴 {len(yc)} 窗 | 特征 {Fc.shape[1]} 维")

    segs = []
    for meta, w_raw, _ in load_phone_dir(args.data_dir):
        F = feat(w_raw)
        segs.append(dict(name=meta["path"].name, pos=meta["position"],
                         y=CLS4.index(meta["label"]), F=F))
    print(f"手机 {len(segs)} 段：{dict((p, sum(1 for s in segs if s['pos'] == p)) for p in POSITIONS)}")

    results = {k: [] for k in ("G0", "G1", "G2", "P1")}

    # G0：全局只用胸戴，训一次
    rf0 = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=N_JOBS).fit(Fc, yc)
    for s in segs:
        results["G0"].append(vote(rf0.predict(s["F"])))

    for i, test in enumerate(segs):
        others = [s for j, s in enumerate(segs) if j != i]
        same_pos = [s for s in others if s["pos"] == test["pos"]]

        def fit_predict(train_segs, use_pos=False):
            F = Fc if not use_pos else np.concatenate([Fc, np.tile(onehot(test["pos"]), (len(Fc), 1))], axis=1)
            y = yc
            if train_segs:
                Fs = [add_pos(s["F"], s["pos"]) if use_pos else s["F"] for s in train_segs]
                F = np.concatenate([F] + Fs)
                y = np.concatenate([y] + [np.full(len(s["F"]), s["y"]) for s in train_segs])
            rf = RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=N_JOBS).fit(F, y)
            Ft = add_pos(test["F"], test["pos"]) if use_pos else test["F"]
            return vote(rf.predict(Ft))

        results["G1"].append(fit_predict(others, use_pos=False))
        results["G2"].append(fit_predict(others, use_pos=True))
        results["P1"].append(fit_predict(same_pos, use_pos=False))
        if (i + 1) % 10 == 0:
            print(f"  已完成 {i + 1}/{len(segs)} 段")

    truth = np.array([s["y"] for s in segs])
    pos = np.array([s["pos"] for s in segs])

    # 汇总
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for k, preds in results.items():
        preds = np.array(preds)
        row = dict(variant=k, overall=float((preds == truth).mean()),
                   n=int(len(preds)))
        for p in POSITIONS:
            m = pos == p
            row[p] = float((preds[m] == truth[m]).mean()) if m.any() else float("nan")
            row[p + "_n"] = int(m.sum())
        rows.append(row)

    with open(RESULT_DIR / "position_models.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    L = ["# 按佩戴位置建模的对比实验", "",
         f"胸戴训练 {len(yc)} 窗（4 类）｜手机 {len(segs)} 段｜特征 {Fc.shape[1]} 维"
         f"（FEATURE_AXIS={FEATURE_AXIS}）",
         "",
         "> 评估：留一段测试。G0 只用胸戴；G1/G2 用「其余所有手机段」；"
         "P1 只用「同位置的其余段」。因此 G1/G2/P1 的数字代表"
         "**用户提供了若干段校准数据之后**的水平。",
         "",
         "| 方案 | 总体 | " + " | ".join(POS_CN[p] for p in POSITIONS) + " |",
         "|---|" + "---:|" * (len(POSITIONS) + 1)]
    label = {"G0": "G0 只用胸戴（现状）",
             "G1": "G1 胸戴+全部手机段（综合微调）",
             "G2": "G2 胸戴+全部手机段+位置特征",
             "P1": "P1 按位置分开建模"}
    for r in rows:
        cells = []
        for p in POSITIONS:
            v = r[p]
            cells.append("—" if v != v else f"{v:.0%} ({r[p + '_n']}段)")
        L.append(f"| {label[r['variant']]} | **{r['overall']:.0%}** | " + " | ".join(cells) + " |")

    best = max(rows, key=lambda r: r["overall"])
    L += ["", f"**总体最优：{label[best['variant']]}（{best['overall']:.0%}）**", "",
          "## 怎么读", "",
          "- G0→G1：把手机数据加进训练的收益（但位置未知，混在一起教）。",
          "- G1→G2：**让模型知道「手机在哪」**带来的收益（用户界面上选一下即可）。",
          "- G1→P1：把不同位置拆成不同模型的收益/代价（数据少时每个模型更容易过拟合）。",
          ""]
    out = RESULT_DIR / "position_models.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print()
    for r in rows:
        print(f"  {label[r['variant']]:<34} 总体 {r['overall']:.1%}")
    print(f"\n已保存: {out}")


if __name__ == "__main__":
    main()
