# -*- coding: utf-8 -*-
"""
模型侧改进实验：类别加权 / 换分类器 / 集成投票
====================================================
部署链路固定为「胸戴 3 秒窗训练 + 手机 2 秒窗/0.5 秒步长推理、整段概率均值判定」，
只换分类器与类别权重，看能否在 52 段手机数据上继续提升。

方案：
  A RF300（现状）
  B RF300 + class_weight=balanced
  C RF300 + 自定义权重（骑车、楼梯加权，针对错得最多的两类）
  D SVM（rbf, C=10, 概率输出）
  E GBDT
  F 软投票：RF + SVM + GBDT 概率平均
  G RF + SVM 两模型投票

产出：outputs/results/model_improve.md / .csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import FEATURE_AXIS, INFER_STRIDE_S, INFER_WINDOW_S, N_JOBS, PHONE_DIR, RESULT_DIR, SEED
from src.dataset import load_raw_windows
from src.features import extract_features
from src.phone import CLS4, load_phone_dir_windows


def chest_4class():
    X, y, _, names = load_raw_windows()
    idx4 = [names.index(c) for c in CLS4]
    m = np.isin(y, idx4)
    return (extract_features(X[m], subset="extended", axis_features=FEATURE_AXIS),
            np.array([idx4.index(int(v)) for v in y[m]]))


def phone_segments():
    segs = []
    for meta, w_raw, _ in load_phone_dir_windows(PHONE_DIR, INFER_WINDOW_S, INFER_STRIDE_S):
        if len(w_raw) == 0:
            continue
        segs.append(dict(name=meta["path"].name, participant=meta["participant"],
                         label=meta["label"], position=meta["position"],
                         y=CLS4.index(meta["label"]),
                         F=extract_features(w_raw, subset="extended", axis_features=FEATURE_AXIS)))
    return segs


def evaluate(models, segs):
    """models: [model, ...] 概率平均后整段判定"""
    rows = []
    for s in segs:
        proba = np.mean([m.predict_proba(s["F"]) for m in models], axis=0)
        pred = int(proba.mean(axis=0).argmax())
        rows.append(dict(name=s["name"], participant=s["participant"], label=s["label"],
                         position=s["position"], pred=CLS4[pred],
                         conf=round(float(proba.mean(axis=0)[pred]), 3),
                         ok=pred == s["y"]))
    acc = sum(r["ok"] for r in rows) / len(rows)
    return rows, acc


def main():
    Fc, yc = chest_4class()
    segs = phone_segments()
    print(f"胸戴 {len(yc)} 窗（3 秒）｜手机 {len(segs)} 段（{INFER_WINDOW_S}s 窗 / {INFER_STRIDE_S}s 步）")

    weights = {CLS4.index("bike"): 1.6, CLS4.index("stairs"): 1.4,
               CLS4.index("walk"): 1.0, CLS4.index("jog"): 1.0}
    rf = lambda **kw: RandomForestClassifier(n_estimators=300, random_state=SEED,
                                             n_jobs=N_JOBS, **kw)
    schemes = {
        "A RF300（现状）": [rf()],
        "B RF300+balanced": [rf(class_weight="balanced")],
        "C RF300+自定义权重": [rf(class_weight=weights)],
        "D SVM(rbf)": [make_pipeline(StandardScaler(), SVC(kernel="rbf", C=10.0,
                                                           gamma="scale", probability=True,
                                                           random_state=SEED))],
        "E GBDT": [GradientBoostingClassifier(n_estimators=150, learning_rate=0.1,
                                              random_state=SEED)],
        "F 软投票 RF+SVM+GBDT": [rf(), make_pipeline(StandardScaler(),
                                                 SVC(kernel="rbf", C=10.0, gamma="scale",
                                                     probability=True, random_state=SEED)),
                                 GradientBoostingClassifier(n_estimators=150, learning_rate=0.1,
                                                            random_state=SEED)],
        "G 软投票 RF+SVM": [rf(), make_pipeline(StandardScaler(),
                                           SVC(kernel="rbf", C=10.0, gamma="scale",
                                               probability=True, random_state=SEED))],
    }

    rows_all = []
    print()
    for name, models in schemes.items():
        for m in models:
            m.fit(Fc, yc)
        rows, acc = evaluate(models, segs)
        per_class = {}
        for r in rows:
            d = per_class.setdefault(r["label"], [0, 0])
            d[0] += int(r["ok"])
            d[1] += 1
        detail = " ".join(f"{c}:{v[0]}/{v[1]}" for c, v in per_class.items())
        print(f"  {name:<22} 整段 {acc:.0%}（{sum(r['ok'] for r in rows)}/{len(rows)}）  {detail}")
        rows_all.append(dict(scheme=name, acc=acc, n=len(rows),
                             detail=detail, per_class=per_class,
                             rows=rows))

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULT_DIR / "model_improve.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["scheme", "segment", "participant", "truth", "position", "pred", "conf", "ok"])
        for r in rows_all:
            for seg in r["rows"]:
                w.writerow([r["scheme"], seg["name"], seg["participant"], seg["label"],
                            seg["position"], seg["pred"], seg["conf"], seg["ok"]])

    best = max(rows_all, key=lambda r: r["acc"])
    L = ["# 模型侧改进实验（部署链路：胸戴 3 秒训练 + 手机 2 秒推理）", "",
         f"手机 {len(segs)} 段｜胸戴 {len(yc)} 窗｜特征 {Fc.shape[1]} 维",
         "",
         "| 方案 | 整段正确率 | 分类别 |", "|---|---:|---|"]
    for r in sorted(rows_all, key=lambda r: -r["acc"]):
        L.append(f"| {r['scheme']} | {r['acc']:.0%}（{sum(x['ok'] for x in r['rows'])}/{r['n']}） "
                 f"| {r['detail']} |")
    L += ["", f"**最优：{best['scheme']}（{best['acc']:.0%}）**", ""]
    out = RESULT_DIR / "model_improve.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n最优: {best['scheme']} {best['acc']:.0%}")
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
