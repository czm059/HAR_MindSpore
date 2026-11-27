# -*- coding: utf-8 -*-
"""
跨被试（留一人的）对照实验 —— 统一到当前部署链路
====================================================
回答一个问题：
  「模型没见过手机数据」77%  和  「换成没见过的人」75%
  差的到底是什么？

两个实验都固定：胸戴 3 秒窗训练 + 手机 2 秒窗/0.5 秒步长推理 + 整段概率均值判定。
唯一变化的是「训练里有没有其他 3 个人的手机数据」：

  A 只用胸戴              ：设备新 + 人新（双重陌生）
  B 胸戴 + 其他 3 人手机  ：设备熟悉 + 人新（只差人）

对每个被试轮流当「考卷」，分别评估 A / B，再汇总。

产出：outputs/results/cross_subject.md / .csv
"""
import csv
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (FEATURE_AXIS, INFER_STRIDE_S, INFER_WINDOW_S, N_JOBS, PHONE_DIR,
                    RESULT_DIR, SEED)
from src.dataset import load_raw_windows
from src.features import extract_features
from src.phone import CLS4, load_phone_dir_windows


def chest():
    X, y, _, names = load_raw_windows()
    idx4 = [names.index(c) for c in CLS4]
    m = np.isin(y, idx4)
    return (extract_features(X[m], subset="extended", axis_features=FEATURE_AXIS),
            np.array([idx4.index(int(v)) for v in y[m]]), int(m.sum()))


def phone():
    segs = []
    for meta, w_raw, _ in load_phone_dir_windows(PHONE_DIR, INFER_WINDOW_S, INFER_STRIDE_S):
        if len(w_raw) == 0:
            continue
        segs.append(dict(name=meta["path"].name, participant=meta["participant"],
                         label=meta["label"], y=CLS4.index(meta["label"]),
                         F=extract_features(w_raw, subset="extended", axis_features=FEATURE_AXIS)))
    return segs


def fit(train_segs, Fc, yc):
    if not train_segs:
        F, y = Fc, yc
    else:
        F = np.concatenate([Fc] + [s["F"] for s in train_segs])
        y = np.concatenate([yc] + [np.full(len(s["F"]), s["y"]) for s in train_segs])
    return RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=N_JOBS).fit(F, y)


def evaluate(rf, segs):
    ok = 0
    for s in segs:
        pred = int(rf.predict_proba(s["F"]).mean(axis=0).argmax())
        ok += int(pred == s["y"])
    return ok, len(segs)


def main():
    Fc, yc, n_chest = chest()
    segs = phone()
    people = sorted({s["participant"] for s in segs})
    print(f"胸戴 {n_chest} 窗｜手机 {len(segs)} 段 / {len(people)} 人：{people}")

    rows = []
    for p in people:
        test = [s for s in segs if s["participant"] == p]
        others = [s for s in segs if s["participant"] != p]
        rf_a = fit([], Fc, yc)
        ok_a, n_a = evaluate(rf_a, test)
        rf_b = fit(others, Fc, yc)
        ok_b, n_b = evaluate(rf_b, test)
        print(f"  {p}: 只用胸戴 {ok_a}/{n_a}（{ok_a/n_a:.0%}）｜+其他人手机 {ok_b}/{n_b}（{ok_b/n_b:.0%}）")
        rows.append(dict(participant=p, n=n_a, ok_a=ok_a, ok_b=ok_b,
                         acc_a=ok_a / n_a, acc_b=ok_b / n_b))

    tot_n = sum(r["n"] for r in rows)
    tot_a = sum(r["ok_a"] for r in rows)
    tot_b = sum(r["ok_b"] for r in rows)
    print(f"\n汇总：只用胸戴 {tot_a}/{tot_n}（{tot_a/tot_n:.0%}）"
          f"｜+其他人手机 {tot_b}/{tot_n}（{tot_b/tot_n:.0%}）")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULT_DIR / "cross_subject.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    L = ["# 跨被试对照：训练里有没有别人的手机数据", "",
         f"统一链路：胸戴 3 秒窗训练 + 手机 {INFER_WINDOW_S:g} 秒窗/{INFER_STRIDE_S:g} 秒步长推理 + "
         "整段概率均值判定。",
         "",
         "| 被试 | 考卷段数 | A 只用胸戴（设备+人都没见过） | B 胸戴+其他人手机（只差人） |",
         "|---|---:|---:|---:|"]
    for r in rows:
        L.append(f"| {r['participant']} | {r['n']} | {r['ok_a']}/{r['n']}（{r['acc_a']:.0%}） "
                 f"| {r['ok_b']}/{r['n']}（{r['acc_b']:.0%}） |")
    L += [f"| **合计** | {tot_n} | {tot_a}/{tot_n}（{tot_a/tot_n:.0%}） "
          f"| {tot_b}/{tot_n}（{tot_b/tot_n:.0%}） |", "",
          "**读法**：A 是「新设备 + 新的人」，B 是「设备见过、人没见过」。",
          "A→B 的差值就是「加入其他 3 人的手机数据」对**换人**的帮助。", ""]
    out = RESULT_DIR / "cross_subject.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
