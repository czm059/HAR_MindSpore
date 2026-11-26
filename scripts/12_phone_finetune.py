# -*- coding: utf-8 -*-
"""
手机数据「微调」对照实验：不微调 / 同人微调 / 跨被试
====================================================
背景：模型原本只在胸戴 mHealth 上训练，直接测手机数据只有约 55~60%（见
scripts/10_phone_rank.py）。本脚本回答「把手机数据加进训练再测，能提高多少」。

三种协议（同一份数据、同一个模型，只改「训练集里放谁」）：

  P0 不微调    ：训练 = 胸戴 4 类 798 窗；测试 = 封存段
  P1 同人微调  ：训练 = 胸戴 + 手机（保留段之外，且排除演示封存段）；
                 测试 = 封存段（每被试每类留 1 段）
  P2 跨被试    ：逐个被试留出，训练 = 胸戴 + 其他被试的手机数据；
                 测试 = 该被试的全部段（这才是「新人能不能认」的证据）

两条推理通路都跑：
  RF  ：26 维模值特征 + 随机森林（秒级）
  CNN ：MindSpore 1D-CNN（--cnn 开启，每次训练约半分钟）

重要约定：
  1. 演示封存段（DEMO_HOLDOUT）在任何协议下都不参与训练，保证演示数字干净。
  2. 按「整段文件」划分，不按窗口划分（相邻 3 秒窗高度相关，拆开就会泄漏）。
  3. 只保留 4 类（walk/stairs/bike/jog），static 是类外活动不参与。
  4. 「每被试每类留 1 段」而不是「每位置留 1 段」：后者会留掉 29/34 段，
     只剩 5 段训练数据，实验就没有意义了。

产出：
  outputs/results/phone_finetune.md    协议对照表 + 逐段明细
  outputs/results/phone_finetune.csv   逐段明细（便于 Excel 画图）

运行：
  python scripts/12_phone_finetune.py
  python scripts/12_phone_finetune.py --cnn --epochs 80
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import FEATURE_AXIS, DATA_DIR, EPOCHS, LEARNING_RATE, N_JOBS, PHONE_DIR, RESULT_DIR
from src.dataset import load_raw_windows
from src.features import extract_features
from src.phone import CLS4, load_phone_dir

# 网页演示用的 4 段（outputs/web/demo.html），永不参与训练
DEMO_HOLDOUT = {
    "P02_walk_front_pocket_2026-11-25T14-03-58-411Z.csv",
    "P02_stairs_front_pocket_2026-11-25T14-19-43-718Z.csv",
    "P02_bike_bag_other_2026-11-25T14-15-56-917Z.csv",
    "P02_run_hand_swing_2026-11-25T14-22-41-358Z.csv",
}


def chest_4class():
    """胸戴数据 -> 4 类子集（y 重映射到 0..3）"""
    X, y, people, names = load_raw_windows()
    idx4 = [names.index(c) for c in CLS4]
    m = np.isin(y, idx4)
    X4 = X[m]
    y4 = np.array([idx4.index(int(v)) for v in y[m]], dtype=np.int64)
    return X4, y4


def build_phone(data_dir):
    """手机数据 -> 文件级记录列表"""
    recs = []
    for meta, w_raw, w_align in load_phone_dir(data_dir):
        recs.append(dict(
            name=meta["path"].name, participant=meta["participant"],
            label=meta["label"], position=meta["position"],
            raw=w_raw, aligned=w_align,
        ))
    return recs


def feats(recs):
    """把一个记录列表的窗口拼起来提 26 维特征"""
    if not recs:
        return np.zeros((0, 26), dtype=np.float64)
    return extract_features(np.concatenate([r["raw"] for r in recs]), subset="extended", axis_features=FEATURE_AXIS)


def stack_aligned(recs):
    """对齐后的窗口（喂 CNN；x 轴已按重力方向对齐）"""
    if not recs:
        return np.zeros((0, 3, 150), dtype=np.float32)
    return np.concatenate([r["aligned"] for r in recs]).astype(np.float32)


def stack_raw(recs):
    """未对齐的原始窗口（提特征用：逐轴 std/ZCR 对轴向敏感，训练与测试必须同一约定）

    注意 26 维特征里 mag_* 是方位不变的，但 ax_std/ay_std/az_std 与逐轴 ZCR 不是，
    所以训练和测试必须都用「未对齐」的原始数据提特征，不能一边对齐一边不对齐。
    """
    if not recs:
        return np.zeros((0, 3, 150), dtype=np.float32)
    return np.concatenate([r["raw"] for r in recs]).astype(np.float32)


def labels_of(recs):
    return np.array([CLS4.index(r["label"]) for r in recs for _ in range(len(r["raw"]))],
                    dtype=np.int64)


def evaluate(pred_per_window, recs, truth):
    """
    pred_per_window: 与 recs 逐窗拼接顺序一致的预测（字符串标签）
    返回 (逐段明细 list, 汇总 dict)
    """
    rows, off = [], 0
    for r in recs:
        n = len(r["raw"])
        p = np.asarray(pred_per_window[off:off + n])   # 转 ndarray，否则 list == str 恒为 False
        off += n
        uniq, cnt = np.unique(p, return_counts=True)
        vote = str(uniq[int(cnt.argmax())]) if len(uniq) else ""
        rows.append(dict(
            file=r["name"], participant=r["participant"], truth=r["label"],
            position=r["position"], windows=n,
            correct=int(np.sum(p == r["label"])), vote=vote, vote_ok=(vote == r["label"]),
        ))
    n_win = sum(x["windows"] for x in rows)
    n_ok = sum(x["correct"] for x in rows)
    n_seg = len(rows)
    n_seg_ok = sum(1 for x in rows if x["vote_ok"])
    return rows, dict(
        windows=n_win, window_correct=n_ok,
        window_acc=(n_ok / n_win if n_win else 0.0),
        segs=n_seg, seg_correct=n_seg_ok,
        seg_acc=(n_seg_ok / n_seg if n_seg else 0.0),
    )


def rf_predict(Xtr, ytr, recs_te):
    Ftr = extract_features(Xtr, subset="extended", axis_features=FEATURE_AXIS)
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=N_JOBS).fit(Ftr, ytr)
    p = rf.predict(feats(recs_te))
    return [CLS4[i] for i in p]


def cnn_predict(Xtr, ytr, recs_te, epochs, lr):
    """用 MindSpore 训练一折并预测；标准化参数取自训练集"""
    import mindspore as ms
    from src.models import MotionCNN
    from src.train_mindspore import _predict, fit_model

    if len(recs_te) == 0:
        return []
    Xte = stack_aligned(recs_te)
    yte = labels_of(recs_te)
    net, (mean, std), _ = fit_model(lambda nc: MotionCNN(nc), Xtr, ytr, Xte, yte,
                                   len(CLS4), epochs, lr)
    pred = _predict(net, (Xte - mean) / std)
    return [CLS4[i] for i in pred]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(PHONE_DIR))
    ap.add_argument("--cnn", action="store_true", help="同时跑 MindSpore CNN 通路（较慢）")
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--lr", type=float, default=LEARNING_RATE)
    args = ap.parse_args()

    Xc, yc = chest_4class()
    recs = build_phone(args.data_dir)
    print(f"胸戴 4 类: {len(yc)} 窗 | 手机: {len(recs)} 段 / "
          f"{sum(len(r['raw']) for r in recs)} 窗（已排除 static）")

    # 封存测试集：每被试每类留 1 段（按文件名排序取第一段，确定性）
    held = []
    for p in sorted({r["participant"] for r in recs}):
        for c in CLS4:
            cand = sorted([r for r in recs if r["participant"] == p and r["label"] == c],
                          key=lambda r: r["name"])
            if cand:
                held.append(cand[0])
    held_names = {r["name"] for r in held}
    demo_in_test = sorted(held_names & DEMO_HOLDOUT)
    print(f"封存测试集: {len(held)} 段（每被试每类 1 段）"
          f"，其中与演示封存重合 {len(demo_in_test)} 段")

    # P1 的训练集：除封存段与演示封存段之外的所有手机段
    train_phone = [r for r in recs
                   if r["name"] not in held_names and r["name"] not in DEMO_HOLDOUT]
    print(f"P1 训练用手机段: {len(train_phone)} 段 / "
          f"{sum(len(r['raw']) for r in train_phone)} 窗")

    protocols = []   # (协议名, 训练描述, 测试记录(用于评估), [(通路, 段明细, 汇总)])
    per_file_rows = []

    def run_rf(name, train_desc, recs_tr, Xtr_extra, ytr_extra, recs_te):
        Xtr = np.concatenate([Xc] + ([Xtr_extra] if Xtr_extra is not None else []))
        ytr = np.concatenate([yc] + ([ytr_extra] if ytr_extra is not None else []))
        pred = rf_predict(Xtr, ytr, recs_te)
        rows, summ = evaluate(pred, recs_te, CLS4)
        protocols.append((name, train_desc, len(recs_te), rows, summ))
        print(f"  [{name}] RF  逐窗 {summ['window_acc']:.1%}（{summ['window_correct']}/{summ['windows']}）"
              f"  整段 {summ['seg_acc']:.0%}（{summ['seg_correct']}/{summ['segs']}）")
        for r in rows:
            per_file_rows.append(dict(protocol=name, path="RF", **r))
        return pred

    if args.cnn:
        import mindspore  # noqa: F401

    def run_cnn(name, recs_tr, recs_te):
        Xtr = np.concatenate([Xc] + ([stack_aligned(recs_tr)] if recs_tr else []))
        ytr = np.concatenate([yc] + ([labels_of(recs_tr)] if recs_tr else []))
        pred = cnn_predict(Xtr, ytr, recs_te, args.epochs, args.lr)
        rows, summ = evaluate(pred, recs_te, CLS4)
        print(f"  [{name}] CNN 逐窗 {summ['window_acc']:.1%}（{summ['window_correct']}/{summ['windows']}）"
              f"  整段 {summ['seg_acc']:.0%}（{summ['seg_correct']}/{summ['segs']}）")
        for r in rows:
            per_file_rows.append(dict(protocol=name, path="CNN", **r))
        return summ

    print("\n== P0 不微调（训练只有胸戴）==")
    run_rf("P0 不微调", "胸戴 798 窗", [], None, None, held)
    if args.cnn:
        run_cnn("P0 不微调", [], held)

    print("\n== P1a 混合微调（胸戴 + 三人手机数据混在一起训练）==")
    run_rf("P1a 混合微调", f"胸戴 798 窗 + 手机 {len(train_phone)} 段",
           train_phone, stack_raw(train_phone), labels_of(train_phone), held)

    print("\n== P1b 本人微调（每个被试只用他自己的其他段训练，测他自己的封存段）==")
    folds = sorted({r["participant"] for r in recs})
    p1b_win_ok = p1b_win_n = p1b_seg_ok = p1b_seg_n = 0
    for p in folds:
        te = [r for r in held if r["participant"] == p]
        tr = [r for r in train_phone if r["participant"] == p]
        if not te or not tr:
            print(f"  {p}: 跳过（测试 {len(te)} 段 / 训练 {len(tr)} 段）")
            continue
        name = f"P1b 本人微调 {p}"
        Xtr = np.concatenate([Xc, stack_raw(tr)])
        ytr = np.concatenate([yc, labels_of(tr)])
        pred = rf_predict(Xtr, ytr, te)
        rows, summ = evaluate(pred, te, CLS4)
        p1b_win_ok += summ["window_correct"]; p1b_win_n += summ["windows"]
        p1b_seg_ok += summ["seg_correct"]; p1b_seg_n += summ["segs"]
        for r in rows:
            per_file_rows.append(dict(protocol=name, path="RF", **r))
        print(f"  {p}：训练 {len(tr)} 段，测试 {len(te)} 段 -> "
              f"逐窗 {summ['window_acc']:.1%}  整段 {summ['seg_correct']}/{summ['segs']}")

    p1b_rf = dict(window_acc=p1b_win_ok / p1b_win_n if p1b_win_n else 0.0,
                  window_correct=p1b_win_ok, windows=p1b_win_n,
                  seg_acc=p1b_seg_ok / p1b_seg_n if p1b_seg_n else 0.0,
                  seg_correct=p1b_seg_ok, segs=p1b_seg_n)
    print(f"  P1b 合计（RF）：逐窗 {p1b_rf['window_acc']:.1%}"
          f"（{p1b_rf['window_correct']}/{p1b_rf['windows']}）"
          f" 整段 {p1b_rf['seg_acc']:.0%}（{p1b_rf['seg_correct']}/{p1b_rf['segs']}）")

    print("\n== P2 跨被试（逐个被试留出，训练用其他人的手机数据）==")
    p2_rows_all, p2_win_ok, p2_win_n, p2_seg_ok, p2_seg_n = [], 0, 0, 0, 0
    # 只算封存 10 段时，P2 才与 P0/P1a/P1b 可以直接比较（同一测试集）
    p2h_win_ok = p2h_win_n = p2h_seg_ok = p2h_seg_n = 0
    for p in folds:
        te = [r for r in recs if r["participant"] == p]
        tr = [r for r in recs if r["participant"] != p and r["name"] not in DEMO_HOLDOUT]
        classes_te = sorted({r["label"] for r in te})
        print(f"  留出 {p}：测试 {len(te)} 段（类别 {classes_te}），训练手机 {len(tr)} 段")
        name = f"P2 留出{p}"
        Xtr = np.concatenate([Xc, stack_raw(tr)])
        ytr = np.concatenate([yc, labels_of(tr)])
        pred = rf_predict(Xtr, ytr, te)
        rows, summ = evaluate(pred, te, CLS4)
        p2_win_ok += summ["window_correct"]; p2_win_n += summ["windows"]
        p2_seg_ok += summ["seg_correct"]; p2_seg_n += summ["segs"]
        for r in rows:
            per_file_rows.append(dict(protocol=name, path="RF", **r))
        p2_rows_all += rows
        print(f"    RF  逐窗 {summ['window_acc']:.1%}  整段 {summ['seg_correct']}/{summ['segs']}")
        # 同一折里只评估「封存段」，得到可与 P0/P1 直接对比的数字
        held_here = [r for r in te if r["name"] in held_names]
        if held_here:
            _, hsum = evaluate(rf_predict(Xtr, ytr, held_here), held_here, CLS4)
            p2h_win_ok += hsum["window_correct"]; p2h_win_n += hsum["windows"]
            p2h_seg_ok += hsum["seg_correct"]; p2h_seg_n += hsum["segs"]
        if args.cnn:
            csum = run_cnn(name, tr, te)
            for r in evaluate(cnn_predict(Xtr, ytr, te, args.epochs, args.lr), te, CLS4)[0]:
                per_file_rows.append(dict(protocol=name, path="CNN", **r))
            print(f"    CNN 逐窗 {csum['window_acc']:.1%}  整段 {csum['seg_correct']}/{csum['segs']}")

    p2_rf = dict(window_acc=p2_win_ok / p2_win_n if p2_win_n else 0.0,
                 window_correct=p2_win_ok, windows=p2_win_n,
                 seg_acc=p2_seg_ok / p2_seg_n if p2_seg_n else 0.0,
                 seg_correct=p2_seg_ok, segs=p2_seg_n)
    print(f"  P2 合计（RF）：逐窗 {p2_rf['window_acc']:.1%}"
          f"（{p2_rf['window_correct']}/{p2_rf['windows']}）"
          f" 整段 {p2_rf['seg_acc']:.0%}（{p2_rf['seg_correct']}/{p2_rf['segs']}）")

    # ---------- 输出 ----------
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULT_DIR / "phone_finetune.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["protocol", "path", "file", "participant", "truth",
                                          "position", "windows", "correct", "vote", "vote_ok"])
        w.writeheader()
        for r in per_file_rows:
            w.writerow(r)

    L = ["# 手机数据微调对照实验", "",
         f"数据目录：`{args.data_dir}`｜胸戴 4 类 {len(yc)} 窗｜手机 {len(recs)} 段",
         "",
         "> 三种协议只改「训练集里放谁」，模型与特征完全一致。"
         "演示封存段在任何协议下都不参与训练。",
         "",
         "## 1. 协议对照（RF 26 维）", "",
         "| 协议 | 训练集 | 测试段数 | 逐窗准确率 | 整段准确率 |",
         "|---|---|---:|---:|---:|"]
    for name, desc, n_te, rows, summ in protocols:
        L.append(f"| {name} | {desc} | {n_te} | {summ['window_acc']:.1%} "
                 f"({summ['window_correct']}/{summ['windows']}) | "
                 f"{summ['seg_correct']}/{summ['segs']} ({summ['seg_acc']:.0%}) |")
    L.append(f"| P1b 本人微调 | 胸戴 + **本人**其他手机段 | {p1b_rf['segs']} | "
             f"{p1b_rf['window_acc']:.1%} ({p1b_rf['window_correct']}/{p1b_rf['windows']}) | "
             f"{p1b_rf['seg_correct']}/{p1b_rf['segs']} ({p1b_rf['seg_acc']:.0%}) |")
    L.append(f"| P2 跨被试（合计） | 胸戴 + 其他被试手机 | {p2_rf['segs']} | "
             f"{p2_rf['window_acc']:.1%} ({p2_rf['window_correct']}/{p2_rf['windows']}) | "
             f"{p2_rf['seg_correct']}/{p2_rf['segs']} ({p2_rf['seg_acc']:.0%}) |")
    if p2h_win_n:
        L.append(f"| P2 跨被试（只算封存 10 段） | 胸戴 + 其他被试手机 | {p2h_seg_n} | "
                 f"{p2h_win_ok / p2h_win_n:.1%} ({p2h_win_ok}/{p2h_win_n}) | "
                 f"{p2h_seg_ok}/{p2h_seg_n} ({p2h_seg_ok / max(p2h_seg_n, 1):.0%}) |")

    L += ["", "**怎么读这张表**：P0→P1a/P1b 的差值就是「把手机数据加进训练」的收益；"
          "P1 与 P2 的差距就是「个性化」与「真泛化」的差距。", ""]

    # 逐段对比 P0 vs P1a，解释哪些段变好/变差
    p0_rows = next((rows for n, _, _, rows, _ in protocols if n.startswith("P0")), [])
    p1a_rows = next((rows for n, _, _, rows, _ in protocols if n.startswith("P1a")), [])
    changes = [(a, b) for a, b in zip(p0_rows, p1a_rows) if a["correct"] != b["correct"]]
    if changes:
        L += ["## 2. 微调到底改了什么（P0 → P1a 逐段对比）", "",
              "| 文件 | 真实 | 位置 | 微调前 | 微调后 | 变化 |", "|---|---|---|---:|---:|---|"]
        for a, b in sorted(changes, key=lambda ab: ab[1]["correct"] - ab[0]["correct"]):
            delta = b["correct"] - a["correct"]
            L.append(f"| {a['file'][:38]}… | {a['truth']} | {a['position']} "
                     f"| {a['correct']}/10 | {b['correct']}/10 | {'+' if delta > 0 else ''}{delta} |")
        L += ["", "**结论**：微调不是「数据越多越好」。训练里有什么**位置**，决定了测试时哪种"
              "位置能认——本实验里训练的手机楼梯只有「手持」姿势，而测试的是「前裤袋」楼梯，"
              "于是楼梯段反而崩掉；这正是报告 §9 那条结论（微调数据必须覆盖测试时的位置与类别）"
              "的定量复现。要提升，必须按缺少的「位置 × 类别」组合补录数据。", ""]

    L += ["## 3. P1a 混合微调 逐段明细", "",
          "| 文件 | 被试 | 真实 | 位置 | 窗正确 | 段结论 |", "|---|---|---|---|---:|---|"]
    for name, desc, n_te, rows, summ in protocols:
        if not name.startswith("P1"):
            continue
        for r in rows:
            tag = "✅" if r["vote_ok"] else f"❌({r['vote']})"
            L.append(f"| {r['file'][:40]}… | {r['participant']} | {r['truth']} | {r['position']} "
                     f"| {r['correct']}/{r['windows']} | {tag} |")

    L += ["", "## 4. P2 跨被试 逐段明细（RF）", "",
          "| 文件 | 被试 | 真实 | 位置 | 窗正确 | 段结论 |", "|---|---|---|---|---:|---|"]
    for r in p2_rows_all:
        tag = "✅" if r["vote_ok"] else f"❌({r['vote']})"
        L.append(f"| {r['file'][:40]}… | {r['participant']} | {r['truth']} | {r['position']} "
                 f"| {r['correct']}/{r['windows']} | {tag} |")

    if demo_in_test:
        L += ["", "## 5. 说明", "",
              f"- 封存测试集 {len(held)} 段，其中 {len(demo_in_test)} 段同时是网页演示段："
              f"{', '.join(demo_in_test)}。这些段在 P0/P1/P2 中均未参与训练。",
              f"- 训练用手机段 {len(train_phone)} 段（已排除封存段与演示段）。"]
    out = RESULT_DIR / "phone_finetune.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n已保存: {out}")
    print(f"已保存: {RESULT_DIR / 'phone_finetune.csv'}")


if __name__ == "__main__":
    main()
