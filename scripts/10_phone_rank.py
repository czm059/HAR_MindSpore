# -*- coding: utf-8 -*-
"""
手机数据清单 + 可演示性排名（用于挑选演示片段）
====================================================
对手机目录下每个 P*.csv（单段 30 秒、单一活动）做两件事：

1. 清单：被试 / 真实活动 / 位置 / 时长 / 采样率 / 运动强度（高频 RMS 及其与胸戴同类中位数之比）
2. 排名：用两条推理通路逐窗预测，给出每个文件的「可演示性」
   - CNN 通路  ：部署模型 outputs/results/cnn_full.ckpt（7 类，胸戴训练）
   - RF  通路  ：26 维模值特征 + 胸戴 4 类部署集训练的随机森林（与 09 时间线同一套）
   指标：逐窗正确数 / 最长连续正确区间（秒）/ 该区间平均置信度 / 整段多数投票结论

为什么看「最长连续正确区间」而不是整段准确率：
  一段 30 秒里前几秒往往还在起步/过渡，会拉低整段准确率；而演示要的是
  一段「从头到尾都判对」的干净子片段。

产出：
  outputs/results/phone_inventory.csv  全部文件清单（含类外活动）
  outputs/results/phone_rank.csv       可演示性排名（CSV）
  outputs/results/phone_rank.md        同上（Markdown 表 + 推荐组合）

运行：
  python scripts/10_phone_rank.py
  python scripts/10_phone_rank.py --data-dir "C:/.../小组成员的数据采集"
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy import signal as sp
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (DATA_DIR, FEATURE_AXIS, N_JOBS, PHONE_DIR, RATE, RESULT_DIR,
                    USE_LABELS, WINDOW, normalize_label)
from src.dataset import load_raw_windows
from src.features import extract_features

CLS4 = ["walk", "stairs", "bike", "jog"]      # 4 类部署集（静态交给 GPS）
NAMES7 = list(USE_LABELS.values())            # CNN 部署模型的 7 类
OUT_OF_SET = {"static"}                       # 类外活动，不计入准确率


# ---------- 手机 CSV ----------
def read_phone(path: Path):
    """读手机 CSV -> (t, xyz(M,3), label, participant, position)"""
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"空文件: {path.name}")
    t = np.array([float(r["time_s"]) for r in rows])
    xyz = np.array([[float(r["ax_m_s2"]), float(r["ay_m_s2"]), float(r["az_m_s2"])]
                    for r in rows])
    labels = sorted({(r.get("label") or "").strip() for r in rows})
    parts = sorted({(r.get("participant") or "").strip() for r in rows})
    position = (rows[0].get("position") or "").strip()
    return t, xyz, labels[0] if labels else "", parts[0] if parts else "", position


def resample50(t, xyz):
    """任意采样率 -> 50 Hz（与训练一致）"""
    t_new = np.arange(0.0, t[-1] + 1e-9, 1.0 / RATE)
    return np.stack([np.interp(t_new, t, xyz[:, c]) for c in range(3)], axis=1).astype(np.float32)


def align_axes(xyz):
    """重力轴对齐到 x 并翻负号（胸戴约定：x 均值 ≈ -9.8）"""
    dc = xyz.mean(axis=0)
    g = int(np.argmax(np.abs(dc)))
    order = [g] + [i for i in range(3) if i != g]
    aligned = xyz[:, order].copy()
    if aligned[:, 0].mean() > 0:
        aligned[:, 0] = -aligned[:, 0]
    return aligned


def split_windows(xyz_t3):
    """(T,3) -> (N,3,WINDOW) 不重叠 3 秒窗"""
    n = len(xyz_t3) // WINDOW
    if n == 0:
        return np.zeros((0, 3, WINDOW), dtype=np.float32)
    return np.stack([xyz_t3[i * WINDOW:(i + 1) * WINDOW] for i in range(n)]).transpose(0, 2, 1)


def hp_rms(xyz_t3):
    """0.5~8 Hz 带通模值 RMS（m/s²），方位不变，反映运动强度"""
    mag = np.linalg.norm(xyz_t3, axis=1)
    b, a = sp.butter(2, [0.5 / (RATE / 2), 8.0 / (RATE / 2)], btype="band")
    return float(np.sqrt(np.mean(sp.filtfilt(b, a, mag) ** 2)))


# ---------- 指标 ----------
def longest_run(mask):
    """布尔序列里最长的连续 True：返回 (起始下标, 长度)"""
    best_s, best_n, cur_s, cur_n = 0, 0, 0, 0
    for i, v in enumerate(mask):
        if v:
            if cur_n == 0:
                cur_s = i
            cur_n += 1
            if cur_n > best_n:
                best_s, best_n = cur_s, cur_n
        else:
            cur_n = 0
    return best_s, best_n


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def path_metrics(pred_names, probs, truth):
    """单条通路的指标：正确数 / 最长连续正确区间 / 区间置信度 / 整段投票"""
    n = len(pred_names)
    if n == 0:
        return dict(correct=0, windows=0, run_seconds=0.0, run_conf=0.0,
                    vote="", vote_conf=0.0)
    mask = np.array([p == truth for p in pred_names])
    s, run_n = longest_run(mask)
    run_conf = float(probs[s:s + run_n].max(axis=1).mean()) if run_n else 0.0
    # 整段多数投票（单段识别用）：票数最多的类 + 该类平均置信度
    uniq, cnt = np.unique(pred_names, return_counts=True)
    vote = uniq[int(cnt.argmax())]
    vote_conf = float(probs[[i for i, p in enumerate(pred_names) if p == vote]].max(axis=1).mean())
    return dict(correct=int(mask.sum()), windows=n,
                run_seconds=round(run_n * WINDOW / RATE, 1), run_conf=round(run_conf, 3),
                vote=vote, vote_conf=round(vote_conf, 3))


def main():
    _t0 = time.time()

    def mark(msg):
        print(f"[{time.time() - _t0:6.1f}s] {msg}", flush=True)

    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(PHONE_DIR),
                    help=f"手机 CSV 目录（默认 config.PHONE_DIR = {PHONE_DIR}）")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)
    if not data_dir.is_dir():
        sys.exit(f"数据目录不存在: {data_dir}")

    labels_file = DATA_DIR / "phone_labels.json"
    overrides = json.loads(labels_file.read_text(encoding="utf-8")) if labels_file.exists() else {}
    overrides = {k: v for k, v in overrides.items() if not k.startswith("_")}

    # ---- 胸戴参照：4 类高频 RMS 中位数 + RF 训练 ----
    print(f"数据目录: {data_dir}")
    X, y, people, names = load_raw_windows()
    mark(f"胸戴数据加载完成 {X.shape}")
    chest_rms = {}
    for c in CLS4:
        arr = np.array([hp_rms(w.T) for w in X[y == names.index(c)]])
        chest_rms[c] = float(np.median(arr))
    print("胸戴参照 高频RMS 中位数: " + ", ".join(f"{c}={v:.2f}" for c, v in chest_rms.items()))
    mark("胸戴高频 RMS 参照完成")

    idx4 = [names.index(c) for c in CLS4]
    m4 = np.isin(y, idx4)
    F4 = extract_features(X[m4], subset="extended", axis_features=FEATURE_AXIS)
    y4 = np.array([idx4.index(int(v)) for v in y[m4]])
    rf = RandomForestClassifier(n_estimators=300, random_state=42, n_jobs=N_JOBS).fit(F4, y4)
    print(f"RF(26 维, 胸戴 4 类 {int(m4.sum())} 窗) 训练完成")
    mark("RF 训练完成")

    # ---- CNN 部署模型（7 类）----
    cnn_ready = False
    try:
        import mindspore as ms
        from config import FEATURE_AXIS, RESULT_DIR as _RD
        from src.models import MotionCNN
        pp = np.load(_RD / "cnn_full_preprocess.npz")
        mean, std = pp["mean"], pp["std"]
        net = MotionCNN(len(NAMES7))
        ms.load_checkpoint(str(_RD / "cnn_full.ckpt"), net=net, strict_load=True)
        net.set_train(False)
        cnn_ready = True
        print("CNN 部署模型已加载（7 类）")
        mark("CNN 模型加载完成")
    except Exception as exc:  # noqa: BLE001
        print(f"[跳过 CNN 通路] {exc}")

    rows = []
    files = sorted(data_dir.glob("P*.csv"))
    print(f"\n共 {len(files)} 个文件，逐段评估中...")
    for path in files:
        t, xyz, csv_label, participant, position = read_phone(path)
        raw_label = overrides.get(path.name, csv_label)
        truth = normalize_label(raw_label)
        xyz50 = resample50(t, xyz)
        aligned = align_axes(xyz50)
        W = split_windows(aligned)          # CNN 通路：对齐后（x 轴 = 重力方向）
        W_raw = split_windows(xyz50)        # 特征通路：未对齐（与 09 时间线、12 微调实验一致）
        rms = hp_rms(xyz50)
        ratio = rms / chest_rms[truth] if truth in chest_rms else float("nan")

        row = dict(file=path.name, participant=participant, truth=truth,
                   csv_label=csv_label, position=position,
                   seconds=round(float(t[-1]), 1), windows=len(W),
                   rms=round(rms, 2), rms_ratio=None if np.isnan(ratio) else round(ratio, 2),
                   label_status="类内(4类)" if truth in CLS4 else ("类外" if truth in OUT_OF_SET else "未知"))

        # RF 通路
        if len(W_raw):
            Fp = extract_features(W_raw, subset="extended", axis_features=FEATURE_AXIS)
            proba = rf.predict_proba(Fp)
            pred = [CLS4[i] for i in proba.argmax(axis=1)]
            row["rf"] = path_metrics(pred, proba, truth)
        else:
            row["rf"] = path_metrics([], np.zeros((0, 4)), truth)

        # CNN 通路
        if cnn_ready and len(W):
            Xs = ((W - mean) / std).astype(np.float32)
            logits = net(ms.Tensor(Xs)).asnumpy()
            proba_c = softmax(logits)
            pred_c = [NAMES7[i] for i in proba_c.argmax(axis=1)]
            row["cnn"] = path_metrics(pred_c, proba_c, truth)
        else:
            row["cnn"] = path_metrics([], np.zeros((0, len(NAMES7))), truth)

        # 综合可演示分：两条通路里更好的那条（连续长度 优先，其次置信度）
        best = max(row["rf"]["run_seconds"] * row["rf"]["run_conf"],
                   row["cnn"]["run_seconds"] * row["cnn"]["run_conf"])
        row["score"] = round(float(best), 2)
        rows.append(row)
        print(f"  {path.name}: {truth:<6} 位置={position:<13} "
              f"RF {row['rf']['correct']}/{row['rf']['windows']} 连{row['rf']['run_seconds']:>4}s "
              f"CNN {row['cnn']['correct']}/{row['cnn']['windows']} 连{row['cnn']['run_seconds']:>4}s")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)

    # ---- 清单 CSV ----
    inv_cols = ["file", "participant", "truth", "csv_label", "position", "label_status",
                "seconds", "windows", "rms", "rms_ratio"]
    with open(RESULT_DIR / "phone_inventory.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=inv_cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # ---- 排名 CSV ----
    rank_cols = ["file", "participant", "truth", "position", "windows", "rms_ratio", "score",
                 "rf_correct", "rf_run_s", "rf_run_conf", "rf_vote", "rf_vote_conf",
                 "cnn_correct", "cnn_run_s", "cnn_run_conf", "cnn_vote", "cnn_vote_conf"]
    flat = []
    for r in rows:
        flat.append({
            "file": r["file"], "participant": r["participant"], "truth": r["truth"],
            "position": r["position"], "windows": r["windows"], "rms_ratio": r["rms_ratio"],
            "score": r["score"],
            "rf_correct": r["rf"]["correct"], "rf_run_s": r["rf"]["run_seconds"],
            "rf_run_conf": r["rf"]["run_conf"], "rf_vote": r["rf"]["vote"],
            "rf_vote_conf": r["rf"]["vote_conf"],
            "cnn_correct": r["cnn"]["correct"], "cnn_run_s": r["cnn"]["run_seconds"],
            "cnn_run_conf": r["cnn"]["run_conf"], "cnn_vote": r["cnn"]["vote"],
            "cnn_vote_conf": r["cnn"]["vote_conf"],
        })
    flat.sort(key=lambda d: d["score"], reverse=True)
    with open(RESULT_DIR / "phone_rank.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=rank_cols)
        w.writeheader()
        for d in flat:
            w.writerow(d)

    # ---- 排名 Markdown ----
    lines = ["# 手机数据可演示性排名", "",
             f"数据目录：`{data_dir}`｜文件数 {len(rows)}｜"
             f"评估通路：RF 26 维（胸戴 4 类 {int(m4.sum())} 窗）"
             + ("+ CNN 部署模型（7 类）" if cnn_ready else "（CNN 未加载）"),
             "",
             "> 评分 = 最长连续正确区间(秒) × 该区间平均置信度；只看 4 类内的段。",
             "",
             "| # | 文件 | 被试 | 真实 | 位置 | RF 正确 | RF 连续 | RF 置信 | CNN 正确 | CNN 连续 | RMS比 | 评分 |",
             "|---:|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    rankable = [d for d in flat if d["truth"] in CLS4]
    for i, d in enumerate(rankable, 1):
        lines.append(
            f"| {i} | {d['file']} | {d['participant']} | {d['truth']} | {d['position']} "
            f"| {d['rf_correct']}/{d['windows']} | {d['rf_run_s']:.0f}s | {d['rf_run_conf']:.2f} "
            f"| {d['cnn_correct']}/{d['windows']} | {d['cnn_run_s']:.0f}s "
            f"| {d['rms_ratio'] if d['rms_ratio'] is not None else '—'} | {d['score']:.1f} |")

    # 每类候选：RF 优先（09 时间线走的就是 RF 特征通路），CNN 连续长度并列展示
    lines += ["", "## 每类候选（RF 优先，连续 ≥18s 才列）", ""]
    for c in CLS4:
        cands = [d for d in rankable if d["truth"] == c and d["rf_run_s"] >= 18]
        if not cands:
            lines.append(f"- **{c}**：❌ RF 通路没有连续 ≥18s 的段"
                         f"（该类需补录数据，或演示时改用 CNN 通路）")
            continue
        cands.sort(key=lambda d: (d["rf_run_s"], d["rf_run_conf"]), reverse=True)
        lines.append(f"- **{c}**：")
        for d in cands[:3]:
            dual = "✅ 双通路都过" if d["cnn_run_s"] >= 18 else "—"
            lines.append(f"  - `{d['file']}`（{d['participant']}，{d['position']}）"
                         f" RF {d['rf_correct']}/{d['windows']} 连 {d['rf_run_s']:.0f}s "
                         f"置信 {d['rf_run_conf']:.2f}｜CNN 连 {d['cnn_run_s']:.0f}s｜{dual}")

    # 推荐演示组合：同一被试 + 4 类都有 RF 好段（拼出的长片段才像一段真实连续记录）
    lines += ["", "## 推荐演示组合", ""]
    per_part = {}
    for p in sorted({d["participant"] for d in rankable}):
        picks = {}
        for c in CLS4:
            cands = [d for d in rankable if d["truth"] == c and d["participant"] == p]
            if cands:
                cands.sort(key=lambda d: (d["rf_run_s"], d["rf_run_conf"]), reverse=True)
                picks[c] = cands[0]
        per_part[p] = picks

    best_part, best_min = None, -1.0
    for p, picks in per_part.items():
        if len(picks) == len(CLS4):
            mn = min(v["rf_run_s"] for v in picks.values())
            if mn > best_min:
                best_part, best_min = p, mn

    picked = []
    if best_part:
        picks = per_part[best_part]
        picked = [picks[c] for c in CLS4]
        lines.append(f"**同一被试 `{best_part}`**：4 类齐全，最短连续 {best_min:.0f}s"
                     f"（演示时可以说这是一段连续的日常记录：走路 → 上楼梯 → 骑车 → 跑步）")
        lines.append("")
        for c in CLS4:
            d = picks[c]
            lines.append(f"- {c:<6} `{d['file']}`（{d['position']}）"
                         f" RF {d['rf_correct']}/{d['windows']} 连 {d['rf_run_s']:.0f}s "
                         f"置信 {d['rf_run_conf']:.2f}")
        lines.append("")
        lines.append("拼接命令（时间自动连续）：")
        lines.append("```powershell")
        lines.append("python scripts/09_segment_timeline.py --files " +
                     " ".join(f"\"$PHONE/{picks[c]['file']}\"" for c in CLS4) + " --name demo")
        lines.append("```")
    else:
        lines.append("⚠️ 没有单个被试同时具备 4 类的 RF 好段；演示需跨被试拼接"
                     "（讲的时候要说明这是多段拼接，不是一次连续录制）。")

    out_md = RESULT_DIR / "phone_rank.md"
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n已保存: {RESULT_DIR / 'phone_inventory.csv'}")
    print(f"已保存: {RESULT_DIR / 'phone_rank.csv'}")
    print(f"已保存: {out_md}")
    print("\n== 推荐演示组合 ==")
    if picked:
        print(f"  被试 {best_part}（4 类齐全，最短连续 {best_min:.0f}s）")
        for d in picked:
            print(f"  {d['truth']:<6} {d['file']}  "
                  f"(RF {d['rf_correct']}/{d['windows']} 连 {d['rf_run_s']:.0f}s / 置信 {d['rf_run_conf']:.2f})")
    else:
        print("  没有单个被试 4 类齐全，需跨被试拼接")


if __name__ == "__main__":
    main()
