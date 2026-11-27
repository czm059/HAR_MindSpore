# -*- coding: utf-8 -*-
"""
个性化模型：按「被试 × 类别」留出封存集，训练并用封存集评估
====================================================
目的：把「收集到的手机数据加入训练」这件事做成可交付的东西——
训练一个模型、留一份永不参与的考卷、把两套数字摆在一起。

划分规则（确定性、可复现，不靠手动挑）：
    对每个「被试 × 类别」组合，按文件名排序取第一段作为**封存考卷**，
    其余全部作为**训练数据**。P03 没有骑车，所以封存 15 段、训练 37 段。

三组对照：
    A 通用模型    ：只用胸戴 798 窗训练            -> 考卷上的「新数据」表现
    B 个性化模型  ：胸戴 + 37 段手机训练           -> 考卷上的「校准后」表现
    C 全量模型（反面教材）：胸戴 + 52 段（含考卷）  -> 考卷上的「背答案」表现，
                    用来演示「不能拿参与训练的数据当考卷」

产出：
    outputs/results/personalized_split.md / .csv
    outputs/models/personalized_rf.joblib      （可直接给 app 用）
    outputs/models/personalized_manifest.json  （训练/封存清单 + 特征配置）

运行：python scripts/18_personalized_split.py
"""
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import (FEATURE_AXIS, INFER_STRIDE_S, INFER_WINDOW_S, N_JOBS, OUTPUT_DIR,
                    PHONE_DIR, RESULT_DIR, SEED)
from src.dataset import load_raw_windows
from src.features import extract_features
from src.phone import CLS4, load_phone_dir_windows


def chest_4class():
    X, y, _, names = load_raw_windows()
    idx4 = [names.index(c) for c in CLS4]
    m = np.isin(y, idx4)
    return X[m], np.array([idx4.index(int(v)) for v in y[m]])


def feat(W):
    return extract_features(W, subset="extended", axis_features=FEATURE_AXIS)


def vote(pred):
    uniq, cnt = np.unique(pred, return_counts=True)
    return int(uniq[int(cnt.argmax())])


def split(segs):
    """每个「被试 × 类别」留第一段（按文件名）作封存，其余训练"""
    by_key = {}
    for s in segs:
        by_key.setdefault((s["participant"], s["label"]), []).append(s)
    held, train = [], []
    for key, group in by_key.items():
        group.sort(key=lambda s: s["name"])
        held.append(group[0])
        train.extend(group[1:])
    return train, held


def evaluate(rf, segs):
    """返回逐段结果 + 汇总"""
    rows, win_ok, win_n = [], 0, 0
    for s in segs:
        proba = rf.predict_proba(s["F"])
        pred = proba.argmax(axis=1)
        v = vote(pred)
        ok = v == s["y"]
        rows.append(dict(name=s["name"], participant=s["participant"], label=s["label"],
                         position=s["position"], windows=len(pred),
                         correct=int((pred == s["y"]).sum()), vote=CLS4[v], vote_ok=bool(ok)))
        win_ok += int((pred == s["y"]).sum())
        win_n += len(pred)
    seg_ok = sum(r["vote_ok"] for r in rows)
    return rows, dict(segs=len(rows), seg_ok=seg_ok,
                      seg_acc=seg_ok / max(len(rows), 1),
                      win_ok=win_ok, win_n=win_n,
                      win_acc=win_ok / max(win_n, 1))


def breakdown(rows, key):
    out = {}
    for r in rows:
        k = r[key]
        d = out.setdefault(k, [0, 0])
        d[0] += int(r["vote_ok"])
        d[1] += 1
    return out


def main():
    Xc, yc = chest_4class()
    Fc = feat(Xc)

    segs = []
    for meta, w_raw, _ in load_phone_dir_windows(PHONE_DIR, INFER_WINDOW_S, INFER_STRIDE_S):
        segs.append(dict(name=meta["path"].name, participant=meta["participant"],
                         label=meta["label"], position=meta["position"],
                         y=CLS4.index(meta["label"]), F=feat(w_raw)))
    train, held = split(segs)
    print(f"手机共 {len(segs)} 段 -> 训练 {len(train)} 段 / 封存 {len(held)} 段")

    def make(seg_list):
        F = np.concatenate([Fc] + [s["F"] for s in seg_list]) if seg_list else Fc
        y = np.concatenate([yc] + [np.full(len(s["F"]), s["y"]) for s in seg_list]) if seg_list else yc
        return RandomForestClassifier(n_estimators=300, random_state=SEED,
                                      n_jobs=N_JOBS).fit(F, y)

    models = {
        "A 通用模型（只用胸戴）": make([]),
        "B 个性化模型（胸戴+37段）": make(train),
        "C 全量模型（含考卷，反面教材）": make(train + held),
    }

    results = {}
    for name, rf in models.items():
        rows, summ = evaluate(rf, held)
        results[name] = (rows, summ)
        print(f"  {name:<22} 段级 {summ['seg_ok']}/{summ['segs']} ({summ['seg_acc']:.0%})  "
              f"逐窗 {summ['win_acc']:.1%}")

    # ---------- 输出 ----------
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "models").mkdir(parents=True, exist_ok=True)

    label_to_idx = {c: i for i, c in enumerate(CLS4)}
    manifest = dict(
        feature_axis=FEATURE_AXIS,
        feature_dim=int(Fc.shape[1]),
        classes=CLS4,
        n_chest_windows=int(len(yc)),
        train_files=[s["name"] for s in train],
        holdout_files=[s["name"] for s in held],
        split_rule="每个被试×类别按文件名排序取第一段作封存",
    )
    (OUTPUT_DIR / "models" / "personalized_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    joblib.dump(models["B 个性化模型（胸戴+37段）"],
                OUTPUT_DIR / "models" / "personalized_rf.joblib")

    with open(RESULT_DIR / "personalized_split.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["model", "name", "participant", "label", "position",
                                          "windows", "correct", "vote", "vote_ok"])
        w.writeheader()
        for name, (rows, _) in results.items():
            for r in rows:
                w.writerow({"model": name, **r})

    L = ["# 个性化模型：训练 / 封存划分与效果", "",
         f"手机 {len(segs)} 段（4 类）｜胸戴 {len(yc)} 窗｜特征 {Fc.shape[1]} 维"
         f"（FEATURE_AXIS={FEATURE_AXIS}）",
         "",
         f"**划分**：每个「被试 × 类别」留一段做封存考卷（按文件名排序取第一个），"
         f"共 **训练 {len(train)} 段 / 封存 {len(held)} 段**。"
         "P03 没有骑车，故封存 15 段。",
         "",
         "## 1. 三组对照（都在封存考卷上评估）", "",
         "| 模型 | 训练数据 | 段级正确 | 逐窗正确 | 说明 |",
         "|---|---|---:|---:|---|"]
    desc = {
        "A 通用模型（只用胸戴）": "胸戴 798 窗",
        "B 个性化模型（胸戴+37段）": f"胸戴 + 手机 {len(train)} 段",
        "C 全量模型（含考卷，反面教材）": f"胸戴 + 手机 {len(segs)} 段（含考卷）",
    }
    note = {
        "A 通用模型（只用胸戴）": "新用户直接上手",
        "B 个性化模型（胸戴+37段）": "**推荐交付**：校准后的真实水平",
        "C 全量模型（含考卷，反面教材）": "考卷参与了训练，数字虚高，**不可上报**",
    }
    for name, (rows, summ) in results.items():
        L.append(f"| {name} | {desc[name]} | {summ['seg_ok']}/{summ['segs']} "
                 f"({summ['seg_acc']:.0%}) | {summ['win_acc']:.1%} | {note[name]} |")

    L += ["", "**怎么读**：A→B 是「用收集到的数据做个性化校准」的真实收益；"
          "C 比 B 高出来的部分，就是「拿考卷训练」这种作弊带来的虚假提升。", ""]

    L += ["## 2. 个性化模型（B）在封存集上的分类别表现", "",
          "| 类别 | 正确/总数 | 准确率 |", "|---|---:|---:|"]
    rows_b = results["B 个性化模型（胸戴+37段）"][0]
    for c in CLS4:
        sub = [r for r in rows_b if r["label"] == c]
        if sub:
            ok = sum(r["vote_ok"] for r in sub)
            L.append(f"| {c} | {ok}/{len(sub)} | {ok / len(sub):.0%} |")

    L += ["", "## 3. 按位置", "", "| 位置 | 正确/总数 | 准确率 |", "|---|---:|---:|"]
    for p, (ok, n) in sorted(breakdown(rows_b, "position").items()):
        L.append(f"| {p or '—'} | {ok}/{n} | {ok / n:.0%} |")

    L += ["", "## 4. 按被试", "", "| 被试 | 正确/总数 | 准确率 |", "|---|---:|---:|"]
    for p, (ok, n) in sorted(breakdown(rows_b, "participant").items()):
        L.append(f"| {p} | {ok}/{n} | {ok / n:.0%} |")

    L += ["", "## 5. 封存集逐段明细（个性化模型）", "",
          "| 文件 | 被试 | 真实 | 位置 | 窗正确 | 结论 |", "|---|---|---|---|---:|---|"]
    for r in rows_b:
        tag = "✅" if r["vote_ok"] else f"❌({r['vote']})"
        L.append(f"| {r['name'][:44]}… | {r['participant']} | {r['label']} | {r['position']} "
                 f"| {r['correct']}/{r['windows']} | {tag} |")

    L += ["", "## 6. 固化下来的东西", "",
          "- `outputs/models/personalized_rf.joblib`：个性化模型（可直接给网页/脚本用）",
          "- `outputs/models/personalized_manifest.json`：特征配置 + 训练/封存清单",
          "- 以后每次加新数据：**先用这份封存集测**，再决定是否并入训练", ""]

    out = RESULT_DIR / "personalized_split.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n已保存: {out}")
    print(f"已保存: {OUTPUT_DIR / 'models' / 'personalized_rf.joblib'}")
    print(f"已保存: {OUTPUT_DIR / 'models' / 'personalized_manifest.json'}")


if __name__ == "__main__":
    main()
