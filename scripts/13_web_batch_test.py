# -*- coding: utf-8 -*-
"""
用网页服务批量测试组员的手机数据
====================================================
把数据目录下每个 P*.csv 逐段 POST 到本地网页服务的 /api/analyze，收集：
  - 单段识别结论（整段一个答案）+ 置信度
  - 连续识别时间线：段数、各段标签、真实标签的时间覆盖率
  - 运动强度（中位 RMS），用于解释成功/失败

产出：
  outputs/results/web_batch_test.md   可读报告（按类别/位置/被试分组）
  outputs/results/web_batch_test.csv  逐段明细（Excel 可画图）

运行（需先启动 app.py）：
  python app.py --port 8765
  python scripts/13_web_batch_test.py --base http://127.0.0.1:8765
"""
import argparse
import csv
import json
import sys
import urllib.request
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import DATA_DIR, PHONE_DIR, RESULT_DIR, normalize_label
from src.phone import CLS4, OUT_OF_SET, hp_rms, read_phone, resample50

# 模型只有 4 类运动；静止/类外活动不参与准确率统计
EXPECT_OUT_OF_SET = "类外"


def post(base, path, payload, timeout=300):
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode("utf-8"),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def coverage(segments, truth, duration):
    """真实标签在时间线上被覆盖的时长占比（重叠时长累计 / 总时长）"""
    if duration <= 0:
        return 0.0
    cov = 0.0
    for s in segments:
        if s["label"] != truth:
            continue
        lo, hi = max(0.0, s["start_s"]), min(duration, s["end_s"])
        if hi > lo:
            cov += hi - lo
    return min(1.0, cov / duration)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8765")
    ap.add_argument("--data-dir", default=str(PHONE_DIR))
    args = ap.parse_args()
    base = args.base.rstrip("/")

    overrides = {}
    lf = DATA_DIR / "phone_labels.json"
    if lf.exists():
        overrides = {k: v for k, v in json.loads(lf.read_text(encoding="utf-8")).items()
                     if not k.startswith("_")}

    rows = []
    files = sorted(Path(args.data_dir).glob("P*.csv"))
    print(f"共 {len(files)} 段，开始逐段请求网页服务…")
    for i, path in enumerate(files, 1):
        text = path.read_text(encoding="utf-8")
        # 先用 csv 读首行拿 label / participant / position，再决定"真实活动"
        import io
        first = next(iter(csv.DictReader(io.StringIO(text.lstrip("\ufeff")))), {})
        participant = (first.get("participant") or "").strip()
        pos = (first.get("position") or "").strip()
        truth_raw = overrides.get(path.name) or (first.get("label") or "").strip()
        truth = normalize_label(truth_raw)
        expect = EXPECT_OUT_OF_SET if truth in OUT_OF_SET else truth

        tl = post(base, "/api/analyze", {"mode": "timeline", "csv": text})
        # 单段结论直接取 timeline 的判定（<60 秒的录音服务端已按单段处理），
        # 不再单独调 mode=segment，避免两个口径不一致
        sg = dict(label=(tl["segments"][0]["label"] if tl.get("single_mode") and tl["segments"] else ""),
                  confidence=(tl["segments"][0]["confidence"] if tl.get("single_mode") and tl["segments"] else 0.0))

        segs = tl["segments"]
        dur = float(tl["duration"])
        # 运动强度本地计算（接口不返回 rms，避免依赖服务端字段）
        meta = read_phone(path)
        med_rms = hp_rms(resample50(meta["t"], meta["xyz"]))
        # 时间线主导 = 覆盖时长最长的标签
        share = {}
        for s in segs:
            share[s["label"]] = share.get(s["label"], 0.0) + max(0.0, s["end_s"] - s["start_s"])
        dom = max(share, key=share.get) if share else ""

        rows.append(dict(
            file=path.name, participant=participant,
            truth=truth, expect=expect, position=pos, duration=round(dur, 1),
            med_rms=round(med_rms, 2),
            seg_label=sg.get("label", ""), seg_conf=sg.get("confidence", 0.0),
            seg_ok=(None if expect == EXPECT_OUT_OF_SET else (sg.get("label") == expect)),
            n_segs=len(segs),
            timeline=" / ".join(f"{s['start_s']:.0f}-{s['end_s']:.0f}s {s['label']}"
                                f"({s['confidence']:.2f})" for s in segs),
            dom=dom, dom_ok=(None if expect == EXPECT_OUT_OF_SET else (dom == expect)),
            cover=round(coverage(segs, expect, dur), 3),
        ))
        print(f"  [{i}/{len(files)}] {path.name[:44]:<44} 真实={truth:<7} "
              f"单段={sg.get('label',''):<7}({sg.get('confidence',0):.2f}) 段数={len(segs)}")

    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    with open(RESULT_DIR / "web_batch_test.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow(r)

    # ---------- 汇总 ----------
    act = [r for r in rows if r["expect"] != EXPECT_OUT_OF_SET]
    rest = [r for r in rows if r["expect"] == EXPECT_OUT_OF_SET]

    def pct(a, b):
        return f"{a}/{b} ({a / b:.0%})" if b else "—"

    L = ["# 网页端批量测试结果（组员手机数据）", "",
         f"服务：`{base}`｜数据：`{args.data_dir}`｜共 {len(rows)} 段",
         "",
         "> 每段都走完整链路：重采样 50Hz → 3 秒窗/1 秒步 → 26 维特征 → RF → "
         "静止强度规则 → 平滑 → 合并短段。",
         ""]

    L += ["## 1. 总体", "",
          "| 指标 | 结果 |", "|---|---:|",
          f"| 运动段：单段结论正确 | {pct(sum(r['seg_ok'] for r in act), len(act))} |",
          f"| 运动段：时间线主导标签正确 | {pct(sum(r['dom_ok'] for r in act), len(act))} |",
          f"| 运动段：真实标签的时间覆盖率 | 平均 {np.mean([r['cover'] for r in act]):.0%}"
          f"（中位 {np.median([r['cover'] for r in act]):.0%}） |",
          f"| 类外段（静止）：模型会误判为某个运动，不参与准确率 | {len(rest)} 段 |",
          ""]

    L += ["## 2. 按活动类别", "",
          "| 类别 | 段数 | 单段正确 | 时间线主导正确 | 覆盖率均值 |",
          "|---|---:|---:|---:|---:|"]
    for c in CLS4:
        sub = [r for r in act if r["truth"] == c]
        if not sub:
            continue
        L.append(f"| {c} | {len(sub)} | {pct(sum(r['seg_ok'] for r in sub), len(sub))} "
                 f"| {pct(sum(r['dom_ok'] for r in sub), len(sub))} "
                 f"| {np.mean([r['cover'] for r in sub]):.0%} |")
    L.append("")

    L += ["## 3. 按佩戴位置", "",
          "| 位置 | 段数 | 单段正确 | 覆盖率均值 | 中位 RMS |",
          "|---|---:|---:|---:|---:|"]
    for pos in sorted({r["position"] for r in act}):
        sub = [r for r in act if r["position"] == pos]
        L.append(f"| {pos or '—'} | {len(sub)} | {pct(sum(r['seg_ok'] for r in sub), len(sub))} "
                 f"| {np.mean([r['cover'] for r in sub]):.0%} "
                 f"| {np.median([r['med_rms'] for r in sub]):.2f} |")
    L.append("")

    L += ["## 4. 按被试", "",
          "| 被试 | 段数 | 单段正确 | 时间线主导正确 |",
          "|---|---:|---:|---:|"]
    for p in sorted({r["participant"] for r in act}):
        sub = [r for r in act if r["participant"] == p]
        L.append(f"| {p} | {len(sub)} | {pct(sum(r['seg_ok'] for r in sub), len(sub))} "
                 f"| {pct(sum(r['dom_ok'] for r in sub), len(sub))} |")
    L.append("")

    L += ["## 5. 逐段明细", "",
          "| 文件 | 被试 | 真实 | 位置 | RMS | 单段结论 | 时间线 | 覆盖率 |",
          "|---|---|---|---|---:|---|---|---:|"]
    for r in sorted(rows, key=lambda r: (r["truth"], r["participant"], r["file"])):
        mark = "✅" if r["seg_ok"] else f"❌({r['seg_label']})"
        L.append(f"| {r['file'][:42]}… | {r['participant']} | {r['truth']} | {r['position']} "
                 f"| {r['med_rms']:.2f} | {mark} | {r['timeline'][:60]} | {r['cover']:.0%} |")
    L.append("")

    fails = [r for r in rows if not r["seg_ok"]]
    if fails:
        L += ["## 6. 失败清单（按 RMS 从低到高：强度不足多半是物理原因）", "",
              "| 文件 | 真实 | 位置 | RMS | 被判成 |", "|---|---|---|---:|---|"]
        for r in sorted(fails, key=lambda r: r["med_rms"]):
            L.append(f"| {r['file'][:42]}… | {r['truth']} | {r['position']} "
                     f"| {r['med_rms']:.2f} | {r['seg_label']} |")
        L.append("")

    out = RESULT_DIR / "web_batch_test.md"
    out.write_text("\n".join(L) + "\n", encoding="utf-8")
    print(f"\n已保存: {out}")
    print(f"已保存: {RESULT_DIR / 'web_batch_test.csv'}")
    print(f"\n运动段单段正确率: {sum(r['seg_ok'] for r in act)}/{len(act)}"
          f"  时间线主导正确: {sum(r['dom_ok'] for r in act)}/{len(act)}"
          f"  类外段（静止）: {len(rest)} 段（当前版本会误判为运动）")


if __name__ == "__main__":
    main()
