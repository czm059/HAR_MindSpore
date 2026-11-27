# -*- coding: utf-8 -*-
"""
混合活动录音的合成测试
====================================================
用真实手机数据首尾拼接，人工造出「一段录音里有多个活动」的输入，
验证两件事：
  1. 能不能把混合录音拆成多段（而不是压成一个结论）；
  2. 拆出来的活动顺序与边界是否可信。

产出：outputs/results/mixed_synth.md
运行：python scripts/23_mixed_synth_test.py   （需先启动 app.py）
"""
import json
import pathlib
import sys
import urllib.request

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from config import PHONE_DIR, RATE, RESULT_DIR
from src.phone import read_phone, resample50

BASE = "http://127.0.0.1:8000"

WALK = "P02_walk_front_pocket_2026-11-25T14-03-58-411Z.csv"
STAIRS = "P02_stairs_front_pocket_2026-11-25T14-19-43-718Z.csv"
BIKE = "P02_bike_bag_other_2026-11-25T14-15-56-917Z.csv"
JOG = "P02_run_front_pocket_2026-11-27T10-23-28-740Z.csv"

CASES = [
    ("24 秒：12s 走路 + 12s 骑车（很短）", [(WALK, 12), (BIKE, 12)]),
    ("30 秒：15s 走路 + 15s 骑车", [(WALK, 15), (BIKE, 15)]),
    ("45 秒：20s 走路 + 25s 上楼梯（相似对）", [(WALK, 20), (STAIRS, 25)]),
    ("40 秒：20s 骑车 + 20s 跑步（都快，易混）", [(BIKE, 20), (JOG, 20)]),
    ("60 秒：20s 走路 + 20s 骑车 + 20s 跑步", [(WALK, 20), (BIKE, 20), (JOG, 20)]),
    ("90 秒：30s 走路 + 30s 上楼梯 + 30s 骑车", [(WALK, 30), (STAIRS, 30), (BIKE, 30)]),
    ("30 秒：纯走路（对照，应只给一个结论）", [(WALK, 30)]),
]


def load(name, seconds):
    meta = read_phone(PHONE_DIR / name)
    xyz = resample50(meta["t"], meta["xyz"])
    return xyz[: int(seconds * RATE)], meta["label"]


def to_csv(parts):
    rows = ["t,x,y,z"]
    t = 0.0
    for xyz in parts:
        for i in range(len(xyz)):
            rows.append(f"{t:.3f},{xyz[i,0]:.5f},{xyz[i,1]:.5f},{xyz[i,2]:.5f}")
            t += 1 / RATE
    return "\n".join(rows)


def analyze(csv_text):
    req = urllib.request.Request(BASE + "/api/analyze",
                                 data=json.dumps({"mode": "timeline", "csv": csv_text}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read().decode())


def main():
    lines = ["# 混合活动录音合成测试", "",
             "用真实手机数据首尾拼接造出多活动输入，检验分段能力。",
             "「期望」是拼接时各段的活动与时长；「边界误差」= 输出边界 − 真实边界（秒）。", ""]
    total_ok = 0
    for title, parts in CASES:
        arrays, expect = [], []
        for name, sec in parts:
            xyz, label = load(name, sec)
            arrays.append(xyz)
            expect.append((label, sec))
        r = analyze(to_csv(arrays))
        segs = r["segments"]
        total = sum(len(a) for a in arrays) / RATE

        # 期望序列 vs 输出序列
        exp_seq = [e[0] for e in expect]
        got_seq = [s["label"] for s in segs]
        seq_ok = exp_seq == got_seq
        total_ok += int(seq_ok)

        # 边界误差
        exp_bounds, t = [], 0.0
        for _, sec in expect[:-1]:
            t += sec
            exp_bounds.append(t)
        got_bounds = [s["end_s"] for s in segs[:-1]]
        errs = [round(g - e, 1) for g, e in zip(got_bounds, exp_bounds)] if seq_ok else []

        lines.append(f"## {title}")
        lines.append("")
        lines.append(f"- 实际总长 {total:.0f} 秒；期望：`{' → '.join(f'{l}({s:g}s)' for l, s in expect)}`")
        lines.append(f"- 输出：`{' → '.join(got_seq) or '—'}`（{len(segs)} 段，"
                     f"single_mode={r.get('single_mode')}）"
                     + ("　✅ 序列正确" if seq_ok else "　❌ 序列不符"))
        if errs:
            lines.append(f"- 边界误差：{errs} 秒（绝对值平均 {sum(abs(e) for e in errs)/len(errs):.1f} 秒）")
        lines.append("")
        for s in segs:
            lines.append(f"    {s['start_mmss']:>5} – {s['end_mmss']:<5} {s['label']:<7} "
                         f"置信度 {s['confidence']:.2f}")
        lines.append("")

    lines.insert(4, f"**活动序列正确：{total_ok}/{len(CASES)} 组**\n")
    RESULT_DIR.mkdir(parents=True, exist_ok=True)
    out = RESULT_DIR / "mixed_synth.md"
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"活动序列正确 {total_ok}/{len(CASES)}")
    print(f"已保存: {out}")


if __name__ == "__main__":
    main()
