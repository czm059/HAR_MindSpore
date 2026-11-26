# -*- coding: utf-8 -*-
"""
生成自包含的演示网页（单文件 HTML，离线可开）
====================================================
把两件事放进同一个页面：

  模式 A 单段识别：一个 30 秒 CSV -> 这段是什么活动（段级多数投票 + 置信度），
                   并列出 RF / CNN 两条通路的逐窗投票明细
  模式 B 连续识别：一段长 CSV -> 彩色色块时间线 + 置信度曲线 + 时间段表 + 播放扫线

数据来源：
  outputs/results/timeline_<name>.json   （scripts/09 产出：时间段 + 逐窗明细）
  outputs/results/phone_rank.csv         （scripts/10 产出：单段识别指标）
  --files 传入拼接用的原始 CSV（用于画三轴波形）

产物：
  outputs/web/<name>.html   —— 不连网、不依赖 CDN，双击即开

运行：
  python scripts/11_build_page.py --files a.csv b.csv c.csv d.csv --name demo
  python scripts/11_build_page.py --timeline outputs/results/timeline_demo.json \
         --files ... --name demo
"""
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import OUTPUT_DIR, PHONE_DIR, RATE, RESULT_DIR, WINDOW

CLS4 = ["walk", "stairs", "bike", "jog"]
COLORS = {"walk": "#4c9be8", "stairs": "#f5a623", "bike": "#7ed321", "jog": "#d0021b"}
CN_COLORS = {"walk": "走", "stairs": "楼梯", "bike": "骑车", "jog": "跑"}


# ---------- 读信号（与 09 一致的处理链，仅用于画图） ----------
def load_csv_signal(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    t = np.array([float(r["time_s"]) for r in rows])
    xyz = np.array([[float(r["ax_m_s2"]), float(r["ay_m_s2"]), float(r["az_m_s2"])]
                    for r in rows])
    label = (rows[0].get("label") or "").strip()
    participant = (rows[0].get("participant") or "").strip()
    position = (rows[0].get("position") or "").strip()
    return t, xyz, label, participant, position


def resample50(t, xyz):
    t_new = np.arange(0.0, t[-1] + 1e-9, 1.0 / RATE)
    return np.stack([np.interp(t_new, t, xyz[:, c]) for c in range(3)], axis=1).astype(np.float32)


def load_long(paths):
    """多个 CSV 拼成连续 50Hz 信号，返回 (xyz (T,3), 每段的起止秒)"""
    chunks, bounds, t_cursor = [], [], 0.0
    for p in paths:
        t, xyz, *_ = load_csv_signal(Path(p))
        seg = resample50(t, xyz)
        chunks.append(seg)
        bounds.append((round(t_cursor, 1), round(t_cursor + float(t[-1]), 1)))
        t_cursor += float(t[-1])
    return np.concatenate(chunks, axis=0), bounds, t_cursor


def downsample(xyz, max_points=900):
    """降采样到 ~max_points 个点，保留波形形态（用于前端绘制）"""
    step = max(1, len(xyz) // max_points)
    return xyz[::step], step / RATE


# ---------- 单段识别卡片 ----------
def load_cards(timeline_files):
    """从 phone_rank.csv 里取这些文件的单段识别指标"""
    p = RESULT_DIR / "phone_rank.csv"
    if not p.exists():
        return []
    with open(p, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    by_name = {r["file"]: r for r in rows}
    cards = []
    for fn in timeline_files:
        r = by_name.get(fn)
        if not r:
            continue
        cards.append({
            "file": fn,
            "participant": r.get("participant", ""),
            "truth": r.get("truth", ""),
            "position": r.get("position", ""),
            "windows": int(float(r.get("windows") or 0)),
            "rms_ratio": r.get("rms_ratio"),
            "rf_correct": int(float(r.get("rf_correct") or 0)),
            "rf_vote": r.get("rf_vote", ""),
            "rf_vote_conf": r.get("rf_vote_conf", ""),
            "cnn_correct": int(float(r.get("cnn_correct") or 0)),
            "cnn_vote": r.get("cnn_vote", ""),
            "cnn_vote_conf": r.get("cnn_vote_conf", ""),
        })
    return cards


HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --bg:#0f1420; --card:#182033; --fg:#e8eefc; --muted:#8c9ab3;
          --walk:#4c9be8; --stairs:#f5a623; --bike:#7ed321; --jog:#d0021b; }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
         font-family:"Segoe UI","Microsoft YaHei",system-ui,sans-serif; }
  .wrap { max-width:1180px; margin:0 auto; padding:28px 20px 60px; }
  h1 { font-size:23px; margin:0 0 6px; }
  .sub { color:var(--muted); font-size:13.5px; line-height:1.6; margin-bottom:22px; }
  .card { background:var(--card); border:1px solid #253049; border-radius:12px;
          padding:18px 20px; margin-bottom:20px; }
  .card h2 { font-size:16px; margin:0 0 4px; }
  .hint { color:var(--muted); font-size:12.5px; margin:6px 0 14px; line-height:1.6; }
  .badge { display:inline-block; padding:1px 8px; border-radius:999px; font-size:11.5px;
           border:1px solid #33415e; color:var(--muted); margin-left:6px; }
  canvas { width:100%; display:block; border-radius:8px; background:#0b101a; }
  /* 必须锁死 CSS 高度：canvas 的 height 属性会被 fit() 按 dpr 改写，
     若 CSS 高度为 auto，每重绘一次元素高度就会被撑大一倍 */
  #wave { height:230px; }
  #tl { height:86px; margin-top:10px; }
  #conf { height:96px; margin-top:10px; }

  /* 单段识别 */
  .cards { display:grid; grid-template-columns:repeat(auto-fit,minmax(250px,1fr)); gap:14px; }
  .sc { background:#131b2b; border:1px solid #253049; border-radius:10px; padding:14px; }
  .sc .top { display:flex; justify-content:space-between; align-items:baseline; gap:8px; }
  .sc .truth { font-size:11.5px; color:var(--muted); }
  .sc .verdict { font-size:26px; font-weight:600; margin:6px 0 2px; letter-spacing:.5px; }
  .sc .conf { font-size:12px; color:var(--muted); }
  .sc .fname { font-size:10.5px; color:#5f6d86; margin-top:8px; word-break:break-all; }
  .bars { display:flex; gap:3px; margin:10px 0 6px; }
  .bars i { flex:1; height:14px; border-radius:3px; background:#2a3550; display:block; }
  .bars i.ok { background:#28a745; }
  .bars i.bad { background:#c0392b; }
  .rowline { display:flex; justify-content:space-between; font-size:11.5px;
             color:var(--muted); margin-top:3px; }

  /* 时间线 */
  .legend { display:flex; gap:16px; flex-wrap:wrap; font-size:12.5px; margin:10px 0 0; color:var(--muted); }
  .legend span.dot { display:inline-block; width:11px; height:11px; border-radius:3px; margin-right:5px; }
  .controls { display:flex; align-items:center; gap:12px; margin:12px 0 0; }
  button { background:#24304a; color:var(--fg); border:1px solid #33415e;
           border-radius:8px; padding:7px 16px; font-size:13px; cursor:pointer; }
  button:hover { background:#2d3a58; }
  .readout { font-size:13px; color:var(--muted); }
  .readout b { color:var(--fg); font-size:15px; }
  table { width:100%; border-collapse:collapse; font-size:12.8px; margin-top:14px; }
  th, td { text-align:left; padding:7px 8px; border-bottom:1px solid #222c42; }
  th { color:var(--muted); font-weight:500; }
  td.num { text-align:right; font-variant-numeric:tabular-nums; }
  .foot { color:#5f6d86; font-size:11.5px; line-height:1.7; margin-top:8px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>__TITLE__</h1>
  <div class="sub">__SUBTITLE__</div>

  <div class="card">
    <h2>模式 A · 单段识别（一段 30 秒 → 一个活动）</h2>
    <div class="hint">
      输入一段单一活动的手机加速度记录（3 秒切窗，共 10 窗）。每条通路各自给出逐窗判断，
      再做<b>段级多数投票</b>得到最终结论与置信度。下方 10 个小方块是该段的逐窗投票明细（绿=与真实标签一致）。
    </div>
    <div class="cards" id="cards"></div>
    <div class="foot">
      RF = 26 维模值特征 + 随机森林（胸戴 4 类部署集训练，与连续识别同一套模型）｜
      CNN = MindSpore 1D-CNN 部署模型（胸戴 7 类训练，原始波形输入）。
    </div>
    <div class="foot" id="cnnfoot" style="color:#4a576e">
      注：CNN 在手机数据上大部分判错，这本身是结论——原始波形通路对设备差异敏感，
      而方位不变的模值特征通路更抗跨设备；两条通路并列展示即为此对照。
    </div>
  </div>

  <div class="card">
    <h2>模式 B · 连续识别（长 CSV → 活动时间线）</h2>
    <div class="hint">
      滑动窗口（3 秒窗 / 1 秒步长）逐窗预测 → ±1 窗多数投票平滑 → 连续同标签合并为时间段。
      上图：三轴原始加速度；中图：活动色块时间线；下图：逐窗置信度。
      边界会滞后约 2~5 秒，这是 3 秒窗口的固有分辨率。
    </div>
    <canvas id="wave"></canvas>
    <canvas id="tl"></canvas>
    <canvas id="conf"></canvas>
    <div class="legend" id="legend"></div>
    <div class="controls">
      <button id="play">▶ 播放</button>
      <div class="readout" id="readout">把鼠标移到图上，或点播放</div>
    </div>
    <table id="segs"></table>
    <div class="foot">__FOOTNOTE__</div>
  </div>
</div>

<script>
const DATA = __DATA__;

const COLORS = DATA.colors;
const CN = DATA.cn;

/* ---------- 单段识别卡片 ---------- */
(function renderCards() {
  const host = document.getElementById('cards');
  if (!DATA.cards.length) {
    host.innerHTML = '<div class="hint">没有单段识别数据（先跑 scripts/10_phone_rank.py）</div>';
    return;
  }
  for (const c of DATA.cards) {
    const ok = c.rf_vote === c.truth;
    const div = document.createElement('div');
    div.className = 'sc';
    let bars = '';
    for (let i = 0; i < c.windows; i++) bars += (i < c.rf_correct ? '<i class="ok"></i>' : '<i class="bad"></i>');
    div.innerHTML =
      '<div class="top"><div class="truth">真实：' + c.truth + '　窗口 ' + c.windows + '</div>' +
      '<div class="truth">' + c.position + '</div></div>' +
      '<div class="verdict" style="color:' + (COLORS[c.rf_vote] || '#e8eefc') + '">' +
        (CN[c.rf_vote] || c.rf_vote) + (ok ? '' : ' ⚠') + '</div>' +
      '<div class="conf">RF 投票置信度 ' + c.rf_vote_conf + '　·　' + c.rf_correct + '/' + c.windows + ' 窗正确</div>' +
      '<div class="bars">' + bars + '</div>' +
      (DATA.show_cnn
        ? '<div class="rowline"><span>CNN 独立结论</span><span>' + (CN[c.cnn_vote] || c.cnn_vote) +
          '（' + c.cnn_vote_conf + '，' + c.cnn_correct + '/' + c.windows + '）</span></div>'
        : '') +
      '<div class="fname">' + c.file + '</div>';
    host.appendChild(div);
  }
})();

/* ---------- 图例 ---------- */
(function renderLegend() {
  const host = document.getElementById('legend');
  for (const k of DATA.labels) {
    const s = document.createElement('span');
    s.innerHTML = '<span class="dot" style="background:' + COLORS[k] + '"></span>' + CN[k];
    host.appendChild(s);
  }
})();

/* ---------- 时间线渲染 ---------- */
const D = DATA.timeline;
const W = DATA.wave;
let playT = null;

function fit(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.clientWidth, h = canvas.clientHeight;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  return { ctx, w, h };
}

function xOf(t, w, pad) { return pad.l + (t / D.duration) * (w - pad.l - pad.r); }

function drawWave() {
  const cv = document.getElementById('wave');
  const { ctx, w, h } = fit(cv);
  const pad = { l: 46, r: 12, t: 12, b: 22 };
  ctx.clearRect(0, 0, w, h);
  const n = W.ax.length;
  const axes = [W.ax, W.ay, W.az], names = ['x (重力轴)', 'y', 'z'];
  const rowH = (h - pad.t - pad.b) / 3;
  ctx.font = '11px system-ui';
  ctx.strokeStyle = '#1b2438'; ctx.fillStyle = '#5f6d86';
  for (let i = 0; i < 3; i++) {
    const mid = pad.t + rowH * (i + 0.5);
    ctx.beginPath(); ctx.moveTo(pad.l, mid); ctx.lineTo(w - pad.r, mid); ctx.stroke();
    ctx.fillText(names[i], 6, mid + 4);
  }
  const cols = ['#6ea8fe', '#7ed321', '#f5a623'];
  // 每个轴独立缩放：重力轴量级 ~9.8，y/z 只有 ~1~2，统一量程会把后两者压成直线
  axes.forEach((a, ai) => {
    let alo = Infinity, ahi = -Infinity;
    for (const v of a) { if (v < alo) alo = v; if (v > ahi) ahi = v; }
    const mid = (alo + ahi) / 2;
    const scale = (rowH * 0.42) / Math.max(ahi - alo, 1e-6);
    const base = pad.t + rowH * (ai + 0.5);
    ctx.beginPath();
    for (let i = 0; i < n; i++) {
      const x = pad.l + (i / (n - 1)) * (w - pad.l - pad.r);
      const y = base - (a[i] - mid) * scale;
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    }
    ctx.strokeStyle = cols[ai]; ctx.lineWidth = 0.9; ctx.stroke();
  });
  // 时间刻度
  ctx.fillStyle = '#5f6d86'; ctx.font = '11px system-ui';
  const stepS = D.duration > 120 ? 30 : 20;
  for (let s = 0; s <= D.duration; s += stepS) {
    const x = xOf(s, w, pad);
    ctx.fillText(s + 's', x - 8, h - 6);
  }
}

function drawTimeline() {
  const cv = document.getElementById('tl');
  const { ctx, w, h } = fit(cv);
  const pad = { l: 46, r: 12, t: 10, b: 10 };
  ctx.clearRect(0, 0, w, h);
  for (const s of D.segments) {
    const x0 = xOf(s.start_s, w, pad), x1 = xOf(s.end_s, w, pad);
    ctx.fillStyle = COLORS[s.label] || '#666';
    ctx.globalAlpha = (playT !== null && playT >= s.start_s && playT < s.end_s) ? 1.0 : 0.86;
    ctx.fillRect(x0, pad.t, Math.max(x1 - x0, 1), h - pad.t - pad.b);
    ctx.globalAlpha = 1;
    if (x1 - x0 > 54) {
      ctx.fillStyle = '#fff'; ctx.font = '600 13px system-ui';
      ctx.fillText(CN[s.label] || s.label, x0 + 8, pad.t + 22);
      ctx.font = '11px system-ui';
      ctx.fillText(s.start_s + '-' + s.end_s + 's', x0 + 8, pad.t + 38);
    }
  }
  ctx.fillStyle = '#5f6d86'; ctx.font = '11px system-ui';
  ctx.fillText('活动', 10, h / 2 + 4);
}

function drawConf() {
  const cv = document.getElementById('conf');
  const { ctx, w, h } = fit(cv);
  const pad = { l: 46, r: 12, t: 10, b: 20 };
  ctx.clearRect(0, 0, w, h);
  const yOf = (c) => pad.t + (1 - (c - 0.3) / 0.7) * (h - pad.t - pad.b);
  ctx.strokeStyle = '#1b2438'; ctx.fillStyle = '#5f6d86'; ctx.font = '10.5px system-ui';
  for (const c of [0.4, 0.6, 0.8, 1.0]) {
    const y = yOf(c);
    ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(w - pad.r, y); ctx.stroke();
    ctx.fillText(c.toFixed(1), 16, y + 3);
  }
  ctx.beginPath();
  D.per_window.forEach((p, i) => {
    const x = xOf(p.t_s, w, pad);
    const y = yOf(p.conf);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.strokeStyle = '#c9d4ea'; ctx.lineWidth = 1.4; ctx.stroke();
  ctx.fillStyle = '#8c9ab3'; ctx.font = '11px system-ui';
  ctx.fillText('逐窗置信度', w - pad.r - 68, pad.t + 10);
}

function drawPlayhead() {
  if (playT === null) return;
  for (const id of ['wave', 'tl', 'conf']) {
    const cv = document.getElementById(id);
    const ctx = cv.getContext('2d');
    const pad = { l: 46, r: 12 };
    const x = xOf(playT, cv.clientWidth, pad);
    ctx.strokeStyle = '#ffffff'; ctx.lineWidth = 1.4; ctx.globalAlpha = 0.9;
    ctx.beginPath(); ctx.moveTo(x, 0); ctx.lineTo(x, cv.clientHeight); ctx.stroke();
    ctx.globalAlpha = 1;
  }
}

function renderAll() {
  drawWave(); drawTimeline(); drawConf(); drawPlayhead();
}

/* 时间段表 */
(function renderTable() {
  const t = document.getElementById('segs');
  let html = '<tr><th>开始</th><th>结束</th><th>时长</th><th>活动</th><th>置信度</th><th>窗数</th></tr>';
  for (const s of D.segments) {
    html += '<tr><td class="num">' + s.start_s + 's</td><td class="num">' + s.end_s + 's</td>' +
            '<td class="num">' + (s.end_s - s.start_s).toFixed(1) + 's</td>' +
            '<td><span style="color:' + COLORS[s.label] + '">' + (CN[s.label] || s.label) + '</span></td>' +
            '<td class="num">' + s.confidence.toFixed(2) + '</td><td class="num">' + s.n_windows + '</td></tr>';
  }
  t.innerHTML = html;
})();

/* 交互 */
function setReadout(t) {
  const el = document.getElementById('readout');
  const seg = D.segments.find(s => t >= s.start_s && t < s.end_s) ||
              D.segments[D.segments.length - 1];
  const win = D.per_window.reduce((a, b) => Math.abs(b.t_s - t) < Math.abs(a.t_s - t) ? b : a);
  el.innerHTML = '时间 <b>' + t.toFixed(1) + 's</b>　→　当前段 <b style="color:' +
    COLORS[seg.label] + '">' + (CN[seg.label] || seg.label) + '</b>' +
    '（段置信度 ' + seg.confidence.toFixed(2) + '，该窗 ' + win.conf.toFixed(2) + '）';
}

document.getElementById('tl').addEventListener('mousemove', (e) => {
  const cv = e.currentTarget;
  const rect = cv.getBoundingClientRect();
  const pad = { l: 46, r: 12 };
  const x = e.clientX - rect.left;
  const t = Math.max(0, Math.min(D.duration, ((x - pad.l) / (rect.width - pad.l - pad.r)) * D.duration));
  playT = t; setReadout(t); renderAll();
});

let playing = false, raf = null, t0 = 0;
document.getElementById('play').addEventListener('click', (e) => {
  if (playing) { playing = false; cancelAnimationFrame(raf); e.target.textContent = '▶ 播放'; return; }
  playing = true; e.target.textContent = '⏸ 暂停';
  const start = playT === null ? 0 : playT;
  t0 = performance.now() - start * 1000;
  const loop = () => {
    if (!playing) return;
    playT = ((performance.now() - t0) / 1000) % D.duration;
    setReadout(playT); renderAll();
    raf = requestAnimationFrame(loop);
  };
  raf = requestAnimationFrame(loop);
});

window.addEventListener('resize', renderAll);
if (!DATA.show_cnn) {
  const f = document.getElementById('cnnfoot');
  if (f) f.style.display = 'none';
}
renderAll();
</script>
</body>
</html>
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="demo", help="输出页面名（outputs/web/<name>.html）")
    ap.add_argument("--timeline", default=None, help="时间线 JSON（默认 outputs/results/timeline_<name>.json）")
    ap.add_argument("--files", nargs="+", required=True, help="拼接成长片段的原始 CSV（按时间顺序）")
    ap.add_argument("--title", default="IMU 人体活动识别演示")
    ap.add_argument("--no-cnn", action="store_true",
                    help="不在单段卡片里显示 CNN 对照（CNN 在手机数据上大部分判错，演示时可选择隐藏）")
    args = ap.parse_args()

    tl_path = Path(args.timeline) if args.timeline else RESULT_DIR / f"timeline_{args.name}.json"
    if not tl_path.exists():
        sys.exit(f"找不到时间线 JSON: {tl_path}\n请先运行 scripts/09_segment_timeline.py --name {args.name} --files ...")
    tl = json.loads(tl_path.read_text(encoding="utf-8"))

    # 波形（与时间线同一套处理链）
    xyz, bounds, total = load_long(args.files)
    wave, dt = downsample(xyz)
    step_sec = dt

    # 单段识别卡片：优先用 phone_rank.csv 的指标
    files = [Path(p).name for p in args.files]
    cards = load_cards(files)

    data = {
        "labels": CLS4,
        "colors": COLORS,
        "cn": CN_COLORS,
        # 前端按 DATA.timeline.* 读取，故时间段与逐窗明细统一收在这个键下
        "timeline": {
            "duration": round(float(tl.get("total_duration_s", total)), 1),
            "segments": tl["segments"],
            "per_window": tl["per_window"],
            "window_s": tl.get("window_s"),
            "stride_s": tl.get("stride_s"),
        },
        "wave": {
            "dt": round(step_sec, 3),
            "ax": [round(float(v), 2) for v in wave[:, 0]],
            "ay": [round(float(v), 2) for v in wave[:, 1]],
            "az": [round(float(v), 2) for v in wave[:, 2]],
        },
        "cards": cards,
        "show_cnn": not args.no_cnn,
        "source_files": files,
        "source_bounds": bounds,
    }

    subtitle = (
        f"演示数据：{len(files)} 段手机记录拼接成的 {total:.0f} 秒连续信号"
        f"（被试 {cards[0]['participant'] if cards else '—'}，60 Hz → 重采样 50 Hz）。"
        "模型仅在胸戴 mHealth 数据上训练，<b>未使用这些手机数据</b>，因此下面的结果代表真实的跨设备表现。"
    )
    footnote = (
        "说明：模型类别集为 4 类（walk/stairs/bike/jog），静态活动按方案交给 GPS 判定、不在 IMU 侧识别；"
        "段置信度偏低处（如楼梯 0.5 左右）可接人工复核或拒识流程。"
    )

    html = (HTML_TEMPLATE
            .replace("__TITLE__", args.title)
            .replace("__SUBTITLE__", subtitle)
            .replace("__FOOTNOTE__", footnote)
            .replace("__DATA__", json.dumps(data, ensure_ascii=False)))

    web_dir = OUTPUT_DIR / "web"
    web_dir.mkdir(parents=True, exist_ok=True)
    out = web_dir / f"{args.name}.html"
    out.write_text(html, encoding="utf-8")
    print(f"已生成: {out}  ({out.stat().st_size / 1024:.0f} KB)")
    print(f"  时间段: {len(data['timeline']['segments'])} 个，"
          f"逐窗: {len(data['timeline']['per_window'])} 个，"
          f"波形点: {len(data['wave']['ax'])} 个，单段卡片: {len(cards)} 个")
    print("  直接双击用浏览器打开（无需联网、无需服务器）")


if __name__ == "__main__":
    main()
