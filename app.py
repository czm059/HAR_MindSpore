# -*- coding: utf-8 -*-
"""
用户端网页服务（零依赖，只用 Python 标准库 + 已装好的 sklearn）
====================================================
功能：
  1. 上传一段 CSV（time_s, ax, ay, az，可选 label/participant/position）
     -> 返回「第几分几秒到第几分几秒是什么运动」
  2. 网页里点「开始录制」，用手机/电脑的加速度计实时采样，停止后同样出分段结果
  3. 演示回放：把预录好的 4 段当"实时数据"喂进来，答辩现场最稳
  4. 单段识别：整段给一个结论 + 置信度

启动：
  python app.py                # 默认 http://127.0.0.1:8000
  python app.py --port 8123
  python app.py --host 0.0.0.0 # 局域网可访问（手机连同一 WiFi 时用电脑 IP）

接口：
  GET  /                网页
  GET  /static/*        静态文件
  GET  /api/health      模型与服务状态
  GET  /api/demo        演示回放用的样本 + 真实分段
  POST /api/analyze     {mode:"timeline"|"segment", samples:[[t,ax,ay,az],...]}
                        {mode:..., csv:"time_s,ax_m_s2,...\n..."}
"""
import argparse
import csv
import io
import json
import mimetypes
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import PHONE_DIR, RATE, REST_RMS, USE_LABELS   # noqa: E402
from src.phone import CLS4, align_axes, read_phone, resample50, split_windows  # noqa: E402
from src.timeline import ALL_LABELS, classify_segment, predict_timeline, train_rf  # noqa: E402

WEB_DIR = ROOT / "web"

# 演示回放用的 4 段（同一被试 P02，网页 demo 与排名脚本用的就是这 4 段）
DEMO_FILES = [
    "P02_walk_front_pocket_2026-11-25T14-03-58-411Z.csv",
    "P02_stairs_front_pocket_2026-11-25T14-19-43-718Z.csv",
    "P02_bike_bag_other_2026-11-25T14-15-56-917Z.csv",
    "P02_run_hand_swing_2026-11-25T14-22-41-358Z.csv",
]
DEMO_TRUTH = [("walk", 0, 30), ("stairs", 30, 60), ("bike", 60, 90), ("jog", 90, 120)]

RF = None
T_START = time.time()


def ensure_model():
    global RF
    if RF is None:
        t0 = time.time()
        RF = train_rf()
        print(f"[model] RF 26 维已就绪（{time.time() - t0:.1f}s）", flush=True)
    return RF


def parse_samples(payload):
    """payload -> (t (M,), xyz (M,3) float)"""
    if "csv" in payload and payload["csv"]:
        text = payload["csv"].lstrip("\ufeff")
        rows = list(csv.DictReader(io.StringIO(text)))
        if not rows:
            raise ValueError("CSV 没有数据行")
        cols = {k.strip().lower() for k in rows[0].keys()}

        def pick(*names):
            for n in names:
                if n in rows[0]:
                    return n
            return None

        ct = pick("time_s", "time", "t", "timestamp")
        cx = pick("ax_m_s2", "ax", "x", "acc_x")
        cy = pick("ay_m_s2", "ay", "y", "acc_y")
        cz = pick("az_m_s2", "az", "z", "acc_z")
        if not all([cx, cy, cz]):
            raise ValueError(f"CSV 缺少加速度列（需要 ax/ay/az 或 ax_m_s2 等），实际列: {sorted(cols)}")
        t = np.array([float(r[ct]) for r in rows]) if ct else np.arange(len(rows)) / RATE
        xyz = np.array([[float(r[cx]), float(r[cy]), float(r[cz])] for r in rows])
        return t, xyz
    samples = payload.get("samples") or []
    if len(samples) < 3:
        raise ValueError(f"样本太少（{len(samples)} 个），至少需要约 3 秒数据")
    arr = np.asarray(samples, dtype=float)
    if arr.ndim != 2 or arr.shape[1] < 4:
        raise ValueError("samples 需要 [[t, ax, ay, az], ...]")
    return arr[:, 0], arr[:, 1:4]


def analyze(payload):
    mode = payload.get("mode", "timeline")
    t, xyz = parse_samples(payload)
    # 时间戳可能是毫秒或单调递增的任意单位：统一成从 0 开始的秒
    t = np.asarray(t, dtype=float)
    if len(t) > 1:
        span = t[-1] - t[0]
        if span > 1e6:              # 明显是毫秒（performance.now 量级）
            t = t / 1000.0
        t = t - t[0]
        # 采样间隔异常（重复时间戳）时退化为按 RATE 均匀采样
        if np.any(np.diff(t) <= 0) or np.median(np.diff(t)) > 1.0:
            t = np.arange(len(xyz)) / RATE
    xyz50 = resample50(t, xyz)
    rf = ensure_model()

    if mode == "segment":
        res = classify_segment(rf, xyz50)
        res["duration"] = round(float(len(xyz50) / RATE), 1)
        res["raw_label"] = ""
        return res

    res = predict_timeline(rf, xyz50, stride_s=1.0, win_s=3.0, min_seg=5.0)
    # 同一段数据再给一个「整段只判一次」的结论（单段识别）
    res["overall"] = classify_segment(rf, xyz50)
    # 归一化：时间段按秒 + 便于前端直接显示的 mm:ss
    for s in res["segments"]:
        s["start_mmss"] = mmss(s["start_s"])
        s["end_mmss"] = mmss(s["end_s"])
    res["labels"] = ALL_LABELS
    res["n_windows"] = len(res["per_window"])
    return res


def mmss(sec: float) -> str:
    sec = max(0.0, float(sec))
    return f"{int(sec // 60):d}:{int(round(sec % 60)):02d}"


def demo_payload(kind: str = "activity"):
    """演示回放数据

    kind="activity"：4 段运动拼成 120 秒（默认，答辩主演示）
    kind="rest"    ：18 秒静止 + 30 秒走路，用来演示「静止」判定
    """
    base = Path(PHONE_DIR)
    if kind == "rest":
        static_name = "P02_static_bag_other_2026-11-25T13-59-54-468Z.csv"
        walk_name = "P02_walk_front_pocket_2026-11-25T14-03-58-411Z.csv"
        missing = [n for n in (static_name, walk_name) if not (base / n).exists()]
        if missing:
            raise FileNotFoundError(f"演示数据缺失：{missing}")
        s = read_phone(base / static_name)
        w = read_phone(base / walk_name)
        s50 = resample50(s["t"], s["xyz"])[:18 * RATE]
        w50 = resample50(w["t"], w["xyz"])
        xyz = np.concatenate([s50, w50], axis=0)
        t = np.arange(len(xyz)) / RATE
        d1 = len(s50) / RATE
        return dict(fs=RATE, duration=round(float(len(xyz) / RATE), 1),
                    bounds=[dict(label="rest", start_s=0.0, end_s=round(d1, 1),
                                 position=s["position"], file=static_name),
                            dict(label="walk", start_s=round(d1, 1),
                                 end_s=round(float(len(xyz) / RATE), 1),
                                 position=w["position"], file=walk_name)],
                    samples=[[round(float(ti), 4), round(float(a), 4), round(float(b), 4),
                              round(float(c), 4)] for ti, (a, b, c) in zip(t, xyz)])

    chunks, bounds, cursor = [], [], 0.0
    missing = []
    for name in DEMO_FILES:
        p = base / name
        if not p.exists():
            missing.append(name)
            continue
        meta = read_phone(p)
        xyz50 = resample50(meta["t"], meta["xyz"])
        chunks.append(xyz50)
        bounds.append(dict(label=meta["label"], start_s=round(cursor, 1),
                           end_s=round(cursor + len(xyz50) / RATE, 1),
                           position=meta["position"], file=name))
        cursor += len(xyz50) / RATE
    if missing:
        raise FileNotFoundError(f"演示数据缺失：{missing}（检查 --demo-dir 或 HAR_PHONE_DIR）")
    xyz = np.concatenate(chunks, axis=0)
    t = np.arange(len(xyz)) / RATE
    return dict(fs=RATE, duration=round(float(cursor), 1), bounds=bounds,
                samples=[[round(float(ti), 4), round(float(a), 4), round(float(b), 4),
                          round(float(c), 4)] for ti, (a, b, c) in zip(t, xyz)])


class Handler(BaseHTTPRequestHandler):
    server_version = "HAR-Demo/1.0"

    def log_message(self, fmt, *args):   # 安静一点
        sys.stderr.write("%s - %s\n" % (self.address_string(), fmt % args))

    # ---------- 静态 ----------
    def _send(self, code, body: bytes, ctype="application/json; charset=utf-8"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _serve_file(self, path: Path):
        if not path.is_file():
            self._json({"error": f"not found: {path.name}"}, 404)
            return
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix == ".html":
            ctype = "text/html; charset=utf-8"
        elif path.suffix in (".js", ".css"):
            ctype += "; charset=utf-8"
        self._send(200, path.read_bytes(), ctype)

    def do_GET(self):
        try:
            p = self.path.split("?")[0]
            if p in ("/", "/index.html"):
                return self._serve_file(WEB_DIR / "index.html")
            if p.startswith("/static/"):
                rel = p[len("/static/"):]
                target = (WEB_DIR / rel).resolve()
                if not str(target).startswith(str(WEB_DIR.resolve())):
                    return self._json({"error": "forbidden"}, 403)
                return self._serve_file(target)
            if p == "/api/health":
                ensure_model()
                return self._json(dict(ok=True, model="RF 26-dim (chest 4-class) + 静止强度规则",
                                       labels=ALL_LABELS, rest_rms=REST_RMS,
                                       phone_dir=str(PHONE_DIR), uptime_s=round(time.time() - T_START, 1),
                                       window_s=3.0, stride_s=1.0))
            if p == "/api/demo":
                kind = "rest" if "kind=rest" in self.path else "activity"
                return self._json(demo_payload(kind))
            return self._json({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": str(exc)}, 500)

    def do_POST(self):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b"{}"
        try:
            payload = json.loads(raw.decode("utf-8"))
        except Exception:  # noqa: BLE001
            return self._json({"error": "请求体不是合法 JSON"}, 400)
        try:
            if self.path.split("?")[0] == "/api/analyze":
                t0 = time.time()
                res = analyze(payload)
                res["elapsed_s"] = round(time.time() - t0, 2)
                return self._json(res)
            return self._json({"error": "not found"}, 404)
        except Exception as exc:  # noqa: BLE001
            return self._json({"error": str(exc)}, 400)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-preload", action="store_true", help="启动时不预训练模型（首次请求再加载）")
    args = ap.parse_args()

    print("=" * 62)
    print("  IMU 运动识别 · 本地网页服务")
    print(f"  打开浏览器访问:  http://{'127.0.0.1' if args.host in ('0.0.0.0', '') else args.host}:{args.port}")
    print(f"  手机数据目录:    {PHONE_DIR}")
    print("  Ctrl+C 结束")
    print("=" * 62)
    if not args.no_preload:
        ensure_model()
    srv = ThreadingHTTPServer((args.host, args.port), Handler)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")


if __name__ == "__main__":
    main()
