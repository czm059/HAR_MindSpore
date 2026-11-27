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
import socket
import sys
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))

from config import (FEATURE_DIM, INFER_STRIDE_S, INFER_WINDOW_S, LOW_CONF_THRESHOLD,  # noqa: E402
                    PHONE_DIR, RATE, SINGLE_MODE_MAX_S, USE_LABELS)
from src.phone import CLS4, align_axes, read_phone, resample50, split_windows  # noqa: E402
from src.timeline import classify_segment, predict_timeline, train_rf  # noqa: E402

WEB_DIR = ROOT / "web"

# 演示回放用的 4 段（同一被试 P02，四类齐全；由 scripts/10_phone_rank.py 自动推荐，
# 并在 4 个候选被试里按「边界误差最小」实测挑选：平均 1.7s，见 outputs/results/）
DEMO_FILES = [
    "P02_walk_front_pocket_2026-11-25T14-03-58-411Z.csv",
    "P02_stairs_front_pocket_2026-11-25T14-19-43-718Z.csv",
    "P02_bike_bag_other_2026-11-25T14-15-56-917Z.csv",
    "P02_run_front_pocket_2026-11-27T10-23-28-740Z.csv",
]
DEMO_TRUTH = [("walk", 0, 30), ("stairs", 30, 60), ("bike", 60, 90), ("jog", 90, 120)]

RF = None
T_START = time.time()


def ensure_model():
    global RF
    if RF is None:
        t0 = time.time()
        RF = train_rf()
        print(f"[model] RF {FEATURE_DIM} 维已就绪（{time.time() - t0:.1f}s）", flush=True)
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

    # 边界强度校正只对「较长的录音」有意义：多活动拼接时能显著减小边界滞后
    # （实测平均误差 4.3s -> 1.8s）；短片段没有切换点，开了反而可能放大误判碎段。
    duration_s = len(xyz50) / RATE
    use_refine = duration_s >= 45.0
    res = predict_timeline(rf, xyz50, stride_s=INFER_STRIDE_S, win_s=INFER_WINDOW_S,
                           min_seg=5.0, refine=use_refine)
    res["boundary_refined"] = use_refine

    # 同一段数据再给一个「整段只判一次」的结论（单段识别）
    res["overall"] = classify_segment(rf, xyz50)

    # 单段 / 多段的分流：按「解码出来的结构」判断，而不是只看时长。
    # 只看时长会有漏洞：45 秒里录了走路+骑车，会被硬压成一个结论。
    # 规则：解码后若只有 1 个「显著段」（≥8 秒且占 ≥10% 时长），说明整段就是一个活动，
    # 给一个结论；否则保留时间线。这样 30 秒单活动不会被切成 3~7 段，
    # 而 30 秒的两活动混合仍会输出两段。
    total_s = max(duration_s, 1e-6)
    major = [s for s in res["segments"]
             if (s["end_s"] - s["start_s"]) >= 8.0
             and (s["end_s"] - s["start_s"]) / total_s >= 0.10]
    res["single_mode"] = bool(len(major) <= 1 and res.get("mean_proba"))
    if res["single_mode"]:
        mp = np.asarray(res["mean_proba"])
        idx = int(mp.argmax())
        res["segments"] = [{"start_s": 0.0, "end_s": round(duration_s, 1),
                            "label": CLS4[idx], "confidence": round(float(mp[idx]), 3),
                            "n_windows": len(res["per_window"])}]
    # 归一化：时间段按秒 + 便于前端直接显示的 mm:ss；同时标记低置信段（不改变标签）
    for s in res["segments"]:
        s["start_mmss"] = mmss(s["start_s"])
        s["end_mmss"] = mmss(s["end_s"])
        s["low_confidence"] = bool(s["confidence"] < LOW_CONF_THRESHOLD)
    res["low_conf_threshold"] = LOW_CONF_THRESHOLD
    res["low_conf_count"] = sum(1 for s in res["segments"] if s["low_confidence"])
    res["labels"] = CLS4
    res["n_windows"] = len(res["per_window"])
    return res


def mmss(sec: float) -> str:
    sec = max(0.0, float(sec))
    return f"{int(sec // 60):d}:{int(round(sec % 60)):02d}"


def demo_payload():
    """把 4 段演示数据拼成连续 50Hz 样本（前端做"实时回放"）"""
    chunks, bounds, cursor = [], [], 0.0
    base = Path(PHONE_DIR)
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
                return self._json(dict(ok=True, model=f"RF {FEATURE_DIM}-dim (chest 4-class)", labels=CLS4,
                                       phone_dir=str(PHONE_DIR), uptime_s=round(time.time() - T_START, 1),
                                       window_s=INFER_WINDOW_S, stride_s=INFER_STRIDE_S))
            if p == "/api/demo":
                return self._json(demo_payload())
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


def lan_ips():
    """列出本机内网地址（手机需要用这个地址访问）"""
    ips = []
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ips.append(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ip = info[4][0]
            if not ip.startswith("127.") and ip not in ips:
                ips.append(ip)
    except OSError:
        pass
    return ips


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0",
                    help="监听地址；默认 0.0.0.0（同一 Wi-Fi 下的手机可访问）")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--local-only", action="store_true", help="只允许本机访问（等价于 --host 127.0.0.1）")
    ap.add_argument("--no-preload", action="store_true", help="启动时不预训练模型（首次请求再加载）")
    args = ap.parse_args()
    if args.local_only:
        args.host = "127.0.0.1"

    print("=" * 62)
    print("  IMU 运动识别 · 本地网页服务")
    print(f"  本机访问:        http://127.0.0.1:{args.port}")
    if args.host in ("0.0.0.0", ""):
        for ip in lan_ips():
            print(f"  手机/同网访问:   http://{ip}:{args.port}")
        print("  提示：手机需与本机连同一 Wi-Fi；首次连接若被防火墙拦截，请允许 Python 访问专用网络")
    else:
        print(f"  监听地址:        http://{args.host}:{args.port}")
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
