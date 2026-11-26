# -*- coding: utf-8 -*-
"""
MindIR 独立推理验证（部署端视角，不依赖训练代码）
====================================================
证明导出的 `cnn_full.mindir` 是**真的可用**：单独进程里 `ms.load` 加载，
只喂原始加速度信号（标准化已烤进模型图），直接得到 7 类概率。

这一步的意义：
  训练（MindSpore）-> 导出（MindIR，标准化已烤入）-> 部署端只需这一个文件 +
  重采样/切窗的十几行代码，不需要模型结构定义、不需要 checkpoint、不需要 numpy 预处理器。

用法：
  # 单段手机 CSV（自动重采样 50Hz、重力轴对齐、3 秒切窗）
  python scripts/15_mindir_infer.py --csv "手机数据/P02_walk_front_pocket_....csv"

  # 同时用 checkpoint 交叉验证，确认 MindIR 与训练模型输出一致
  python scripts/15_mindir_infer.py --csv ... --check-ckpt

  # 只跑一张构造的输入，做冒烟测试
  python scripts/15_mindir_infer.py --smoke
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import mindspore as ms  # noqa: E402

from config import RESULT_DIR, USE_LABELS  # noqa: E402
from src.phone import align_axes, read_phone, resample50, split_windows  # noqa: E402

NAMES = list(USE_LABELS.values())


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def ascii_path(path: Path) -> Path:
    """返回一个纯 ASCII 可访问的等价路径（必要时复制到 %PUBLIC%\\har_mindir）

    MindSpore 的 C++ 层（Load MindIR / IsCipherFile）用窄字符打开文件，
    路径含中文（如「机器学习小组作业」或中文用户名）时会直接失败，
    即使传相对路径也会被内部转成含中文的绝对路径。
    """
    path = Path(path).resolve()
    if str(path).isascii():
        return path
    import os
    import shutil
    base = Path(os.environ.get("PUBLIC", r"C:\Users\Public")) / "har_mindir"
    base.mkdir(parents=True, exist_ok=True)
    target = base / path.name
    if not target.exists() or target.stat().st_mtime < path.stat().st_mtime:
        shutil.copy2(path, target)
    return target


def load_mindir(path: Path):
    """只依赖 .mindir 文件本身：ms.load 得到 FuncGraph，需用 nn.GraphCell 包成可调用模型"""
    from mindspore import nn
    ms.set_context(mode=ms.GRAPH_MODE, device_target="CPU")
    src = ascii_path(path)
    if src != Path(path).resolve():
        print(f"  （路径含非 ASCII 字符，已复制到 {src} 再加载）")
    graph = ms.load(str(src))
    return nn.GraphCell(graph)


def infer_windows(model, windows: np.ndarray) -> np.ndarray:
    """windows (N,3,150) 原始信号 -> 概率 (N,7)

    MindIR 的输入按单样本 (1,3,150) 导出，所以逐窗喂入。
    """
    out = []
    for w in windows:
        x = ms.Tensor(w.astype(np.float32).reshape(1, 3, w.shape[-1]))
        logits = model(x).asnumpy()          # (1,7)
        out.append(softmax(logits)[0])
    return np.stack(out) if out else np.zeros((0, len(NAMES)))


def load_ckpt_model():
    """可选的交叉验证：训练侧的 checkpoint（需要模型定义与预处理参数）"""
    from src.models import MotionCNN
    pp_path = ascii_path(RESULT_DIR / "cnn_full_preprocess.npz")
    ckpt_path = ascii_path(RESULT_DIR / "cnn_full.ckpt")
    pp = np.load(pp_path)
    net = MotionCNN(len(NAMES))
    ms.set_context(mode=ms.PYNATIVE_MODE, device_target="CPU")
    ms.load_checkpoint(str(ckpt_path), net=net, strict_load=True)
    net.set_train(False)
    return net, pp["mean"], pp["std"]


def ckpt_infer(net, mean, std, windows):
    x = ms.Tensor(((windows - mean) / std).astype(np.float32))
    return softmax(net(x).asnumpy())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mindir", default=str(RESULT_DIR / "cnn_full.mindir"))
    ap.add_argument("--csv", default=None, help="手机 CSV（time_s, ax, ay, az）")
    ap.add_argument("--smoke", action="store_true", help="只跑一张构造输入")
    ap.add_argument("--check-ckpt", action="store_true", help="与 checkpoint 交叉验证")
    args = ap.parse_args()

    mindir_path = Path(args.mindir)
    if not mindir_path.exists():
        sys.exit(f"找不到 MindIR: {mindir_path}\n先运行 scripts/07_export_mindir.py")
    print(f"MindIR: {mindir_path}  ({mindir_path.stat().st_size / 1024:.0f} KB)")
    model = load_mindir(mindir_path)
    print("加载成功（进程内只引入了 mindspore 与这个文件）")

    if args.smoke:
        w = np.random.RandomState(0).randn(1, 3, 150).astype(np.float32)
        p = infer_windows(model, w)[0]
        print(f"冒烟测试：输入形状 {w.shape} -> 概率 {np.round(p, 3)}  和={p.sum():.4f}")
        print(f"  预测: {NAMES[int(p.argmax())]} ({p.max():.3f})")
        return

    if not args.csv:
        sys.exit("需要 --csv 或 --smoke")

    meta = read_phone(Path(args.csv))
    xyz50 = resample50(meta["t"], meta["xyz"])
    windows = split_windows(align_axes(xyz50))
    print(f"\n文件: {meta['path'].name}")
    print(f"真实标签: {meta['label']}   位置: {meta['position']}   "
          f"时长 {len(xyz50) / 50:.1f}s   窗口 {len(windows)}")
    if len(windows) == 0:
        sys.exit("信号太短，无法切出一个 3 秒窗")

    proba = infer_windows(model, windows)
    pred = [NAMES[int(i)] for i in proba.argmax(axis=1)]
    uniq, cnt = np.unique(pred, return_counts=True)
    dist = ", ".join(f"{u}×{c}" for u, c in zip(uniq, cnt))
    print(f"\nMindIR 逐窗预测分布: {dist}")
    print(f"  → 多数结论: {uniq[int(cnt.argmax())]}  "
          f"（置信度均值 {proba.max(axis=1).mean():.3f}）")
    print(f"  → 与真实标签一致: {int(sum(p == meta['label'] for p in pred))}/{len(pred)} 窗")

    if args.check_ckpt:
        net, mean, std = load_ckpt_model()
        p2 = ckpt_infer(net, mean, std, windows)
        same = np.allclose(proba, p2, rtol=1e-3, atol=1e-3)
        maxdiff = float(np.abs(proba - p2).max())
        print(f"\n交叉验证（MindIR vs checkpoint）：一致={same}  最大概率差={maxdiff:.2e}")
        if not same:
            print("  ⚠ 两者不一致，说明导出的图与训练权重不匹配")
            sys.exit(1)
        print("  ✅ 部署文件与训练模型等价")


if __name__ == "__main__":
    main()
