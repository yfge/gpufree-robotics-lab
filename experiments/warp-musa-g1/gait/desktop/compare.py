"""同种子、同环境的两段真实评估轨迹，按相同时钟和相同镜头参数并排渲染。"""

import argparse
import math
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W

from gait_scene import Scene

WIDTH, HEIGHT = 1920, 1080
PANE, TOP, VIEW_H = WIDTH // 2, 154, 750
FPS, DURATION = 25, 10
BEFORE, AFTER = "#ffb67f", "#56e4c5"
WHITE, MUTED = "#edf3ff", "#9baec4"
HERE = Path(__file__).resolve().parent


def trajectory(path):
    """只读取 0 号环境首回合。时钟异常或不满十秒时拒绝补帧。"""
    with np.load(path, allow_pickle=False) as z:
        q = z["qpos"]
        q = q[:, 0] if q.ndim == 3 else q
        dt = float(z["control_dt"])
        seed = int(z["seed"])
        t = z["time"]
        t = (t[:, 0] if t.ndim > 1 else t).reshape(-1)
        feet = z["feet"]
        feet = feet[:, 0] if feet.ndim == 4 else feet
    if (
        q.shape != (500, 36)
        or not np.isfinite(q).all()
        or feet.shape != (500, 2, 3)
        or not np.isfinite(feet).all()
    ):
        raise ValueError(f"需要完整的 500 帧 G1 状态和双脚轨迹，收到 {path}")
    if (
        not math.isclose(dt, 0.02, abs_tol=1e-7)
        or t.shape != (500,)
        or not np.allclose(t, np.arange(1, 501) * 0.02, atol=1e-3, rtol=0)
    ):
        raise ValueError(f"评估时钟有重置或中断，拒绝拼接 {path}")
    upright = 1 - 2 * (q[:, 4] ** 2 + q[:, 5] ** 2)
    if np.min(q[:, 2]) <= 0.45 or np.min(upright) <= 0.7:
        raise ValueError(f"轨迹包含跌倒，拒绝按稳定行走展示 {path}")
    alternations = []
    prior, count = 0, 0
    for dz in feet[:, 0, 2] - feet[:, 1, 2]:
        side = 1 if dz > 0.015 else -1 if dz < -0.015 else 0
        if side:
            count += int(prior != 0 and prior != side)
            prior = side
        alternations.append(count)
    return seed, q, alternations


def text(p, x, y, w, h, s, size, color=WHITE, bold=False, align=C.Qt.AlignLeft, numeric=False):
    family = "DejaVu Sans Mono" if numeric else "Noto Sans CJK SC"
    font = G.QFont(family)
    font.setPixelSize(size)
    font.setBold(bold)
    p.setFont(font)
    p.setPen(G.QColor(color))
    p.drawText(C.QRect(x, y, w, h), align | C.Qt.AlignVCenter, str(s))


def rule(p, x1, y1, x2, y2, color="#2c3d51", width=1):
    p.setPen(G.QPen(G.QColor(color), width))
    p.drawLine(x1, y1, x2, y2)


def title(p, seed, name, icon):
    p.fillRect(0, 0, WIDTH, HEIGHT, G.QColor("#0c1520"))
    p.drawPixmap(36, 15, 50, 50, icon)
    text(p, 101, 0, 175, 80, "GPUFree", 31, WHITE, True)
    text(p, 265, 0, 255, 80, "ROBOTICS LAB", 22, AFTER, True)
    rule(p, 503, 23, 503, 58, "#42536a", 2)
    text(p, 542, 0, 500, 80, "宇树 G1   平地行走对比", 30, WHITE, True)
    text(p, 1000, 0, 880, 80, "MTT S4000    /    MuJoCo Warp-MUSA", 23, MUTED, True, C.Qt.AlignRight)
    rule(p, 0, 79, WIDTH, 79)
    for j, (color, label, phase) in enumerate(
        [(BEFORE, "第 14 轮", "原始策略"), (AFTER, name, "继续训练后")]
    ):
        x = j * PANE
        p.fillRect(x, 80, PANE, TOP - 80, G.QColor("#111e2d"))
        p.fillRect(x + 38, 103, 5, 29, G.QColor(color))
        text(p, x + 61, 80, 590, TOP - 80, phase, 28, WHITE, True)
        text(p, x + 305, 80, PANE - 344, TOP - 80, label, 25, color, True, C.Qt.AlignRight)
    text(p, 39, 1014, 740, 65, f"独立评估    /    种子 {seed}    /    环境 0", 21, MUTED)
    text(
        p,
        1350,
        1014,
        528,
        65,
        "原速回放    ·    50 Hz 控制    ·    25 fps",
        21,
        MUTED,
        False,
        C.Qt.AlignRight,
    )


def metrics(p, x, color, lean, xpos, count):
    """角度来自躯干前轴相对水平面的仰角，与屏幕投影的角度无关。"""
    y = TOP + VIEW_H
    rule(p, x, y, x + PANE, y)
    text(p, x + 40, y, 150, 102, "躯干后仰" if lean >= 0 else "躯干前倾", 23, MUTED)
    text(p, x + 163, y, 155, 102, f"{abs(lean):.1f}°", 39, color, True, numeric=True)
    rule(p, x + 313, y + 32, x + 313, y + 70)
    text(p, x + 352, y, 126, 102, "前进距离", 23, MUTED)
    if abs(xpos) < 0.005:
        xpos = 0.0
    text(p, x + 479, y, 165, 102, f"{xpos:.2f}", 39, WHITE, True, numeric=True)
    text(p, x + 601, y + 6, 50, 96, "m", 23, MUTED, True)
    rule(p, x + 657, y + 32, x + 657, y + 70)
    text(p, x + 695, y, 120, 102, "双脚交替", 23, MUTED)
    text(p, x + 798, y, 68, 102, str(count), 39, WHITE, True, C.Qt.AlignRight, True)
    text(p, x + 880, y + 6, 47, 96, "次", 23, MUTED)


def timeline(p, t):
    mid = TOP + VIEW_H + 103
    rule(p, PANE, 80, PANE, mid, "#344659", 2)
    p.fillRect(0, mid, WIDTH, 5, G.QColor("#273749"))
    p.fillRect(0, mid, round(WIDTH * t / DURATION), 5, G.QColor(AFTER))
    text(p, 700, 1014, 520, 65, f"{t:05.2f} / 10.00 s", 25, WHITE, True, C.Qt.AlignCenter, True)


def export(args):
    before, after = trajectory(args.before), trajectory(args.after)
    if before[0] != after[0]:
        raise ValueError("两个轨迹的种子不同，无法做同条件对照")
    if args.before.resolve() == args.after.resolve() or np.array_equal(before[1], after[1]):
        raise ValueError("输入轨迹相同，不能重复展示为训练前后")
    if args.out.suffix.lower() != ".mp4":
        raise ValueError("输出应为 .mp4 文件")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fmt = G.QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(fmt.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    G.QSurfaceFormat.setDefaultFormat(fmt)
    C.QCoreApplication.setAttribute(C.Qt.AA_DisableHighDpiScaling)
    app = W.QApplication([])
    # 两幅画面共用一个渲染上下文，按同一时刻先后绘制，可避免额外显存占用。
    scene = Scene()
    scene.setAttribute(C.Qt.WA_DontShowOnScreen, True)
    scene.setFixedSize(PANE, VIEW_H)
    scene.preset(1)
    scene.show()
    app.processEvents()
    torso = scene.m.body("torso_link").id
    icon = G.QIcon(str(HERE / "gait-icon.svg")).pixmap(50, 50)
    background = G.QImage(WIDTH, HEIGHT, G.QImage.Format_RGBA8888)
    painter = G.QPainter(background)
    title(painter, before[0], args.name, icon)
    painter.end()
    png = args.out.with_suffix(".png")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        video = Path(tmp) / "comparison.mp4"
        snapshot = Path(tmp) / "snapshot.png"
        cmd = [
            "/usr/bin/ffmpeg",
            "-nostdin",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgba",
            "-s",
            f"{WIDTH}x{HEIGHT}",
            "-r",
            str(FPS),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "6",
            "-preset",
            "fast",
            "-crf",
            "17",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(video),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as encoder:
            for i in range(1, 500, 2):
                t = (i + 1) * 0.02
                # 两侧共用相同的运镜，对照期间不改变机器人关节或世界坐标。
                turn = math.sin(math.pi * t / DURATION) ** 2
                scene.yaw = -85 + 31 * turn
                scene.pitch = 8 + 5 * turn
                scene.dist = 2.82
                frame = background.copy()
                painter = G.QPainter(frame)
                try:
                    for offset, (seed, q, counts), color in [(0, before, BEFORE), (PANE, after, AFTER)]:
                        scene.pose(q[i])
                        body = scene.data.xmat[torso]
                        tilt = math.degrees(math.asin(np.clip(body[6], -1, 1)))
                        raw = scene.grabFramebuffer()
                        if raw.width() != PANE or raw.height() != VIEW_H:
                            raise RuntimeError("无法获取正确大小的三维画面")
                        painter.drawImage(offset, TOP, raw)
                        metrics(painter, offset, color, tilt, q[i, 0], counts[i])
                    timeline(painter, t)
                finally:
                    painter.end()
                if i == 349 and not frame.save(str(snapshot)):
                    raise RuntimeError("无法保存第七秒的对比图")
                encoder.stdin.write(frame.constBits().asstring(frame.sizeInBytes()))
                if (i + 1) % 100 == 0:
                    print(f"已渲染 {t:.0f} / {DURATION} 秒", flush=True)
            encoder.stdin.close()
            if encoder.wait() != 0:
                raise RuntimeError("视频编码失败")
        os.replace(snapshot, png)
        os.replace(video, args.out)
    scene.close()
    print(f"种子 {before[0]}，共 {FPS * DURATION} 帧，文件 {args.out} 和 {png}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    export(parser.parse_args())
