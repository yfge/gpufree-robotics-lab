"""GPUFree G1 训练看板。只读训练进程落盘的采样和评估，不改动训练状态。"""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from zipfile import BadZipFile

import numpy as np
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W

from gait_panel import HERE, ROOT, box, button, label, line
from gait_scene import Scene

BASE = Path(os.environ.get("G1_GAIT_ROOT", ROOT / "gait"))
TITLE = "GPUFree G1 · 步态训练" if BASE == ROOT / "gait" else "GPUFree G1 · 单轮续训"
STATES = {
    "training": "训练中",
    "evaluating": "评估中",
    "done": "训练已结束",
    "paused": "训练已暂停",
    "failed": "训练中断",
    "starting": "正在初始化",
    "waiting": "等待训练数据",
    "stopped": "训练已停止",
}
STYLE = """
QLabel#number { font-family:"DejaVu Sans"; font-size:20px; font-weight:bold; }
QLabel#legend { font-size:13px; color:#a8bbcf; }
QLabel#pill { background:#153c3a; color:#64ecd1; padding:5px 13px; border-radius:6px; font-weight:bold; }
QLabel#warn { background:#45372b; color:#ffc690; padding:5px 13px; border-radius:6px; }
QComboBox { border:1px solid #3b5268; background:#172839; padding:6px 10px; border-radius:6px; }
QComboBox QAbstractItemView { background:#172839; color:#e6f1fc; selection-background-color:#1a5454; }
QProgressBar {background:#2b3c50; border:none; border-radius:4px;}
QProgressBar::chunk {background:#53e1c2; border-radius:4px;}
QPushButton#mode {padding:6px 8px;}
"""


def number(v):
    try:
        x = float(v)
        return x if math.isfinite(x) else None
    except (ValueError, TypeError):
        return None


def fmt(v, spec=",.0f", unit=""):
    x = number(v)
    return "—" if x is None else format(x, spec) + unit


def stamp(path):
    stat = path.stat()
    return stat.st_mtime_ns, stat.st_size


def age(seconds):
    if seconds < 2:
        return "刚刚"
    if seconds < 60:
        return f"{int(seconds)} 秒前"
    if seconds < 3600:
        return f"{int(seconds / 60)} 分钟前"
    return f"{int(seconds / 3600)} 小时前"


class Trend(W.QWidget):
    """横轴是采样步数；没有结束回合的距离保留为空缺。"""

    def __init__(self, key, title, color, digits, unit):
        super().__init__()
        self.key, self.title = key, title
        self.color, self.digits, self.unit = color, digits, unit
        self.points = []
        self.setMinimumHeight(70)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Expanding)

    def set_rows(self, rows):
        self.points = [(number(r.get("steps")), number(r.get(self.key))) for r in rows if isinstance(r, dict)]
        self.points = [(s, v) for s, v in self.points if s is not None]
        self.update()

    def paintEvent(self, event):
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        font = p.font()
        font.setPixelSize(14)
        p.setFont(font)
        w, h = self.width(), self.height()
        p.setPen(G.QColor("#c4d3e2"))
        p.drawText(0, 15, self.title)
        valid = [(s, v) for s, v in self.points if v is not None]
        if not valid:
            p.setPen(G.QColor("#879caf"))
            p.drawText(0, h - 12, "等待回合结束" if self.key == "distance" else "等待采样")
            p.end()
            return
        p.setPen(G.QColor(self.color))
        font.setBold(True)
        p.setFont(font)
        text = fmt(valid[-1][1], self.digits, self.unit)
        p.drawText(0, 0, w - 2, 21, C.Qt.AlignRight | C.Qt.AlignVCenter, text)
        font.setBold(False)
        font.setPixelSize(11)
        p.setFont(font)
        left, right, top, bottom = 42, w - 6, 30, h - 8
        values = [v for _, v in valid]
        lo, hi = min(0.0, min(values)), max(0.0, max(values))
        if hi - lo < 0.001:
            hi = lo + 1.0
        for y, v in [(top, hi), (bottom, lo)]:
            p.setPen(G.QColor("#92a7bc"))
            p.drawText(0, y + 4, f"{v:.1f}")
            p.setPen(G.QPen(G.QColor("#314358"), 1, C.Qt.DashLine))
            p.drawLine(left, y, right, y)
        start = min(s for s, _ in self.points)
        span = max(1.0, max(s for s, _ in self.points) - start)
        pen = G.QPen(G.QColor(self.color), 2.0)
        p.setPen(pen)
        last, last_step = None, None
        for step, val in self.points:
            if val is None:
                last = None
                continue
            here = C.QPointF(
                left + (step - start) / span * (right - left),
                bottom - (val - lo) / (hi - lo) * (bottom - top),
            )
            if last is not None and step > last_step:
                p.drawLine(last, here)
            else:
                p.drawEllipse(here, 1.0, 1.0)
            last, last_step = here, step
        if last is not None:
            p.setBrush(G.QColor(self.color))
            p.drawEllipse(last, 3.0, 3.0)
        p.end()


class TrainView(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setObjectName("app")
        self.setWindowTitle(TITLE)
        self.setWindowIcon(G.QIcon(str(HERE / "gait-icon.svg")))
        self.setStyleSheet((HERE / "gait-style.qss").read_text() + STYLE)
        self.data, self.evals = {}, []
        self.status_id, self.file_id = None, None
        self.mode, self.selected = "auto", None
        self.frames, self.dt = None, 0.02
        self.playing, self.speed = True, 1.0
        self.last_tick, self.elapsed, self.index = time.monotonic(), 0.0, 0
        self.was_max = True
        self.build()
        self.torso = self.scene.m.body("torso_link").id
        self.camera(1)
        for key, fn in [
            ("Space", self.pause),
            ("R", self.rewind),
            ("F", self.full),
            ("Esc", self.exit_full),
            ("Left", lambda: self.step(-1)),
            ("Right", lambda: self.step(1)),
            ("L", lambda: self.select("live")),
            ("B", lambda: self.select("baseline")),
            ("N", lambda: self.select("best")),
        ]:
            W.QShortcut(G.QKeySequence(key), self, activated=fn)
        self.poll()
        self.watcher = C.QTimer(self)
        self.watcher.timeout.connect(self.poll)
        self.watcher.start(240)
        self.timer = C.QTimer(self)
        self.timer.setTimerType(C.Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.timer.start(45)

    def build(self):
        main = W.QVBoxLayout(self)
        main.setContentsMargins(0, 0, 0, 0)
        main.setSpacing(0)
        header = box(main, False, "header", (22, 10, 22, 10), 12)
        badge = W.QLabel()
        badge.setPixmap(self.windowIcon().pixmap(36, 36))
        header.addWidget(badge)
        header.addWidget(label("GPUFree", "brand"))
        self.brand = label("ROBOTICS LAB", "accent")
        header.addWidget(self.brand)
        header.addSpacing(10)
        header.addWidget(label("宇树 G1  步态训练", "title"))
        header.addStretch()
        self.hardware = label("摩尔线程   MTT S4000")
        header.addWidget(self.hardware)
        self.health = label("等待训练数据", "pill")
        header.addWidget(self.health)

        body = box(main, False, stretch=1)
        left = box(body, True, stretch=1)
        toolbar = box(left, False, margin=(20, 10, 20, 10), gap=6)
        self.caption = label("", "accent")
        self.caption.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        toolbar.addWidget(self.caption, 1)
        self.cams = []
        for i, text in enumerate(["跟随", "侧面", "正面", "全景"]):
            b = button(text, lambda i=i: self.camera(i), "cam", True)
            self.cams.append(b)
            toolbar.addWidget(b)
        self.scene = Scene()
        self.scene.rotated.connect(lambda: self.camera(-1))
        left.addWidget(self.scene, 1)

        stats = box(left, False, margin=(21, 9, 20, 0), gap=9)
        self.pose_info = label("等待轨迹", "accent")
        stats.addWidget(self.pose_info)
        stats.addStretch()
        self.source = label("", "legend")
        self.source.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.source.setAlignment(C.Qt.AlignRight | C.Qt.AlignVCenter)
        stats.addWidget(self.source, 1)
        ctl = box(left, False, margin=(20, 10, 20, 15), gap=9)
        self.play = button("暂停", self.pause)
        self.play.setToolTip("仅暂停显示，后台训练继续运行")
        ctl.addWidget(self.play)
        self.reset = button("重播", self.rewind)
        ctl.addWidget(self.reset)
        self.slider = W.QSlider(C.Qt.Horizontal)
        self.slider.setFocusPolicy(C.Qt.NoFocus)
        self.slider.sliderPressed.connect(self.drag_start)
        self.slider.sliderReleased.connect(self.drag_end)
        self.slider.valueChanged.connect(self.seek)
        ctl.addWidget(self.slider, 1)
        self.clock = label("00.00 / 00.00 s", "clock")
        ctl.addWidget(self.clock)
        self.rate = button("1×", self.change_speed)
        self.rate.setFixedWidth(69)
        ctl.addWidget(self.rate)
        self.screen = button("全屏", self.full)
        ctl.addWidget(self.screen)

        side = box(body, True, "side", (20, 14, 20, 15), 9)
        self.side = side.parentWidget()
        head = box(side, False)
        head.addWidget(label("训练进度", "section"))
        head.addStretch()
        self.progress_text = label("", "accent")
        head.addWidget(self.progress_text)
        self.progress = W.QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(8)
        side.addWidget(self.progress)
        self.status_line = label("", "legend")
        self.status_line.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        side.addWidget(self.status_line)
        values = box(side, False, gap=4)
        self.values = {}
        for name, text in [("episodes", "已结束回合"), ("updates", "优化器更新"), ("sps", "采样步 / 秒")]:
            col = box(values, True, gap=1, stretch=1)
            col.addWidget(label(text, "legend"))
            self.values[name] = label("—", "number")
            col.addWidget(self.values[name])
        line(side)
        self.lean = Trend("lean", "训练采样  ·  平均后仰", "#ffb67c", ".1f", "°")
        self.walk = Trend("distance", "已结束回合  ·  平均前进", "#56e5c7", ".2f", " m")
        side.addWidget(self.lean, 1)
        side.addWidget(self.walk, 1)
        self.axis = label("横轴为采样步数", "legend")
        side.addWidget(self.axis)
        line(side)
        self.mode_head = box(side, False)
        self.mode_head.addWidget(label("三维画面", "section"))
        self.mode_head.addStretch()
        self.live_info = label("", "legend")
        self.mode_head.addWidget(self.live_info)
        row = box(side, False, gap=6)
        self.modes = {}
        for name, text in [("live", "训练采样"), ("baseline", "原版"), ("best", "优选评估")]:
            b = button(text, lambda name=name: self.select(name), "mode", True)
            row.addWidget(b, 1)
            self.modes[name] = b
        self.combo = W.QComboBox()
        self.combo.setFocusPolicy(C.Qt.NoFocus)
        self.combo.setMaxVisibleItems(10)
        self.combo.setSizeAdjustPolicy(W.QComboBox.AdjustToMinimumContentsLengthWithIcon)
        self.combo.setSizePolicy(W.QSizePolicy.Ignored, W.QSizePolicy.Preferred)
        self.combo.activated[int].connect(self.select_eval)
        side.addWidget(self.combo)
        self.compare = W.QGridLayout()
        self.compare.setSpacing(3)
        side.addLayout(self.compare)
        self.table = []
        for r in range(3):
            row = []
            for c, name in enumerate(["评估均值", "后仰", "前进", "通过"]):
                item = label(name if r == 0 else "—", "legend" if r == 0 else "accent" if r == 2 else "small")
                if c:
                    item.setAlignment(C.Qt.AlignRight | C.Qt.AlignVCenter)
                self.compare.addWidget(item, r, c)
                row.append(item)
            self.table.append(row)

    def camera(self, i):
        if i >= 0:
            self.scene.preset(i)
        for j, b in enumerate(self.cams):
            b.setChecked(i == j)

    def resizeEvent(self, e):
        self.side.setFixedWidth(max(332, min(448, int(self.width() * 0.281))))
        self.brand.setVisible(self.width() > 1060)
        self.hardware.setVisible(self.width() > 870)
        self.side.layout().setSpacing(5 if self.height() < 735 else 10)
        self.axis.setVisible(self.height() >= 675)
        self.screen.setVisible(self.width() > 962)
        super().resizeEvent(e)

    def show_data(self, state):
        self.data = state
        self.evals = [e for e in state.get("evals", []) if isinstance(e, dict) and e.get("path")]
        names = [str(e.get("name", i + 1)) for i, e in enumerate(self.evals)]
        if names != [self.combo.itemData(i) for i in range(1, self.combo.count())] or not self.combo.count():
            self.combo.clear()
            self.combo.addItem("选择任一轮确定性评估…")
            for name in names:
                self.combo.addItem("评估回放  ·  " + name, name)
        self.combo.setEnabled(bool(self.evals))
        self.modes["baseline"].setEnabled(bool(self.evals))
        self.modes["best"].setEnabled(bool(self.evals))
        old = number(state.get("steps")) or 0.0
        total = number(state.get("total")) or 0.0
        pct = min(1.0, max(0.0, old / total)) if total > 0 else 0
        self.progress.setValue(round(pct * 1000))
        self.progress_text.setText(f"{pct:.1%}" if total > 0 else "—")
        for name, widget in self.values.items():
            widget.setText(fmt(state.get(name)))
        rows = state.get("history") or []
        self.lean.set_rows(rows)
        self.walk.set_rows(rows)
        if self.lean.points:
            self.axis.setText(
                f"采样步数     {fmt(self.lean.points[0][0])}  →  {fmt(self.lean.points[-1][0])}"
            )
        if self.mode == "auto" and state.get("state") in ("done", "stopped", "failed") and self.evals:
            if self.playing and not self.slider.isSliderDown():
                self.mode = "best"
                self.file_id = None
        self.update_choices()

    def active(self):
        if not self.evals:
            return None
        if self.mode == "baseline":
            return self.evals[0]
        name = self.selected if self.mode == "eval" else self.data.get("best")
        return next((e for e in self.evals if e.get("name") == name), self.evals[-1])

    def update_choices(self):
        live = self.mode in ("auto", "live")
        for name, b in self.modes.items():
            b.setChecked(name == self.mode or (name == "live" and live))
        self.modes["best"].setText("优选评估" if self.data.get("best") else "最新评估")
        current = self.active()
        self.combo.setCurrentIndex(0 if live or current is None else self.evals.index(current) + 1)
        first = self.evals[0] if self.evals else {}
        # 查看原版时仍保留新一轮的对照数据，只有一组结果时留空第二行。
        candidate = current
        if current == first or live:
            newer = [e for e in self.evals if e != first]
            candidate = next(
                (e for e in newer if e.get("name") == self.data.get("best")), newer[-1] if newer else None
            )
        for row, rec in [(1, first), (2, candidate or {})]:
            title = "原版" if row == 1 else str(rec.get("name", "待评估"))
            if len(title) > 11:
                title = "优选" if rec.get("name") == self.data.get("best") else "最新" if live else "所选"
            vals = [
                title,
                fmt(rec.get("lean"), ".1f", "°"),
                fmt(rec.get("distance"), ".2f", " m"),
                fmt(rec.get("passed")) + "/" + fmt(rec.get("total")) if rec else "—",
            ]
            for w, val in zip(self.table[row], vals):
                w.setText(val)
                w.setToolTip(str(rec.get("name", "")))

    def select_eval(self, index):
        if index > 0:
            self.selected = self.combo.itemData(index)
            self.select("eval")
        else:
            self.update_choices()

    def select(self, mode):
        if mode not in ("auto", "live") and not self.evals:
            return
        self.mode = mode
        self.file_id = None
        self.update_choices()
        self.set_playing(True)
        self.load_frames()

    def poll(self):
        path = BASE / "status.json"
        try:
            new = stamp(path)
            if new != self.status_id:
                state = json.loads(path.read_text())
                if isinstance(state, dict):
                    self.show_data(state)
                    self.status_id = new
        except (OSError, ValueError, TypeError):
            if not self.data:
                self.show_data({"state": "waiting"})
        state = self.data.get("state", "waiting")
        now = time.time()
        gap = now - self.status_id[0] / 1e9 if self.status_id else 0.0
        stale = gap > 90 and state in ("training", "evaluating", "starting")
        status = "进度暂未更新" if stale else STATES.get(state, str(state))
        tag = str(self.data.get("run", "")).strip()
        self.health.setText(("  ·  ".join(x for x in [tag, status] if x))[:36])
        name = "warn" if stale or state in ("failed", "paused", "stopped") else "pill"
        if self.health.objectName() != name:
            self.health.setObjectName(name)
            self.health.style().unpolish(self.health)
            self.health.style().polish(self.health)
        text = f"{fmt(self.data.get('steps'))} / {fmt(self.data.get('total'))} 步"
        if self.status_id:
            text += "    ·    " + age(gap) + "更新"
        message = str(self.data.get("message", ""))
        self.status_line.setText(text)
        self.status_line.setToolTip(message or text)
        self.health.setToolTip(message)
        self.load_frames()

    def load_frames(self):
        live = self.mode in ("auto", "live")
        rec = self.active()
        name = str(rec.get("name", "")) if rec else ""
        self.caption.setText(
            (
                "训练采样    ·    随机探索"
                if self.data.get("state") == "training"
                else "历史训练采样    ·    随机探索"
            )
            if live
            else "确定性评估    ·    " + name
        )
        path = BASE / "live.npz" if live else BASE / rec["path"] if rec else None
        try:
            if not path:
                raise FileNotFoundError
            identity = (path, *stamp(path))
            if live:
                self.live_info.setText(age(time.time() - identity[1] / 1e9) + "采样")
            else:
                self.live_info.setText("0 号环境")
            if (
                self.file_id == identity
                or self.slider.isSliderDown()
                or (not self.playing and self.frames is not None)
            ):
                return
            with np.load(path, allow_pickle=False) as archive:
                q = archive["qpos"]
                if q.ndim == 3:
                    q = q[:, 0, :]
                if q.ndim == 1:
                    q = q[None, :]
                if q.ndim != 2 or q.shape[1] != 36 or not np.isfinite(q).all():
                    raise ValueError("无效位姿")
                if not live:
                    n = int(number(rec.get("steps")) or 500)
                    q = q[: min(500, n)]
                if not len(q):
                    raise ValueError("轨迹为空")
                dt = float(np.asarray(archive.get("dt", 0.02)).reshape(-1)[0])
                if not 0.0001 <= dt <= 1:
                    dt = 0.02
        except (OSError, EOFError, BadZipFile, ValueError, KeyError, IndexError, TypeError):
            if self.file_id is None or self.file_id[0] != path:
                if self.frames is not None:
                    self.scene.pose(self.scene.m.key_qpos[0])
                self.frames = None
                self.file_id = None
                self.pose_info.setText("等待训练采样…" if live else "等待所选轨迹…")
                self.source.setText("就绪后自动显示")
                self.clock.setText("00.00 / 00.00 s")
                self.live_info.setText("等待数据")
                self.slider.setRange(0, 0)
            return
        start = 0
        if live and self.frames is not None and self.file_id is not None and self.file_id[0] == path:
            match = np.flatnonzero(np.all(q == self.frames[self.index], axis=1))
            if len(match):
                start = min(int(match[-1]) + 1, len(q) - 1)
        self.frames, self.dt, self.file_id = q, dt, identity
        self.slider.blockSignals(True)
        self.slider.setRange(0, len(q) - 1)
        self.slider.blockSignals(False)
        self.last_tick = time.monotonic()
        self.seek(start)

    def render(self, index):
        if self.frames is None:
            return
        self.index = min(max(index, 0), len(self.frames) - 1)
        q = self.frames[self.index]
        self.scene.pose(q)
        # 躯干局部前轴在世界 Z 方向的投影。后仰为正，前倾为负。
        lean = math.degrees(math.asin(np.clip(self.scene.data.xmat[self.torso, 6], -1.0, 1.0)))
        direction = "后仰" if lean >= 0 else "前倾"
        x = q[0] if abs(q[0]) >= 0.005 else 0.0
        self.pose_info.setText(f"{direction} {abs(lean):4.1f}°     ·     前进 {x:.2f} m")
        self.clock.setText(f"{(self.index + 1) * self.dt:05.2f} / {len(self.frames) * self.dt:05.2f} s")
        self.slider.blockSignals(True)
        self.slider.setValue(self.index)
        self.slider.blockSignals(False)
        self.note()

    def note(self):
        if self.frames is None:
            return
        if not self.playing:
            txt = "画面暂停  ·  不影响训练进程"
        elif self.mode in ("auto", "live"):
            txt = (
                "最近采样片段  ·  随训练更新"
                if self.data.get("state") == "training"
                else "最近训练片段  ·  循环回放"
            )
        else:
            txt = "评估回放  ·  0 号环境"
        self.source.setText(txt)

    def seek(self, i):
        self.elapsed = i * self.dt
        self.render(i)

    def set_playing(self, playing):
        self.playing = playing
        self.play.setText("暂停" if playing else "播放")
        self.last_tick = time.monotonic()
        if (
            playing
            and self.mode == "auto"
            and self.data.get("state") in ("done", "stopped", "failed")
            and self.evals
        ):
            self.mode = "best"
            self.file_id = None
            self.update_choices()
            self.load_frames()
        self.note()

    def pause(self):
        self.set_playing(not self.playing)

    def rewind(self):
        self.set_playing(True)
        self.seek(0)

    def step(self, amount):
        if self.frames is not None:
            self.set_playing(False)
            self.seek(min(len(self.frames) - 1, max(0, self.index + amount)))

    def drag_start(self):
        self.was_playing = self.playing
        self.set_playing(False)

    def drag_end(self):
        self.set_playing(self.was_playing)

    def change_speed(self):
        self.speed = {1.0: 0.5, 0.5: 0.25, 0.25: 2.0, 2.0: 1.0}[self.speed]
        self.rate.setText(f"{self.speed:g}×")

    def tick(self):
        now = time.monotonic()
        delta = min(0.2, now - self.last_tick)
        self.last_tick = now
        if self.frames is None or self.isMinimized() or not self.playing or self.slider.isSliderDown():
            return
        self.elapsed += delta * self.speed
        duration = len(self.frames) * self.dt
        if self.elapsed >= duration + 0.4:
            # 训练采样率低于控制频率时短暂停留在末帧，切勿倒回过期的片段。
            live = self.mode in ("live", "auto") and self.data.get("state") == "training"
            if live and self.file_id and time.time() - self.file_id[1] / 1e9 < 3.0:
                self.elapsed = duration
            else:
                self.elapsed = 0.0
        i = min(len(self.frames) - 1, int(self.elapsed / self.dt))
        if i != self.index:
            self.render(i)

    def full(self):
        if self.isFullScreen():
            self.exit_full()
        else:
            self.was_max = self.isMaximized()
            self.showFullScreen()
            self.screen.setText("退出")

    def exit_full(self):
        if self.isFullScreen():
            self.showMaximized() if self.was_max else self.showNormal()
            self.screen.setText("全屏")


if __name__ == "__main__":
    fmt_gl = G.QSurfaceFormat()
    fmt_gl.setVersion(3, 3)
    fmt_gl.setProfile(fmt_gl.CoreProfile)
    fmt_gl.setDepthBufferSize(24)
    fmt_gl.setSamples(4)
    G.QSurfaceFormat.setDefaultFormat(fmt_gl)
    app = W.QApplication([])
    lock = C.QLockFile(str(BASE / "view.lock" if BASE != ROOT / "gait" else ROOT / "logs/train-view.lock"))
    if not lock.tryLock(100):
        subprocess.run(["wmctrl", "-a", TITLE])
        sys.exit()
    viewer = TrainView()
    viewer.resize(1280, 800)
    viewer.showMaximized()
    result = app.exec_()
    lock.unlock()
    sys.exit(result)
