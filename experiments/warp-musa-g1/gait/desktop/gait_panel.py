"""桌面布局与步态曲线。"""

from pathlib import Path
from PyQt5 import QtWidgets as W, QtGui as G, QtCore as C
from gait_scene import Scene

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def label(text, name="small"):
    w = W.QLabel(text)
    w.setObjectName(name)
    return w


def button(text, action, name="control", toggle=False):
    w = W.QPushButton(text)
    w.setObjectName(name)
    w.setCheckable(toggle)
    w.setCursor(C.Qt.PointingHandCursor)
    w.setFocusPolicy(C.Qt.NoFocus)
    w.clicked.connect(lambda _: action())
    return w


def box(where, vertical, name="", margin=(0, 0, 0, 0), gap=0, stretch=0):
    w = W.QFrame()
    w.setObjectName(name)
    lay = (W.QVBoxLayout if vertical else W.QHBoxLayout)(w)
    lay.setContentsMargins(*margin)
    lay.setSpacing(gap)
    where.addWidget(w, stretch)
    return lay


def line(where):
    separator = W.QFrame()
    separator.setObjectName("line")
    where.addWidget(separator)


class Chart(W.QWidget):
    def __init__(self):
        super().__init__()
        self.y = []
        self.setMinimumHeight(74)
        self.setMaximumHeight(155)
        self.setSizePolicy(W.QSizePolicy.Expanding, W.QSizePolicy.Expanding)

    def paintEvent(self, e):
        p = G.QPainter(self)
        p.setRenderHint(G.QPainter.Antialiasing)
        w, h = self.width() - 30, self.height() - 32
        font = p.font()
        font.setPixelSize(12)
        p.setFont(font)
        for i in range(4):
            p.setPen(G.QColor("#93a5bb"))
            p.drawText(2, 11 + i * h // 3, str(6 - 2 * i))
            p.setPen(G.QPen(G.QColor("#2a3b4f"), 1, C.Qt.DashLine))
            p.drawLine(22, 7 + i * h // 3, w + 22, 7 + i * h // 3)
        limit = 0.06
        p.setPen(G.QColor("#93a5bb"))
        for i, t in enumerate(["0 s", "5 s", "10 s"]):
            p.drawText(22 + i * (w - 24) // 2, h + 29, t)
        for j, col in enumerate(["#58e6c6", "#ffb47d"]):
            path = G.QPainterPath()
            for i, row in enumerate(self.y):
                x = 22 + w * i / 499
                y = h + 7 - min(1, max(0, row[j] / limit)) * h
                if i == 0:
                    path.moveTo(x, y)
                else:
                    path.lineTo(x, y)
            p.setPen(G.QPen(G.QColor(col), 2.2))
            p.setBrush(C.Qt.NoBrush)
            p.drawPath(path)
            if len(self.y):
                p.setBrush(G.QColor(col))
                p.drawEllipse(path.currentPosition(), 2.2, 2.2)
        p.end()


class Panel(W.QWidget):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("GPUFree G1 · 续训版行走实验")
        self.setWindowIcon(G.QIcon(str(HERE / "gait-icon.svg")))
        self.setObjectName("app")
        self.setStyleSheet((HERE / "gait-style.qss").read_text())
        main = W.QVBoxLayout(self)
        main.setSpacing(0)
        main.setContentsMargins(0, 0, 0, 0)
        head = box(main, False, "header", (25, 12, 24, 12), 13)
        self.badge = W.QLabel()
        self.badge.setPixmap(self.windowIcon().pixmap(38, 38))
        head.addWidget(self.badge)
        head.addWidget(label("GPUFree", "brand"))
        self.brand = label("ROBOTICS LAB", "accent")
        head.addWidget(self.brand)
        head.addSpacing(9)
        head.addWidget(label("宇树 G1   续训版步态", "title"))
        head.addStretch()
        self.gpu = label("摩尔线程  MTT S4000", "small")
        head.addWidget(self.gpu)
        self.live = button("启动现场仿真", self.begin, "primary", True)
        self.live.setToolTip("使用 S4000 运行续训策略及配套步态适配器，展示 0 号环境")
        head.addWidget(self.live)
        body = box(main, False, stretch=1)
        stage = box(body, True, stretch=1)
        sub = box(stage, False, "bar", (23, 10, 20, 10), 7)
        self.status = label("", "accent")
        sub.addWidget(self.status)
        sub.addStretch()
        self.cams = []
        for i, t in enumerate(["跟随", "侧面", "正面", "全景"]):
            b = button(t, lambda i=i: self.choose_camera(i), "cam", True)
            self.cams.append(b)
            sub.addWidget(b)
        self.cams[0].setChecked(True)
        self.scene = Scene()
        self.scene.rotated.connect(lambda: self.choose_camera(-1))
        stage.addWidget(self.scene, 1)
        tips = box(stage, False, "tips", (23, 8, 20, 0), 10)
        self.note = label("")
        tips.addWidget(self.note)
        tips.addStretch()
        self.help = label("拖动旋转   ·   滚轮缩放   ·   F 全屏")
        tips.addWidget(self.help)
        ctl = box(stage, False, "controls", (22, 12, 22, 17), 11)
        self.play = button("暂停", self.pause)
        self.play.setFixedWidth(78)
        ctl.addWidget(self.play)
        self.back = button("重播", self.restart)
        ctl.addWidget(self.back)
        self.slider = W.QSlider(C.Qt.Horizontal)
        self.slider.setFocusPolicy(C.Qt.NoFocus)
        ctl.addWidget(self.slider, 1)
        self.clock = label("00.00 / 10.00 s", "clock")
        ctl.addWidget(self.clock)
        self.speed = button("1.0×", self.change_speed)
        self.speed.setFixedWidth(76)
        ctl.addWidget(self.speed)
        self.screen = button("全屏", self.full)
        ctl.addWidget(self.screen)
        side = box(body, True, "side", (23, 18, 23, 17), 9)
        self.sidebar = side.parentWidget()
        title = box(side, False)
        title.addWidget(label("训练阶段", "section"))
        title.addStretch()
        title.addWidget(label("3D 轨迹回放"))
        self.stages = []
        for i, (_, _, name, desc) in enumerate(self.stages_data):
            t = f"{name}       {desc}"
            b = button(t, lambda i=i: self.load(i), "stage", True)
            self.stages.append(b)
            side.addWidget(b)
        side.addSpacing(4)
        line(side)
        s = box(side, False)
        s.addWidget(label("当前回合", "section"))
        s.addStretch()
        self.simtime = label("控制频率  50 Hz", "accent")
        s.addWidget(self.simtime)
        vals = box(side, False, gap=9)
        nums = []
        for i, t in enumerate(["前进距离 / m", "双脚交替 / 次"]):
            col = box(vals, True, gap=1, stretch=1)
            col.addWidget(label(t))
            num = label("—", "value")
            nums.append(num)
            col.addWidget(num)
        self.distance, self.steps = nums
        self.graph = Chart()
        s = box(side, False)
        s.addWidget(label("足部高度 / cm"))
        s.addStretch()
        s.addWidget(
            label('<span style="color:#58e6c6">●  左脚</span>　<span style="color:#ffb47d">●  右脚</span>')
        )
        side.addWidget(self.graph, 1)
        line(side)
        self.info = label("目标为 10 秒不倒，前进至少 1 米，双脚交替至少 6 次。")
        self.info.setWordWrap(True)
        side.addWidget(self.info)
        self.video = button("观看原版与续训版对比", self.show_video)
        side.addWidget(self.video)

    def choose_camera(self, i):
        if i >= 0:
            self.scene.preset(i)
        for j, b in enumerate(self.cams):
            b.setChecked(i == j)

    def resizeEvent(self, e):
        self.sidebar.setFixedWidth(max(290, min(390, int(self.width() * 0.234))))
        self.brand.setVisible(self.width() > 1060)
        self.gpu.setVisible(self.width() > 885)
        self.help.setVisible(self.width() > 1090)
        self.info.setVisible(self.height() > 655)
        self.screen.setVisible(self.width() > 970)
        self.sidebar.layout().setSpacing(6 if self.height() < 735 else 12)
        super().resizeEvent(e)
