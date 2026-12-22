"""续训版宇树 G1 独立桌面演示。保留原始实验入口。"""

import json
import math
import subprocess
import sys
from time import monotonic

import numpy as np
from PyQt5 import QtCore as C, QtGui as G, QtWidgets as W
from gait_panel import HERE, ROOT, Panel

DELIVERY = ROOT / "gait/delivery"
RECORDS = ROOT / "records"
TITLE = "GPUFree G1 · 续训版行走实验"
STAGES = [
    (RECORDS / "r01-random-pilot", "before", "初始策略", "失去平衡"),
    (RECORDS / "r07-v4-weight-shift", "after", "第 07 轮", "原地踏步"),
    (RECORDS / "r14-independent-seed20261213", "reloaded", "原版 R14", "向前行走"),
    (DELIVERY, "reloaded", "续训版", "步态调整"),
]


class Demo(Panel):
    stages_data = STAGES

    def __init__(self):
        super().__init__()
        self.proc = None
        self.log = None
        self.clip = None
        self.rate = 1.0
        self.slider.sliderPressed.connect(self.scrub_start)
        self.slider.sliderReleased.connect(self.scrub_end)
        self.slider.valueChanged.connect(self.seek)
        self.timer = C.QTimer(self)
        self.timer.setTimerType(C.Qt.PreciseTimer)
        self.timer.timeout.connect(self.tick)
        self.load(3)
        self.timer.start(33)
        for key, slot in [
            ("Space", self.pause),
            ("R", self.restart),
            ("F", self.full),
            ("Esc", self.exit_full),
            ("Left", lambda: self.skip(-1)),
            ("Right", lambda: self.skip(1)),
        ]:
            W.QShortcut(G.QKeySequence(key), self, activated=slot)
        for i in range(4):
            W.QShortcut(G.QKeySequence(str(i + 1)), self, activated=lambda i=i: self.load(i))
        self.choose_camera(1)

    def load(self, i):
        if self.proc is not None:
            self.stop_live()
        self.which = i
        path, prefix, name, desc = STAGES[i]
        row = json.loads((path / f"{prefix}-evaluation.json").read_text())[0]
        n = int(row["steps"])
        with np.load(path / f"{prefix}-trajectories.npz", allow_pickle=False) as raw:
            self.q = raw["qpos"][:n, 0].copy()
            self.feet = raw["feet"][:n, 0, :, 2].copy()
        self.status.setText(f"●   轨迹回放    /    {name}")
        self.note.setText(f"环境 0   ·   {n * 0.02:.2f} 秒   ·   前进 {self.q[-1, 0]:.2f} 米")
        for j, b in enumerate(self.stages):
            b.setChecked(j == i)
        self.set_range(n)
        self.restart()

    def set_range(self, n):
        self.n = n
        self.slider.blockSignals(True)
        self.slider.setRange(0, max(1, n - 1))
        self.slider.blockSignals(False)
        self.clock.setMinimumWidth(135)

    def render(self, index):
        self.idx = index
        q = self.q[index]
        heights = self.feet[: index + 1]
        delta = heights[:, 0] - heights[:, 1]
        sides = np.sign(delta[np.abs(delta) > 0.015])
        count = int(np.count_nonzero(np.diff(sides)))
        self.scene.pose(q)
        self.distance.setText(f"{q[0]:.3f}")
        self.steps.setText(str(count))
        self.clock.setText(f"{(index + 1) * 0.02:05.2f} / {self.n * 0.02:05.2f} s")
        self.graph.y = heights
        self.graph.update()
        self.slider.blockSignals(True)
        self.slider.setValue(index)
        self.slider.blockSignals(False)
        torso = self.scene.m.body("torso_link").id
        pitch = math.degrees(math.asin(np.clip(self.scene.data.xmat[torso, 6], -1, 1)))
        self.simtime.setText(("躯干后仰" if pitch >= 0 else "躯干前倾") + f"  {abs(pitch):.1f}°")

    def restart(self):
        if self.proc is not None:
            return
        self.elapsed = 0.0
        self.last = monotonic()
        self.playing = True
        self.play.setText("暂停")
        self.render(0)

    def pause(self):
        if self.proc is not None:
            return
        self.playing = not self.playing
        self.play.setText("暂停" if self.playing else "播放")
        self.last = monotonic()

    def tick(self):
        if self.proc is not None or not self.playing or self.isMinimized() or self.slider.isSliderDown():
            self.last = monotonic()
            return
        now = monotonic()
        self.elapsed += min(0.2, now - self.last) * self.rate
        self.last = now
        if self.elapsed >= self.n * 0.02 + 0.72:
            self.elapsed = 0
        i = min(self.n - 1, int(self.elapsed * 50))
        if i != self.idx:
            self.render(i)

    def scrub_start(self):
        self.was_playing = self.playing
        if self.playing:
            self.pause()

    def scrub_end(self):
        if self.was_playing and not self.playing:
            self.pause()

    def seek(self, i):
        if self.proc is not None:
            return
        self.elapsed = 0.02 * i
        self.render(i)

    def skip(self, step):
        if self.proc is not None:
            return
        if self.playing:
            self.pause()
        self.seek(min(max(0, self.idx + step), self.n - 1))

    def change_speed(self):
        self.rate = {1.0: 0.5, 0.5: 0.25, 0.25: 2.0, 2.0: 1.0}[self.rate]
        self.speed.setText(f"{self.rate:g}×")

    def full(self):
        if self.isFullScreen():
            self.exit_full()
        else:
            self.was_max = self.isMaximized()
            self.showFullScreen()
            self.screen.setText("退出")

    def exit_full(self):
        if self.isFullScreen():
            if self.was_max:
                self.showMaximized()
            else:
                self.showNormal()
            self.screen.setText("全屏")

    def show_video(self):
        if self.clip and self.clip.state() != C.QProcess.NotRunning:
            return
        video = DELIVERY / "G1-compare.mp4"
        if not video.is_file():
            self.note.setText("对比视频正在准备，请稍后再试")
            return
        self.resume_after_video = self.playing
        if self.playing:
            self.pause()
        self.clip = C.QProcess(self)
        self.clip.finished.connect(self.clip_done)
        self.clip.setStandardErrorFile(str(ROOT / "logs/gait-video.log"))
        screen = W.QApplication.primaryScreen().availableGeometry()
        w = int(min(1600, screen.width() * 0.88, screen.height() * 0.84 * 16 / 9))
        self.clip.start(
            "/usr/bin/ffplay",
            [
                "-loglevel",
                "error",
                "-an",
                "-autoexit",
                "-x",
                str(w),
                "-y",
                str(w * 9 // 16),
                "-window_title",
                "G1  ·  原版与续训版对比",
                str(video),
            ],
        )

    def clip_done(self):
        if self.resume_after_video and not self.playing and self.proc is None:
            self.pause()

    def controls(self, enabled):
        for w in [self.play, self.back, self.speed, self.slider, self.video]:
            w.setEnabled(enabled)
        self.live.setChecked(not enabled)
        self.live.setText("启动现场仿真" if enabled else "停止仿真")

    def begin(self):
        if self.proc is not None:
            self.load(self.which)
            return
        self.rate = 1.0
        self.controls(False)
        self.playing = False
        self.play.setText("播放")
        self.status.setText("●   正在加载 S4000 仿真环境…")
        self.note.setText("正在校验续训版策略和步态适配参数")
        self.steps.setText("—")
        self.distance.setText("—")
        self.clock.setText("00.00 / 10.00 s")
        self.graph.y = []
        self.graph.update()
        self.set_range(500)
        self.slider.blockSignals(True)
        self.slider.setValue(0)
        self.slider.blockSignals(False)
        self.speed.setText("计算中")
        self.simtime.setText("仿真时钟")
        self.speed.setToolTip("计算中显示仿真时间与实际耗时之比")
        self.scene.pose(self.scene.m.key_qpos[0])
        for b in self.stages:
            b.setChecked(False)
        self.count = 0
        self.started = None
        self.real_end = False
        self.q = np.zeros((500, 36))
        self.feet = np.zeros((500, 2))
        self.log = open(ROOT / "logs/gait-last-simulation.log", "wb")
        self.proc = p = C.QProcess(self)
        p.setProcessChannelMode(C.QProcess.MergedChannels)
        p.readyReadStandardOutput.connect(self.collect)
        p.finished.connect(self.finished)
        p.start(sys.executable, ["-u", str(HERE / "gait_live.py"), "--once"])

    def collect(self):
        if self.proc is None:
            return
        count = self.count
        while self.proc.canReadLine():
            line = bytes(self.proc.readLine())
            if line.startswith(b"G1FRAME "):
                r = json.loads(line[8:])
                j = r["step"] - 1
                if self.count != j or j >= 500:
                    self.log.write(b"Unexpected frame sequence\n")
                    self.proc.kill()
                    return
                self.real_end = r["fallen"] or j == 499
                if not j:
                    self.started = monotonic()
                self.q[j] = r["qpos"]
                self.feet[j] = np.asarray(r["feet"])[:, 2]
                self.count += 1
            else:
                self.log.write(line)
                self.log.flush()
        if self.count > count:
            if count == 0:
                self.status.setText("●   现场仿真    /    MUSA  ·  续训版")
                self.note.setText("S4000 现场计算   ·   倍速按实际耗时显示")
            if self.count > 5:
                ratio = (self.count - 1) * 0.02 / max(0.01, monotonic() - self.started)
                self.speed.setText(f"{ratio:.2f}×")
            self.render(self.count - 1)

    def stop_live(self):
        p, self.proc = self.proc, None
        p.readyReadStandardOutput.disconnect()
        p.finished.disconnect()
        if p.state() != C.QProcess.NotRunning:
            p.terminate()
            if not p.waitForFinished(1200):
                p.kill()
                p.waitForFinished(1000)
        self.log.close()
        self.speed.setText(f"{self.rate:g}×")
        self.speed.setToolTip("切换回放速度")
        self.simtime.setText("控制频率  50 Hz")
        p.deleteLater()
        self.controls(True)

    def finished(self, code, exitstatus):
        self.collect()
        self.stop_live()
        if not self.real_end or exitstatus != C.QProcess.NormalExit:
            self.load(3)
            self.note.setText("仿真中断，已切回续训轨迹。详见 logs/gait-last-simulation.log")
            return
        self.set_range(self.count)
        self.render(self.count - 1)
        self.status.setText("●   本次仿真回放    /    续训版")
        self.note.setText(
            f"本次通过  ·  10 秒前进 {self.q[self.count - 1, 0]:.2f} 米  ·  正在回放"
            if not code
            else "未达到行走标准  ·  正在回放"
        )
        self.elapsed = self.count * 0.02
        self.last = monotonic()
        self.playing = True
        self.play.setText("暂停")

    def closeEvent(self, e):
        if self.proc is not None:
            self.stop_live()
        if self.clip and self.clip.state() != C.QProcess.NotRunning:
            self.clip.terminate()
            self.clip.waitForFinished(800)
        super().closeEvent(e)


if __name__ == "__main__":
    fmt = G.QSurfaceFormat()
    fmt.setVersion(3, 3)
    fmt.setProfile(fmt.CoreProfile)
    fmt.setDepthBufferSize(24)
    fmt.setSamples(4)
    G.QSurfaceFormat.setDefaultFormat(fmt)
    app = W.QApplication([])
    lock = C.QLockFile(str(ROOT / "logs/gait-desktop.lock"))
    if not lock.tryLock(50):
        subprocess.run(["wmctrl", "-a", TITLE])
        sys.exit()
    demo = Demo()
    demo.resize(1280, 800)
    demo.showMaximized()
    result = app.exec_()
    lock.unlock()
    sys.exit(result)
