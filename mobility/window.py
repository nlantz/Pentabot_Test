"""Optional keyboard speeds for the existing Qt pilot. Gamepad input stays analog."""

from dataclasses import replace
from math import degrees, hypot
from time import monotonic
from PySide6.QtCore import Qt
from workbench.design import PERIOD
from PySide6.QtWidgets import QApplication
from workbench.devices import Device
from workbench.pilot import Pilot


class SpeedKeys(Device):
    factor = 1.0

    def read(self, t):
        cmd = super().read(t)
        return replace(cmd, move=tuple(self.factor * x for x in cmd.move))


class SpiderWindow(Pilot):
    def __init__(self, game, out):
        self.last_draw = 0.0
        # The offscreen renderer resolves this buffer on every redraw.
        # Single-sample rendering keeps the display responsive on software GL.
        game.world.model.vis.quality.offsamples = 0
        super().__init__(game, out=out)
        self.timer.setTimerType(Qt.PreciseTimer)
        self.timer.setInterval(2)
        self.keyboard = SpeedKeys(profile=self.keyboard.profile)
        self.setWindowTitle("Pentabot   /   Locomotion")

    def keyPressEvent(self, event):
        speeds = {Qt.Key_1: 0.12, Qt.Key_2: 0.30, Qt.Key_3: 1.0}
        if event.key() in (Qt.Key_Plus, Qt.Key_Equal, Qt.Key_Minus):
            delta = -0.05 if event.key() == Qt.Key_Minus else 0.05
            self.keyboard.factor = round(min(1.0, max(0.05, self.keyboard.factor + delta)), 2)
            self.dirty = True
        elif event.key() in speeds:
            self.keyboard.factor = speeds[event.key()]
            self.dirty = True
        else:
            super().keyPressEvent(event)

    def tick(self):
        # Anchor each live decision to the preceding deadline. Rendering can
        # take more than one control period on a software OpenGL device.
        # Poll controls anew for every tick, and bound any catch-up after stalls.
        due = self.next_step
        paused = self.frozen
        super().tick()
        if not (paused or self.frozen or self.replay or self.slow) and self.next_step != due:
            self.next_step = max(due + PERIOD, self.next_step - 3 * PERIOD)

    def draw(self):
        now = monotonic()
        if not self.dirty:
            return
        if not (self.frozen or self.replay or self.slow):
            if now >= self.next_step and now - self.last_draw < 0.095:
                return
        self.last_draw = now
        super().draw()
        if self.replay or self.game.ended:
            return
        speed = getattr(self.keyboard, "factor", 1.0)
        d = self.game.driver
        values = self.game.world.sensors.inspect()
        pressed = " ".join(str(i + 1) if x else "·" for i, x in enumerate(values["switches"]["value"]))
        gyro = values["imu"]["value"][5]
        status = "LIVE"
        if self.frozen:
            resume = "WASD or Space" if self.focus_paused else "Space"
            status = f"PAUSED   ·   {resume} to resume"
        frame = self.game.frames[-1] if self.game.frames else {}
        move = frame["cmd"]["move"] if frame else (0.0, 0.0)
        turn = frame["cmd"]["yaw"] if frame else 0.0
        msg = frame.get("reason", "")
        if not msg and d.active == "flight":
            msg = (
                "Coasting"
                if getattr(d, "touched", False)
                else "Reach   ·   Press jump again for a wall push"
            )
        self.hud.setText(
            f"{status}   {self.game.time:.1f} s    ·    {self.game.world.scene}    ·    {d.active.upper()}    {msg}\n"
            f"Requested {hypot(*move):.2f} m/s    ·    Turn {degrees(turn):+.0f}°/s    ·    Gyro {degrees(gyro):+.0f}°/s    ·    Tip contact   {pressed}"
        )
        pad = self.reader.pad
        if pad:
            self.hints.setText(
                f"{pad.name}    ·    Analog movement    ·    Jump twice for a wall push\n{pad.hints()}"
            )
        else:
            self.hints.setText(
                f"WASD   ·   Keyboard {speed:.2f} m/s   ·   1 crawl   2 walk   3 run   +/− adjust   ·   Q/E turn\n"
                "J jump or wall push   ·   Hold B to brace or C to climb   ·   X cancel   ·   Space pause   ·   R reset   ·   V replay"
            )


def window(game, out):
    app = QApplication([])
    view = SpiderWindow(game, out)
    view.show()
    return app.exec()
