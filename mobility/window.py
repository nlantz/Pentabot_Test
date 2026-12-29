"""Optional keyboard speeds for the existing Qt pilot. Gamepad input stays analog."""

from dataclasses import replace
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
        super().__init__(game, out=out)
        self.keyboard = SpeedKeys(profile=self.keyboard.profile)
        self.setWindowTitle("Pentabot   /   Locomotion")

    def keyPressEvent(self, event):
        speeds = {"1": 0.12, "2": 0.30, "3": 1.0}
        if event.text() in speeds:
            self.keyboard.factor = speeds[event.text()]
            self.dirty = True
        else:
            super().keyPressEvent(event)

    def draw(self):
        super().draw()
        if self.replay or self.game.ended:
            return
        speed = getattr(self.keyboard, "factor", 1.0)
        self.hints.setText(
            f"WASD   ·   Keyboard speed {speed:.2f} m/s   ·   1 crawl   2 walk   3 run   ·   Q/E turn\n"
            "J jump or wall push   ·   Hold B to brace or C to climb   ·   X cancel   ·   Space pause   ·   R reset   ·   V replay"
        )


def window(game, out):
    app = QApplication([])
    view = SpiderWindow(game, out)
    view.show()
    return app.exec()
