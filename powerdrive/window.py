"""Use the WASD pilot with SI keyboard presets and a 2 m/s full-stick request."""

import argparse
from math import hypot
from pathlib import Path
from time import time_ns
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication
from mobility.window import SpiderWindow
from .model import game, profile
from .scenarios import SPEED


DEFAULT = "turnover"


class PoweredWindow(SpiderWindow):
    def __init__(self, g, out):
        super().__init__(g, out)
        self.keyboard.factor = 0.30 / SPEED
        self.setWindowTitle("Pentabot   /   Powered locomotion")

    def keyPressEvent(self, event):
        presets = {Qt.Key_1: 0.12, Qt.Key_2: 0.30, Qt.Key_3: 1.0, Qt.Key_4: SPEED}
        d = self.game.driver
        if event.key() == Qt.Key_H and "boost" in getattr(d, "p", {}):
            if not event.isAutoRepeat():
                d.set_height(not d.high)
        elif event.key() in presets:
            self.keyboard.factor = presets[event.key()] / SPEED
        elif event.key() in (Qt.Key_Minus, Qt.Key_Plus, Qt.Key_Equal):
            change = -0.05 if event.key() == Qt.Key_Minus else 0.05
            speed = round(self.keyboard.factor * SPEED + change, 2)
            self.keyboard.factor = min(SPEED, max(0.05, speed)) / SPEED
        else:
            return super().keyPressEvent(event)
        self.dirty = True

    def draw(self):
        old = self.last_draw
        super().draw()
        if self.last_draw == old or self.replay or self.game.ended:
            return
        v = hypot(*self.game.frames[-1]["cmd"]["move"]) if self.game.frames else 0.0
        self.hud.setText(
            self.hud.text().replace(f"Requested {v:.2f} m/s", f"Requested {v*SPEED:.2f} m/s")
        )
        d = self.game.driver
        if "boost" in getattr(d, "p", {}):
            mode = "HIGH" if d.high else "QUICK"
            self.hud.setText(self.hud.text() + f"   ·   H standing jump {mode}")
        if not self.reader.pad:
            speed = getattr(self.keyboard, "factor", 0.30 / SPEED) * SPEED
            self.hints.setText(
                f"WASD   ·   Keyboard {speed:.2f} m/s   ·   1 crawl   2 walk   3 jog   4 sprint   +/− adjust   ·   Q/E turn\n"
                "J jump   ·   J again for a wall push   ·   B brace   ·   X cancel   ·   Space pause   ·   R reset   ·   V replay"
            )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("profile", nargs="?", default=DEFAULT)
    parser.add_argument("--scene", choices=["empty", "obstacle"], default="empty")
    parser.add_argument("--inverted", action="store_true")
    parser.add_argument("--replay", type=Path)
    args = parser.parse_args()
    if args.replay:
        from mobility.evidence import read
        from workbench.pilot import window

        return window(record=read(args.replay))
    app = QApplication([])
    g = game(profile(args.profile), args.scene, inverted=args.inverted)
    view = PoweredWindow(g, Path("runs") / f"powered-{time_ns()}.json")
    view.show()
    return app.exec()


if __name__ == "__main__":
    main()
