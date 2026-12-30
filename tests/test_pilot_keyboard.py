"""Exercise real Qt focus changes and key events against the live driving path."""

import os
from pathlib import Path
import subprocess
import sys


def test_pilot_keyboard(tmp_path):
    subprocess.run(
        [sys.executable, __file__, str(tmp_path)],
        check=True,
        timeout=60,
        env=dict(os.environ, MUJOCO_GL="egl", QT_QPA_PLATFORM="offscreen", PYTHONPATH=str(Path.cwd())),
    )


if __name__ == "__main__":
    from PySide6.QtCore import QEvent, Qt
    from PySide6.QtGui import QKeyEvent
    from PySide6.QtTest import QTest
    from PySide6.QtWidgets import QApplication, QWidget
    from mobility.benchmark import SPEC
    from mobility.pilot import game
    from mobility.window import SpiderWindow
    from workbench.devices import Device

    app = QApplication([])
    view = SpiderWindow(game(SPEC, "best"), Path(sys.argv[1]) / "drive.json")
    view.timer.stop()
    view.renderer.stop()
    view.reader.disconnect()
    view.reader.poll = lambda: False
    view.show()
    app.processEvents()
    window = view.windowHandle()
    other = QWidget()

    def tick():
        view.next_step = 0
        view.tick()
        return tuple(view.game.frames[-1]["cmd"]["move"])

    def refocus():
        other.show()
        other.activateWindow()
        app.processEvents()
        assert view.frozen and not view.keyboard.held
        view.draw()
        assert "PAUSED" in view.hud.text()
        view.activateWindow()
        app.processEvents()
        assert view.isActiveWindow()

    try:
        QTest.keyClick(window, Qt.Key_2)
        QTest.keyPress(window, Qt.Key_W)
        assert tick() == (0.3, 0)
        view.last_draw = 0
        view.draw()
        refocus()
        count = len(view.game.frames)
        tick()
        assert len(view.game.frames) == count
        QTest.keyPress(window, Qt.Key_D)
        assert tick() == (0, -0.3)
        QTest.keyRelease(window, Qt.Key_D)
        assert tick() == (0, 0)

        # A short tap can arrive entirely between two 50 Hz decisions.
        QTest.keyClick(window, Qt.Key_A)
        assert tick() == (0, 0.3)
        assert tick() == (0, 0)

        for code, expected in [
            (Qt.Key_W, (0.3, 0)),
            (Qt.Key_A, (0, 0.3)),
            (Qt.Key_S, (-0.3, 0)),
            (Qt.Key_D, (0, -0.3)),
        ]:
            app.sendEvent(view, QKeyEvent(QEvent.KeyPress, code, Qt.NoModifier))
            assert tick() == expected
            app.sendEvent(view, QKeyEvent(QEvent.KeyRelease, code, Qt.NoModifier))
            assert tick() == (0, 0)

        QTest.keyClick(window, Qt.Key_Space)
        refocus()
        QTest.keyPress(window, Qt.Key_W)
        tick()
        assert view.frozen
        QTest.keyRelease(window, Qt.Key_W)
        QTest.keyClick(window, Qt.Key_Space)
        assert tick() == (0, 0)

        # A noisy stick must not replace an intentional keyboard command.
        view.reader.pad = Device("Virtual")
        view.reader.pad.axis(1, 0.3)
        QTest.keyPress(window, Qt.Key_W)
        for _ in range(45):
            assert tick() == (0.3, 0)
        assert view.game.world.data.qpos[0] > 0.15
        QTest.keyRelease(window, Qt.Key_W)
        assert tick()[0] < 0
    finally:
        view.close()
        other.close()
