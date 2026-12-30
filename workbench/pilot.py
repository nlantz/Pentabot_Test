"""Qt pilot and recorded-state player. Input, control and rendering have separate clocks."""

import json
from pathlib import Path
from time import monotonic, time_ns
import mujoco as mj
import numpy as np

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QDialog,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QVBoxLayout,
    QWidget,
)

from .design import save, PERIOD
from .devices import Device, Gamepad
from .driver import Command
from .desktop import STYLE, button, row
from .play import tally
from .preview import Preview
from .world import World

KEYS = {
    **{code: chr(code) for code in range(ord("A"), ord("Z") + 1)},
    Qt.Key_Up: "Up",
    Qt.Key_Down: "Down",
    Qt.Key_Left: "Left",
    Qt.Key_Right: "Right",
    Qt.Key_Space: "Space",
}


class Pilot(QMainWindow):
    def __init__(self, game=None, record=None, out=None):
        super().__init__()
        self.game, self.out = game, out
        self.keyboard = Device()
        self.reader = Gamepad() if game else None
        self.setWindowTitle("Pentabot   /   Pilot")
        self.setStyleSheet(STYLE)
        self.resize(1000, 725)
        self.slow = self.frozen = False
        self.focus_paused = False
        self.replay = None
        self.index = 0
        self.next_step = self.started = monotonic()
        self.last_press = None
        self.delay = []
        self.renders = 0
        self.dirty = True
        self.last_message = ""
        root = QWidget()
        self.setCentralWidget(root)
        self.setFocusPolicy(Qt.StrongFocus)
        layout = QVBoxLayout(root)
        self.hud = QLabel(objectName="summary")
        self.hud.setWordWrap(True)
        self.view = Preview()
        self.view.debug = False
        self.view.arena = True
        self.view.cam.distance = 7.2
        self.view.cam.azimuth = 90
        self.view.cam.elevation = -65
        self.line, self.hints = QLabel(), QLabel()
        for label in (self.line, self.hints):
            label.setWordWrap(True)
        layout.addWidget(self.hud)
        layout.addWidget(self.view, 1)
        layout.addWidget(self.line)
        layout.addWidget(self.hints)
        buttons = [
            button("Pause", self.pause),
            button("Slow", self.speed),
            button("Camera", self.camera),
            button("Replay", self.playback),
        ]
        if game:
            buttons.extend(
                [
                    button("Rematch", self.rematch),
                    button("New seed", lambda: self.rematch(True)),
                    button("Inputs", self.configure),
                    button("Save", self.store),
                ]
            )
        for b in buttons:
            b.setFocusPolicy(Qt.NoFocus)
        layout.addWidget(row(*buttons))
        if game:
            self.view.attach(game.world)
            self.profiles = Path("runs/gamepads.json")
            self.saved = json.loads(self.profiles.read_text()) if self.profiles.exists() else {}
            self.keyboard.profile = self.saved.get("Keyboard", self.keyboard.profile)
            self.seen = None
        else:
            self.playback(record)
        self.timer = QTimer(self, interval=4)
        self.timer.timeout.connect(self.tick)
        self.timer.start()
        self.renderer = QTimer(self, interval=33)
        self.renderer.timeout.connect(self.draw)
        self.renderer.start()
        self.draw()

    def clear(self):
        self.keyboard.clear()
        if self.reader and self.reader.pad:
            self.reader.pad.clear()

    def focusOutEvent(self, event):
        self.clear()
        super().focusOutEvent(event)

    def changeEvent(self, event):
        from PySide6.QtCore import QEvent

        if (
            event.type() == QEvent.ActivationChange
            and not self.isActiveWindow()
            and hasattr(self, "keyboard")
        ):
            self.clear()
            if not self.frozen:
                self.focus_paused = bool(self.game and not self.replay)
            self.frozen = True
            self.dirty = True
        super().changeEvent(event)

    def keyPressEvent(self, event):
        if event.isAutoRepeat():
            return
        key = KEYS.get(event.key(), event.text().upper())
        shortcuts = {
            "F": self.camera,
            "V": self.playback,
            "L": self.speed,
            "N": lambda: self.rematch(True),
        }
        if key in shortcuts:
            shortcuts[key]()
        elif event.key() == Qt.Key_Escape:
            self.close()
        elif key == "Space":
            self.pause()
        else:
            if self.focus_paused and self.isActiveWindow() and key in ("W", "A", "S", "D"):
                self.pause()
            self.last_press = monotonic()
            self.keyboard.button(key, True)

    def keyReleaseEvent(self, event):
        if not event.isAutoRepeat():
            self.keyboard.button(KEYS.get(event.key(), event.text().upper()), False)

    def pause(self):
        self.clear()
        self.focus_paused = False
        self.last_press = None
        self.frozen = not self.frozen
        self.next_step = monotonic()
        self.dirty = True

    def camera(self):
        self.view.arena = not self.view.arena
        self.view.cam.distance = 7.2 if self.view.arena else 1.55
        self.view.cam.elevation = -65 if self.view.arena else -35
        self.dirty = True

    def speed(self):
        self.slow = not self.slow
        self.dirty = True

    def playback(self, record=None):
        self.clear()
        self.focus_paused = False
        self.frozen = False
        self.index = 0
        if self.replay and self.game:
            self.replay = None
            self.view.attach(self.game.world)
        else:
            self.replay = record or (self.game.record() if self.game else self.replay)
            tally(self.replay)
            self.view.attach(World(self.replay["experiment"]["resolved"], self.replay["scene"]))
        self.dirty = True

    def store(self):
        if self.game and self.game.frames:
            path = self.out or Path(f"runs/round-{time_ns()}.json")
            save(path, self.game.record())
            self.last_message = f"Saved {path}"
            self.dirty = True

    def rematch(self, new=False):
        if not self.game:
            return
        self.clear()
        if self.replay:
            self.playback()
        self.game.reset(self.game.seed + int(new))
        self.focus_paused = False
        self.frozen = False
        self.last_message = ""
        self.dirty = True

    def configure(self):
        self.clear()
        self.focus_paused = False
        self.frozen = True
        self.dirty = True
        pad = self.reader.pad or self.keyboard
        dialog = QDialog(self)
        dialog.resize(580, 545)
        layout = QVBoxLayout(dialog)
        status = QLabel()
        status.setWordWrap(True)
        text = QPlainTextEdit(json.dumps(pad.profile, indent=2))
        layout.addWidget(status)
        layout.addWidget(text)

        def update():
            self.reader.poll()
            status.setText(f"{pad.name}   {pad.raw}   held {pad.held}\n{pad.hints()}")

        def center():
            profile = json.loads(text.toPlainText())
            profile["center"] = {str(k): v for k, v in pad.raw.items()}
            text.setPlainText(json.dumps(profile, indent=2))

        def apply():
            try:
                p = json.loads(text.toPlainText())
                for key in ("axes", "buttons"):
                    if set(p[key]) != set(pad.profile[key]):
                        raise ValueError("Keep all assignments")
                if (
                    len(p["dead"]) != 2
                    or not all(0 <= v < 1 for v in p["dead"])
                    or not all(v > 0 for v in p["span"].values())
                ):
                    raise ValueError("Check dead zones and spans")
                Device(pad.name, p).read(0)
                self.saved[pad.name] = pad.profile = p
                save(self.profiles, self.saved)
                dialog.accept()
            except (ValueError, TypeError, KeyError, IndexError) as error:
                text.setToolTip(str(error))
                text.setStyleSheet("border:2px solid red")

        timer = QTimer(dialog, interval=50)
        timer.timeout.connect(update)
        timer.start()
        layout.addWidget(row(button("Calibrate centre", center), button("Apply and save", apply, True)))
        dialog.exec()
        timer.stop()
        self.clear()

    def tick(self):
        pad = None
        if self.reader:
            if self.reader.poll():
                self.clear()
                self.focus_paused = False
                self.frozen = True
                self.last_message = "Disconnected"
                self.dirty = True
            pad = self.reader.pad
            if pad is not self.seen:
                self.seen = pad
                if pad:
                    pad.profile = self.saved.get(pad.name, pad.profile)
        now = monotonic()
        if now < self.next_step:
            return
        self.next_step = now + PERIOD * (5 if self.slow else 1)
        if self.replay:
            if self.frozen or self.index >= len(self.replay["frames"]):
                return
            frame = self.replay["frames"][self.index]
            w = self.view.w
            w.data.qpos[:] = frame["qpos"]
            mj.mj_forward(w.model, w.data)
            w.events = frame.get("events", [])
            self.index += 1
        else:
            t = self.game.time
            cmd = self.keyboard.read(t)
            if pad:
                analog = pad.read(t)
                # Stick drift must not mask active keyboard controls.
                if cmd == Command(t) or analog.pause or analog.reset or analog.cancel:
                    cmd = analog
            if cmd.pause:
                self.pause()
                return
            if cmd.reset:
                self.rematch()
                return
            if self.frozen or self.game.ended:
                return
            if self.last_press is not None:
                self.delay.append(1000 * (now - self.last_press))
                self.last_press = None
            self.game.tick(cmd)
            if self.game.ended:
                self.store()
        self.dirty = True

    def draw(self):
        if not self.dirty:
            return
        self.dirty = False
        w = self.view.w
        data = self.replay
        frames = data["frames"] if data else self.game.frames
        i = self.index if data else len(frames)
        r = frames[i - 1] if i else {}
        cmd = Command(**r["cmd"]) if r else Command(0)
        self.view.move, self.view.aim = cmd.move, cmd.aim
        self.view.draw()
        self.renders += 1
        status = "REPLAY" if data else "ROUND OVER" if self.game.ended else "LIVE"
        seconds = len(frames) * PERIOD if data else self.game.seconds
        score = r.get("counts", {})
        now = i * PERIOD
        active = r.get("skill", "drive") + (" + strike" if r.get("attack") else "")
        request = " ".join(k for k in ("jump", "attack", "brace", "climb", "cancel") if getattr(cmd, k))
        if r.get("reason"):
            self.last_message = r["reason"]
        self.hud.setText(
            f'{status}   {"PAUSED" if self.frozen else ""}   {"×0.2" if self.slow else ""}   '
            f"{abs(seconds-now):.1f} s    ·    {w.scene}    ·    {request} → {active}    {self.last_message}\n"
            f'Hits {score.get("hit",0)}      Jams {score.get("jam",0)}      '
            f'Weapon contacts {score.get("received",0)}      Trades {score.get("trade",0)}'
        )
        response = r.get("velocity", [0, 0])
        self.line.setText(
            f"BODY   white +X   ·   green move {np.round(cmd.move,2)}    "
            f"orange aim {np.round(cmd.aim,2)}   ·   world {np.round(response[:2],2)} m/s   "
            f'·   inference {r.get("inference_ms",0):.1f} ms   ·   input {self.delay[-1] if self.delay else 0:.1f} ms'
        )
        if not data and self.game.ended:
            self.hints.setText("Events in seconds   " + str(self.game.world.log.timeline[-10:]))
        elif not data:
            pad = self.reader.pad or self.keyboard
            absent = set(w.spec["skills"]) - set(self.game.models)
            self.hints.setText(
                f"{pad.name}   {pad.hints()}   ·   F camera   V replay   L slow\n"
                f"Policies {', '.join(self.game.models)}   ·   untrained {sorted(absent)}   ·   simulation only   ·   "
                f"seed {self.game.seed}    raw {pad.raw or sorted(pad.held)}"
            )
        else:
            self.hints.setText(
                f"Frame {i}/{len(frames)}   ·   Space pause   L slow   F camera   V return / restart"
            )

    def closeEvent(self, event):
        self.timer.stop()
        self.renderer.stop()
        if self.game:
            if not self.game.ended:
                self.store()
            print(
                dict(
                    self.game.performance(),
                    fps=self.renders / (monotonic() - self.started),
                    keyboard_ms=float(np.mean(self.delay)) if self.delay else None,
                ),
                flush=True,
            )
            self.reader.disconnect()
        self.view.release()


def window(*args, **kwargs):
    app = QApplication([])
    view = Pilot(*args, **kwargs)
    view.show()
    return app.exec()
