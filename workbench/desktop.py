"""Qt workbench. Heavy training and validation jobs run in their own processes."""

from copy import deepcopy
from datetime import datetime
import json
import os
from pathlib import Path
import signal
import sys

import numpy as np
from PySide6.QtCore import QProcess, Qt, QTimer
from PySide6.QtGui import QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from .compare import comparison, evidence
from .contact import SCENES
from .design import compare, compatibility, legs, load, manifest, recipe, resolve, save, unique
from .driver import Controller, Command, observation_size
from .preflight import assess
from .preview import Preview
from .sensors import PRESETS, preset
from .world import World

STYLE = """
QWidget{background:#f3f6f8;color:#173348;font:10pt 'DejaVu Sans'}
QLabel#title{font-size:17pt;font-weight:bold;color:#0b635c}
QLabel#summary{background:#19394b;color:white;padding:8px;border-radius:6px}
QPlainTextEdit,QLineEdit,QDoubleSpinBox,QSpinBox,QComboBox{background:white;padding:5px;border:1px solid #c9d6de;border-radius:4px}
QPlainTextEdit{font:9pt 'DejaVu Sans Mono'}
QPushButton{background:#dbe7ed;border:none;border-radius:5px;padding:7px 10px;font-weight:bold}
QPushButton#primary{background:#096d65;color:white}
QPushButton:hover{background:#8dc8c0}
QPushButton:disabled{color:#8698a4}
QTabBar::tab{padding:9px;background:#e5edf1}
QTabBar::tab:selected{background:#173d50;color:white}
QTabWidget::pane{border:1px solid #d0dfe6}
"""


def combo(items):
    box = QComboBox()
    box.addItems(items)
    return box


def button(title, callback, primary=False):
    b = QPushButton(title)
    if primary:
        b.setObjectName("primary")
    b.clicked.connect(lambda: callback())
    return b


def row(*widgets):
    w = QWidget()
    layout = QHBoxLayout(w)
    layout.setContentsMargins(0, 0, 0, 0)
    for child in widgets:
        layout.addWidget(child)
    return w


def number(high, precision=3):
    n = QDoubleSpinBox()
    n.setRange(0, high)
    n.setDecimals(precision)
    n.setKeyboardTracking(False)
    return n


def output():
    box = QPlainTextEdit()
    box.setReadOnly(True)
    return box


def pretty(obj):
    return json.dumps(obj, ensure_ascii=False, indent=2)


def location(name):
    return Path("runs") / (name + "-" + datetime.now().strftime("%Y%m%d-%H%M%S-%f"))


class Editor(QMainWindow):
    def __init__(self, s):
        super().__init__()
        self.setWindowTitle("Pentabot   /   Simulation workbench")
        self.resize(1160, 760)
        self.setStyleSheet(STYLE)
        self.syncing = True
        self.original = s
        self.loaded = manifest(World(s))
        self.timer = QTimer(self, singleShot=True, interval=450)
        self.timer.timeout.connect(self.update_design)
        self.process = QProcess(self)
        self.process.setProcessChannelMode(QProcess.MergedChannels)
        self.process.readyReadStandardOutput.connect(self.log_output)
        self.process.finished.connect(self.finished)
        self.process.errorOccurred.connect(lambda _: self.status.setText(self.process.errorString()))
        content = QWidget()
        self.setCentralWidget(content)
        layout = QVBoxLayout(content)
        title = QLabel("PENTABOT   /   Workbench", objectName="title")
        self.status = QLabel()
        self.status.setWordWrap(True)
        layout.addWidget(
            row(
                title,
                button("Open", self.open),
                button("Save as", self.write),
                button("Duplicate", self.duplicate),
                button("Open run", self.open_run),
            )
        )
        split = QSplitter()
        layout.addWidget(split, 1)
        self.tabs = QTabWidget()
        split.addWidget(self.tabs)
        right = QWidget()
        split.addWidget(right)
        split.setSizes([490, 620])
        view = QVBoxLayout(right)
        view.setContentsMargins(6, 0, 0, 0)
        self.summary = QLabel(objectName="summary")
        self.summary.setWordWrap(True)
        self.view = Preview()
        self.info = output()
        self.details = combo(
            ["Preflight", "Changes", "Sensors", "Mass and motors", "Contact pairs", "Targets"]
        )
        self.details.currentIndexChanged.connect(self.inspect)
        self.scene = combo(SCENES)
        self.scene.currentIndexChanged.connect(self.update_design)
        view.addWidget(self.summary)
        view.addWidget(self.view, 5)
        view.addWidget(
            row(
                self.scene,
                button("Cage / close", self.zoom),
                button("Labels", self.toggle),
                QLabel("Drag to orbit · wheel to zoom"),
            )
        )
        view.addWidget(self.details)
        view.addWidget(self.info, 3)
        layout.addWidget(self.status)

        design = self.page("Design")
        self.watts, self.speed, self.height = number(100000, 2), number(100), number(1000, 5)
        self.height_unit = combo(["m", "ft", "in"])
        self.height_unit.currentTextChanged.connect(self.convert)
        self.suite = combo(["custom", *PRESETS])
        self.goal_metric = combo(["obstacle", "clearance", "com", "body"])
        self.leg = QSpinBox()
        self.leg.setMinimum(1)
        self.tip = combo(["rubber", "spike"])
        self.leg.valueChanged.connect(self.show_leg)
        form = QFormLayout()
        design.addLayout(form)
        form.addRow("Shared input  W", self.watts)
        form.addRow("Run  m/s", self.speed)
        form.addRow("Jump target", row(self.goal_metric, self.height, self.height_unit))
        form.addRow("Sensor suite", self.suite)
        form.addRow("Tip material", row(self.leg, self.tip, button("Apply to leg", self.apply_leg)))
        for field in (self.watts, self.speed, self.height):
            field.valueChanged.connect(self.quick)
        self.goal_metric.currentIndexChanged.connect(self.quick)
        self.suite.currentIndexChanged.connect(self.quick)
        design.addWidget(QLabel("Experiment JSON   ·   geometry in mm / deg / kg   ·   runtime SI"))
        self.source = QPlainTextEdit()
        self.source.textChanged.connect(lambda: self.timer.start() if not self.syncing else None)
        design.addWidget(self.source)
        design.addWidget(
            row(button("Apply edits", self.update_design, True), button("Use smoke budget", self.smoke))
        )

        inspect = self.page("Inspect")
        self.joint = combo([])
        self.joint.currentIndexChanged.connect(self.sync_pose)
        self.slider = QSlider(Qt.Horizontal)
        self.slider.valueChanged.connect(self.pose)
        self.angle = QLabel()
        self.inverse = QCheckBox("Inverted")
        self.inverse.toggled.connect(self.reset)
        inspect.addWidget(self.joint)
        inspect.addWidget(self.angle)
        inspect.addWidget(self.slider)
        inspect.addWidget(
            row(self.inverse, button("Reset pose", self.reset), button("Drop 18 cm", self.drop))
        )
        self.drop_timer = QTimer(self, interval=20)
        self.drop_timer.timeout.connect(self.drop_step)
        self.pose_info = output()
        inspect.addWidget(self.pose_info)
        train = self.page("Train")
        self.trainer = combo(
            [
                "PPO   ·   CPU",
                "Recurrent PPO — unavailable",
                "SAC — unavailable",
                "Model-based RL — unavailable",
            ]
        )
        for i in range(1, 4):
            self.trainer.model().item(i).setEnabled(False)
        train.addWidget(self.trainer)
        self.budget = QLabel()
        self.budget.setWordWrap(True)
        train.addWidget(self.budget)
        self.skill_boxes = {k: QCheckBox(k) for k in s["targets"]}
        for field in self.skill_boxes.values():
            field.toggled.connect(self.choose_skills)
        train.addWidget(row(*self.skill_boxes.values()))
        self.steps, self.per_skill = QSpinBox(), QSpinBox()
        for field in (self.steps, self.per_skill):
            field.setRange(1, 2**31 - 1)
            field.setKeyboardTracking(False)
            field.valueChanged.connect(self.quick)
        train.addWidget(row(QLabel("Total steps"), self.steps, QLabel("Per skill"), self.per_skill))
        self.override = QCheckBox("Train anyway with the displayed warnings")
        train.addWidget(self.override)
        self.run = QLineEdit()
        self.run.setPlaceholderText("Run or checkpoint directory")
        self.choice = combo(["latest", "best"])
        train.addWidget(row(self.run, self.choice, button("Browse", self.browse)))
        train.addWidget(
            row(
                button("Train", self.start_train, True),
                button("Resume", lambda: self.start_train(True)),
                button("Interrupt", self.interrupt),
            )
        )
        train.addWidget(row(button("Evaluate", self.evaluate), button("Replay failure", self.failure)))
        self.log = output()
        train.addWidget(self.log)
        compare_page = self.page("Compare")
        self.left, self.right = QLineEdit(), QLineEdit()
        for field, name in ((self.left, "Run A"), (self.right, "Run B")):
            compare_page.addWidget(row(field, button(name, lambda f=field: self.browse(f))))
        self.columns = output(), output()
        self.diff = output()
        compare_page.addWidget(row(*self.columns), 3)
        compare_page.addWidget(self.diff, 2)
        compare_page.addWidget(
            row(
                button("Compare", self.compare_runs, True),
                button("Export A", lambda: self.export(self.left)),
                button("Export B", lambda: self.export(self.right)),
            )
        )
        play = self.page("Play")
        self.play_scene = combo(SCENES)
        play.addWidget(self.play_scene)
        self.free = QCheckBox("Untimed practice")
        play.addWidget(self.free)
        play.addWidget(QLabel("WASD move   ·   arrows aim   ·   J jump   ·   K strike"))
        play.addWidget(QLabel("Hold B to brace or C to climb   ·   X cancel   ·   Space pause"))
        play.addWidget(QLabel("Use the checkpoint selected under Train."))
        play.addWidget(button("Pilot", self.play, True))
        play.addWidget(button("Open replay", self.replay))
        play.addStretch()
        self.install(s)

    def page(self, name):
        tab = QWidget()
        self.tabs.addTab(tab, name)
        return QVBoxLayout(tab)

    def install(self, s):
        self.syncing = True
        self.source.setPlainText(pretty(s))
        self.syncing = False
        self.update_design()

    def update_design(self):
        if self.syncing:
            return False
        self.timer.stop()
        try:
            s = resolve(json.loads(self.source.toPlainText(), object_pairs_hook=unique))
            w = World(s, self.scene.currentText())
        except (ValueError, TypeError, KeyError) as error:
            self.status.setText("Invalid   ·   " + str(error))
            self.status.setStyleSheet("color:#a42e1a")
            key = str(error).split(":")[0].split(".")[-1]
            text = self.source.toPlainText()
            index = error.pos if isinstance(error, json.JSONDecodeError) else text.find('"' + key + '"')
            if index >= 0:
                cursor = self.source.textCursor()
                cursor.setPosition(index)
                cursor.movePosition(QTextCursor.EndOfLine, QTextCursor.KeepAnchor)
                self.source.setTextCursor(cursor)
            return False
        self.drop_timer.stop()
        self.syncing = True
        self.spec, self.world = s, w
        self.watts.setValue(s["power"]["watts"])
        self.speed.setValue(s["targets"]["drive"]["speed"])
        self.goal_metric.setCurrentText(s["targets"]["launch"]["metric"])
        self.convert()
        ids = [ch["id"] for ch in s["sensing"]["channels"]]
        self.suite.setCurrentText(next((k for k, v in PRESETS.items() if v == ids), "custom"))
        self.leg.setMaximum(s["robot"]["count"])
        self.show_leg()
        self.joint.clear()
        self.joint.addItems(w.axes)
        self.pose_values = w.neutral.copy()
        self.inverse.setChecked(False)
        self.view.attach(w)
        self.notes = assess(w)
        self.verdict = compatibility(self.loaded["ids"], manifest(w)["ids"])
        self.status.setStyleSheet("color:#965315" if self.verdict != "compatible" else "color:#096d65")
        self.status.setText(
            f'{s["name"]}    /    Saved policy   {self.verdict}    /    '
            f"{len(compare(self.original,s))} changes"
        )
        self.summary.setText(
            f"{len(w.tips)} legs   ·   {len(w.axes)} DOF   ·   {w.mass:.3f} kg   ·   "
            f"{w.bus.watts:g} W   ·   {observation_size(w)} inputs   /   "
            f"{len(w.axes)} actions\nFootprint   {w.footprint[0]:.3f} × {w.footprint[1]:.3f} m    "
            f'·    {max(w.bus.cfg["torque"]):g} Nm   /   {max(w.bus.cfg["speed"]):g} rad/s max'
        )
        t = s["training"]
        self.steps.setValue(t["budget"])
        self.per_skill.setValue(t["per_skill"])
        batch = t["rollout"] * t["workers"]
        for k, field in self.skill_boxes.items():
            field.setChecked(k in s["skills"])
        self.budget.setText(
            f'{", ".join(s["skills"])}\n{batch:,} steps per batch'
            f'   ·   {t["workers"]} workers   ·   {t["seconds"]} s cap\n'
            "Wall requires launch. Include drive for recovery and launch for airborne strikes."
        )
        self.syncing = False
        self.sync_pose()
        self.inspect()
        return True

    def convert(self):
        old = self.syncing
        self.syncing = True
        self.unit = {"m": 1, "ft": 0.3048, "in": 0.0254}[self.height_unit.currentText()]
        self.height.setValue(self.spec["targets"]["launch"]["height"] / self.unit)
        self.syncing = old

    def quick(self):
        if self.syncing:
            return
        source = self.sender()
        if self.timer.isActive() and not self.update_design():
            return
        s = deepcopy(self.spec)
        if source is self.steps:
            s["training"]["budget"] = self.steps.value()
        elif source is self.per_skill:
            s["training"]["per_skill"] = self.per_skill.value()
        elif source is self.suite and self.suite.currentText() in PRESETS:
            s["sensing"]["channels"] = preset(self.suite.currentText())
        elif source is self.watts:
            s["power"]["watts"] = self.watts.value()
        elif source is self.speed:
            s["targets"]["drive"]["speed"] = self.speed.value()
        elif source is self.height:
            s["targets"]["launch"]["height"] = self.height.value() * self.unit
        elif source is self.goal_metric:
            s["targets"]["launch"]["metric"] = self.goal_metric.currentText()
        self.install(s)

    def choose_skills(self):
        if not self.syncing:
            keys = [k for k, field in self.skill_boxes.items() if field.isChecked()]
            if not keys:
                self.sender().setChecked(True)
                return
            self.install(dict(self.spec, skills=keys))

    def show_leg(self):
        self.tip.setCurrentText(list(legs(self.spec))[self.leg.value() - 1][-1]["tip"]["type"])

    def apply_leg(self):
        s = deepcopy(self.spec)
        key = "L" + str(self.leg.value())
        patch = s["robot"]["overrides"].setdefault(key, {}).setdefault("tip", {})
        patch["type"] = self.tip.currentText()
        self.install(s)

    def inspect(self):
        if self.syncing:
            return
        w, s = self.world, self.spec
        options = [
            "\n\n".join(
                f'{n["level"].upper()}   /   {n["skill"]}\n{n["cause"]} '
                f'{n["experiment"]}\n↳ {n["field"]}'
                for n in self.notes
            ),
            pretty(compare(self.original, s)),
            pretty(
                dict(
                    samples=w.sensors.inspect(),
                    vector=Controller(w, s["skills"]).request(Command(0), w.sensors).tolist(),
                    layout=w.sensors.layout,
                )
            ),
            pretty(
                dict(
                    mass_kg=dict(
                        zip(
                            [w.model.body(i).name for i in range(w.model.nbody)],
                            w.model.body_mass.tolist(),
                        )
                    ),
                    settings=s["power"],
                    axis_ids=w.axes,
                    resolved={k: v.tolist() for k, v in w.bus.cfg.items()},
                )
            ),
            pretty(s["arena"]["pairs"]),
            pretty(dict(s["targets"], evaluation=s["evaluation"])),
        ]
        self.info.setPlainText(options[self.details.currentIndex()])

    def zoom(self):
        self.view.arena = not self.view.arena
        self.view.cam.distance = (
            max(self.spec["arena"]["width"], self.spec["arena"]["depth"]) * 1.55
            if self.view.arena
            else 0.97
        )
        self.view.draw()

    def toggle(self):
        self.view.debug = not self.view.debug
        self.view.draw()

    def sync_pose(self):
        if self.syncing:
            return
        i = self.joint.currentIndex()
        lo, hi = np.rad2deg(self.world.limits[i])
        self.slider.blockSignals(True)
        self.slider.setRange(round(lo * 10), round(hi * 10))
        self.slider.setValue(round(np.rad2deg(self.pose_values[i]) * 10))
        self.slider.blockSignals(False)
        self.angle.setText(f"{lo:.1f}°   ≤   {self.slider.value()/10:.1f}°   ≤   {hi:.1f}°")
        self.pose_info.setPlainText(
            pretty(
                dict(
                    interference=self.world.interference(),
                    COM_m=self.world.data.subtree_com[1].tolist(),
                    tips_m=self.world.data.site_xpos[: len(self.world.tips)].tolist(),
                )
            )
        )

    def pose(self):
        self.pose_values[self.joint.currentIndex()] = np.deg2rad(self.slider.value() / 10)
        self.reset(keep=True)

    def reset(self, *, keep=False, clearance=0.005):
        if self.syncing:
            return
        self.drop_timer.stop()
        if not keep:
            self.pose_values = self.world.neutral.copy()
        self.world.reset(
            self.pose_values,
            orientation=(0, 1, 0, 0) if self.inverse.isChecked() else (1, 0, 0, 0),
            clearance=clearance,
        )
        self.view.draw()
        self.sync_pose()
        self.inspect()

    def drop(self):
        self.reset(keep=True, clearance=0.18)
        self.drop_timer.start()

    def drop_step(self):
        self.world.step()
        self.view.draw()
        self.inspect()
        if self.world.data.time >= 1:
            self.drop_timer.stop()

    def open(self):
        name = QFileDialog.getOpenFileName(self, "Open experiment", "", "JSON (*.json)")[0]
        if name:
            try:
                self.select(load(name))
            except (ValueError, OSError) as error:
                self.status.setText(str(error))

    def select(self, s):
        self.original = s
        self.loaded = manifest(World(s))
        self.install(s)

    def write(self, path=None):
        if self.update_design():
            name = path or QFileDialog.getSaveFileName(self, "Save experiment", "design.json")[0]
            if name:
                save(name, self.spec)
                self.status.setText("Saved   " + str(name))

    def duplicate(self):
        if self.update_design():
            self.install(dict(self.spec, name=self.spec["name"] + " copy"))
            self.write()

    def smoke(self):
        if self.update_design():
            self.install(recipe(self.spec, "smoke"))

    def browse(self, field=None):
        path = QFileDialog.getExistingDirectory(self, "Select run", "runs")
        if path:
            (field or self.run).setText(path)
            if field is None:
                try:
                    self.loaded = evidence(path)["experiment"]
                    self.update_design()
                except (OSError, KeyError, ValueError) as error:
                    self.status.setText(str(error))

    def open_run(self):
        path = QFileDialog.getExistingDirectory(self, "Open saved run", "runs")
        if path:
            try:
                self.run.setText(path)
                self.select(evidence(path)["experiment"]["resolved"])
            except (ValueError, KeyError, OSError) as error:
                self.status.setText(str(error))

    def worker(self, args):
        if self.process.state() != QProcess.NotRunning:
            self.status.setText("Worker already running")
            return
        self.log.clear()
        self.status.setText("Starting   " + " ".join(map(str, args)))
        self.process.start(sys.executable, ["-u", "-m", "workbench", *map(str, args)])

    def selected(self):
        path = Path(self.run.text())
        if self.choice.currentText() == "best" and (path / "best.json").exists():
            return path / json.loads((path / "best.json").read_text())["path"]
        return path

    def start_train(self, resume=False):
        if self.process.state() != QProcess.NotRunning or not self.update_design():
            return
        if not self.override.isChecked():
            self.details.setCurrentText("Preflight")
            self.override.setFocus()
            self.status.setText(
                "Review Preflight on the right. Check Train anyway below Per skill, then click Train."
            )
            return
        t = self.spec["training"]
        batch = t["rollout"] * t["workers"]
        if min(t["budget"], t["per_skill"]) < batch:
            self.status.setText(
                f"Total steps and Per skill each need at least one batch ({batch:,} steps)."
            )
            return
        path = location("ppo")
        source = path.with_suffix(".json")
        save(source, self.spec)
        args = ["train", source, "--out", path, "--train-anyway"]
        if resume:
            args += ["--resume", self.selected()]
        self.loaded = manifest(self.world)
        self.run.setText(str(path))
        self.worker(args)

    def evaluate(self):
        if self.update_design():
            path = location("evaluation").with_suffix(".json")
            save(path, self.spec)
            self.worker(
                ["evaluate", path, "--run", self.selected(), "--out", Path(self.run.text()) / "final"]
            )

    def interrupt(self):
        if self.process.processId():
            os.kill(self.process.processId(), signal.SIGINT)

    def log_output(self):
        while self.process.canReadLine():
            line = bytes(self.process.readLine()).decode(errors="replace").strip()
            try:
                event = json.loads(line)
                practice = (
                    f'Practice {event["practice_scale"]:.0%}  ·  '
                    if event.get("practice_scale")
                    else ""
                )
                if "training" in event:
                    line = (
                        f'{event["training"].upper()}  ·  {event["skill_steps"]:,} / {event["per_skill"]:,}'
                        f' steps  ·  {practice}Active {event["dispatched_steps"]:,} / {event["control_steps"]:,}'
                        f'  ·  Next validation at {event["next_validation"]:,}'
                    )
                elif "skill" in event:
                    g = event["validation"]
                    motion = (
                        f'{practice}Mean forward {g["mean_forward"]:.3f} m/s  ·  '
                        f'Yaw error {g["yaw_error_rad_s"]:.2f} rad/s  ·  '
                        f'Wobble {g["wobble_rad_s"]:.2f} rad/s  ·  '
                        f'Tip slip {g["tip_slip_m_s"]:.3f} m/s\n'
                        if "mean_forward" in g
                        else ""
                    )
                    status = f'{g["missing"]} missing' if g["missing"] else f'{g["rate"]:.0%}'
                    best = (
                        f'{event["best_rate"]:.0%} at {event["best_step"]:,}'
                        if event["best_step"]
                        else "pending"
                    )
                    line = (
                        f'{event["skill"].upper()}  ·  {event["steps"]} steps  ·  {event["steps_s"]:.1f}/s'
                        f'  ·  {event["elapsed_s"]:.1f}s\n{motion}{g["measurements"]} vs {event["target"]}\n'
                        f'Active {event["dispatched_steps"]:,} / {event["control_steps"]:,}   '
                        f"Validation {status}   Best {best}   "
                        f'Power limit {event["saturation_s"]:.3f}s   {event["status"]}\n'
                    )
            except (KeyError, ValueError, TypeError):
                pass
            self.log.appendPlainText(line)

    def finished(self, code):
        self.log_output()
        self.status.setText(f"Worker exited {code}   /   {self.run.text()}")

    def compare_runs(self):
        try:
            result = comparison(self.left.text(), self.right.text())
            for box, run in zip(self.columns, result.pop("runs")):
                m = run["experiment"]
                report = run["report"] or {}
                box.setPlainText(
                    pretty(
                        dict(
                            name=m["resolved"]["name"],
                            mass=m["mass_kg"],
                            watts=m["resolved"]["power"]["watts"],
                            sensors=[ch["id"] for ch in m["layout"]["channels"]],
                            passed=report.get("passed"),
                            summary=report.get("summary"),
                            result=run["result"],
                            report=report,
                        )
                    )
                )
            self.diff.setPlainText(pretty(result))
        except (KeyError, OSError, ValueError) as error:
            self.status.setText(str(error))

    def export(self, field):
        path = QFileDialog.getSaveFileName(self, "Export evidence", "candidate.json")[0]
        if path:
            save(path, evidence(field.text()))

    def play(self):
        if self.update_design():
            path = location("play").with_suffix(".json")
            save(path, self.spec)
            self.worker(
                ["play", path, "--run", self.selected(), "--scene", self.play_scene.currentText()]
                + (["--seconds", "0"] if self.free.isChecked() else [])
            )

    def replay(self):
        path = QFileDialog.getOpenFileName(self, "Replay", "runs", "JSON (*.json)")[0]
        if path:
            self.worker(["replay", path, "--window"])

    def failure(self):
        self.worker(["replay", Path(self.run.text()) / "final/failure.json", "--window"])

    def closeEvent(self, event):
        if self.process.state() != QProcess.NotRunning:
            self.interrupt()
            self.status.setText("Waiting for the worker to finish. Close again after it exits.")
            event.ignore()
            return
        self.view.release()


def launch(s):
    app = QApplication([])
    window = Editor(s)
    window.show()
    return app.exec()
