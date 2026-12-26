"""Local Qt inspector for the build123d assembly."""

from functools import partial
from typing import NamedTuple

from pentabot import Angles, Design, LEGS, LIMITS, Pose, RESET

import numpy as np
import pyqtgraph.opengl as gl
from build123d import Location
from pyqtgraph import Transform3D
from PySide6.QtCore import Qt, QSignalBlocker
from PySide6.QtGui import QColor, QSurfaceFormat, QVector3D
from PySide6.QtWidgets import (
    QApplication, QCheckBox, QFrame, QGridLayout, QHBoxLayout, QLabel,
    QPushButton, QScrollArea, QSlider, QVBoxLayout, QWidget,
)


BODY = "#e8f1ff"
UPPER = "#30d9c1"
LOWER = "#8cbaff"
ALERT = "#ff6249"


class Scene(gl.GLViewWidget):
    """Tessellate each CAD solid once, then follow its CAD placement."""

    def __init__(self, pose: Pose):
        super().__init__()
        self.setBackgroundColor("#101923")
        grid = gl.GLGridItem()
        grid.setSize(800, 800)
        grid.setSpacing(50, 50)
        grid.setColor((109, 147, 181, 42))
        grid.translate(0, 0, min(p.end.Z - p.radius for p in pose.parts))
        self.addItem(grid)
        # Keep the shaded side visible against the dark background.
        shader = gl.shaders.ShaderProgram("inspection", [
            gl.shaders.getShaderProgram("shaded").shaders[0],
            gl.shaders.FragmentShader("""
                #ifdef GL_ES
                precision mediump float;
                #endif
                varying vec4 v_color;
                varying vec3 v_normal;
                void main() {
                    vec3 light = normalize(vec3(-0.5, 0.7, 1.0));
                    float diffuse = max(dot(normalize(v_normal), light), 0.0);
                    gl_FragColor = vec4(v_color.rgb * (0.45 + 0.55 * diffuse), 1.0);
                }
            """)
        ])
        self.meshes = {}
        colors = {pose.body.name: BODY}
        for leg in pose.legs:
            colors[leg.upper.name] = UPPER
            colors[leg.lower.name] = LOWER
        for part in pose.parts:
            local = part.solid.located(Location())
            points, faces = local.tessellate(0.2, 0.18)
            mesh = gl.GLMeshItem(
                vertexes=np.array([tuple(p) for p in points]),
                faces=np.array(faces), shader=shader,
            )
            self.addItem(mesh)
            self.meshes[part.name] = mesh, colors[part.name]
        self.tags = [QLabel(f"L{i+1}", self) for i in range(LEGS)]
        for tag in self.tags:
            tag.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
            tag.setStyleSheet("background: #233548; border-radius: 5px; padding: 2px 6px")
            tag.adjustSize()
        self.feet: list[QVector3D] = []
        self.radius = max(leg.lower.end.length for leg in pose.legs)
        self.center = QVector3D(0, 0, pose.legs[0].lower.end.Z / 2)

    def paintGL(self):
        super().paintGL()
        # Paint labels in screen space so they stay legible at any zoom.
        projection = self.currentProjection() * self.viewMatrix()
        for tag, foot in zip(self.tags, self.feet):
            point = projection.map(foot)
            x = round((1 + point.x()) * self.width() / 2)
            y = round((1 - point.y()) * self.height() / 2)
            tag.move(x - tag.width() // 2, y + 11)

    def home(self):
        scale = max(1, self.width() / max(1, self.height()))
        self.setCameraPosition(pos=self.center, distance=2.45 * self.radius * scale,
                               elevation=51, azimuth=-73)

    def resizeGL(self, width, height):
        super().resizeGL(width, height)
        self.home()

    def display(self, pose: Pose, colliding: set[str]):
        for part in pose.parts:
            mesh, color = self.meshes[part.name]
            frame = part.frame
            rows = list(zip(frame.x_dir, frame.y_dir, frame.z_dir, frame.origin))
            mesh.setTransform(Transform3D(rows + [[0, 0, 0, 1]]))
            mesh.setColor(QColor(ALERT if part.name in colliding else color).getRgbF())
        self.feet = [QVector3D(*leg.lower.end) for leg in pose.legs]


STYLE = """
QWidget { background: #101923; color: #d9e5f2; font: 14px Ubuntu; }
QLabel#title { font-size: 25px; font-weight: bold; }
QLabel#muted { color: #97acbf; font-size: 13px; }
QLabel#leg { font-weight: bold; color: #53e0ca; }
QLabel#angle { font: bold 14px monospace; }
QFrame#panel, #panel QWidget { background: #182536; }
QPushButton { padding: 7px 15px; border-radius: 5px; border: 1px solid #59718a; }
QPushButton:hover { border-color: #53e0ca; color: #53e0ca; }
QSlider::groove:horizontal { background: #3c536c; height: 4px; border-radius: 2px; }
QSlider::handle:horizontal { background: #62decb; width: 14px; margin: -5px 0; border-radius: 7px; }
QSlider:focus::handle:horizontal { background: white; }
"""


def styled_label(text: str, style: str) -> QLabel:
    label = QLabel(text)
    label.setObjectName(style)
    return label


class Control(NamedTuple):
    slider: QSlider
    readout: QLabel


class Inspector(QWidget):
    def __init__(self, design: Design):
        super().__init__()
        self.design = design
        self.setWindowTitle("Pentabot • Mechanical review")
        self.setStyleSheet(STYLE)
        self.resize(1260, 770)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        left = QVBoxLayout()
        left.setContentsMargins(20, 20, 12, 18)
        layout.addLayout(left, 1)
        top = QHBoxLayout()
        title = QVBoxLayout()
        title.addWidget(styled_label("Pentabot", "title"))
        title.addWidget(styled_label("Mechanical review   /   15 DOF", "muted"))
        top.addLayout(title)
        top.addStretch()
        self.report = QLabel()
        self.report.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        status = QScrollArea()
        status.setFrameShape(QFrame.Shape.NoFrame)
        status.setWidgetResizable(True)
        status.setWidget(self.report)
        status.setFixedSize(310, 64)
        top.addWidget(status)
        left.addLayout(top)
        self.scene = Scene(design.pose())
        left.addWidget(self.scene, 1)
        footer = QHBoxLayout()
        for color, name in [(BODY, "Body"), (UPPER, "Upper"), (LOWER, "Lower")]:
            footer.addWidget(QLabel(f'<font color="{color}">●</font> {name}    '))
        footer.addStretch()
        footer.addWidget(styled_label("Drag to orbit   ·   Scroll to zoom   ·   50 mm grid", "muted"))
        left.addLayout(footer)

        panel = QFrame()
        panel.setObjectName("panel")
        panel.setFixedWidth(395)
        layout.addWidget(panel)
        right = QVBoxLayout(panel)
        right.setContentsMargins(18, 18, 18, 12)
        header = QHBoxLayout()
        self.symmetric = QCheckBox("Symmetric")
        header.addWidget(self.symmetric)
        reset = QPushButton("Reset pose")
        reset.clicked.connect(self.reset)
        header.addWidget(reset)
        right.addLayout(header)
        area = QScrollArea()
        area.setFrameShape(QFrame.Shape.NoFrame)
        area.setWidgetResizable(True)
        controls = QWidget()
        area.setWidget(controls)
        right.addWidget(area)
        grid = QGridLayout(controls)
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setColumnStretch(1, 1)
        self.controls: dict[tuple[int, str], Control] = {}
        row = 0
        for i in range(LEGS):
            grid.addWidget(styled_label(f"LEG  {i+1}", "leg"), row, 0, 1, 3)
            row += 1
            for name, limit in LIMITS.items():
                slider = QSlider(Qt.Orientation.Horizontal)
                slider.setAccessibleName(f"L{i+1} {name}")
                slider.setRange(-limit, limit)
                slider.valueChanged.connect(partial(self.move_joint, name))
                label = styled_label("", "angle")
                label.setFixedWidth(56)
                label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                grid.addWidget(QLabel(f"{name.title()}  ±{limit}°"), row, 0)
                grid.addWidget(slider, row, 1)
                grid.addWidget(label, row, 2)
                self.controls[i, name] = Control(slider, label)
                row += 1
        self.reset()

    def move_joint(self, name: str, value: int):
        if self.symmetric.isChecked():
            for i in range(LEGS):
                slider = self.controls[i, name].slider
                with QSignalBlocker(slider):
                    slider.setValue(value)
        self.refresh()

    def refresh(self):
        for slider, readout in self.controls.values():
            readout.setText(f"{slider.value():+d}°")
        angles = [Angles(**{name: self.controls[i, name].slider.value() for name in LIMITS})
                  for i in range(LEGS)]
        pose = self.design.pose(angles)
        pairs = pose.interferences()
        self.scene.display(pose, {name for pair in pairs for name in pair})
        if pairs:
            summary = f"●   Interference   /   {len(pairs)}"
            lines = [f"{a}   ×   {b}" for a, b in pairs]
            self.report.setText("\n".join([summary, *lines]))
            self.report.setStyleSheet(f"color: {ALERT}; font-weight: bold")
        else:
            self.report.setText("●   Clear pose")
            self.report.setStyleSheet(f"color: {UPPER}; font-weight: bold")

    def reset(self):
        self.symmetric.setChecked(False)
        for (i, name), (slider, _) in self.controls.items():
            with QSignalBlocker(slider):
                slider.setValue(int(getattr(RESET[i], name)))
        self.scene.home()
        self.refresh()


if __name__ == "__main__":
    fmt = QSurfaceFormat()
    fmt.setSamples(4)
    QSurfaceFormat.setDefaultFormat(fmt)
    app = QApplication([])
    inspector = Inspector(Design())
    inspector.show()
    app.exec()
    # Release the window and its Qt callbacks before CAD bindings shut down.
    del inspector
    app.processEvents()
