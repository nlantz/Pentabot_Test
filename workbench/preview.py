"""MuJoCo offscreen rendering embedded in a Qt widget."""

import mujoco as mj
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QLabel


class Preview(QLabel):
    def __init__(self):
        super().__init__()
        self.setMinimumSize(320, 210)
        self.setAlignment(Qt.AlignCenter)
        self.setStyleSheet("background:#172432;border-radius:10px")
        self.setSizePolicy(self.sizePolicy().Policy.Ignored, self.sizePolicy().Policy.Ignored)
        self.cam = mj.MjvCamera()
        self.cam.azimuth, self.cam.elevation, self.cam.distance = 120, -32, 0.97
        self.render = None
        self.debug = True
        self.arena = False
        self.aim, self.move = (0, 0), (0, 0)

    def attach(self, w):
        self.release()
        self.w = w
        self.draw()

    def release(self):
        if self.render:
            self.render.close()
            self.render = None

    def marker(self, pos, color, end=None, label="", size=0.009):
        scene = self.render.scene
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        mj.mjv_initGeom(
            geom,
            mj.mjtGeom.mjGEOM_SPHERE,
            np.full(3, size),
            np.array(pos),
            np.eye(3).ravel(),
            np.array(color, np.float32),
        )
        if end is not None:
            mj.mjv_connector(geom, mj.mjtGeom.mjGEOM_ARROW, size, pos, end)
        geom.label = label

    def draw(self):
        w = self.w
        d, m = w.data, w.model
        if not self.render:
            self.render = mj.Renderer(m, height=420, width=620)
        self.cam.lookat[:] = [0.0, 0.0, 0.1] if self.arena else d.xpos[1]
        self.render.update_scene(d, camera=self.cam)
        center = d.xpos[1]
        rot = d.xmat[1].reshape(3, 3)
        if self.debug:
            hits = {m.geom(k).id for pair in w.interference() for k in pair}
            for geom in self.render.scene.geoms[: self.render.scene.ngeom]:
                if geom.objid in hits:
                    geom.rgba[:] = [1, 0, 0, 1]
            for i, tip in enumerate(w.tips):
                self.marker(
                    d.site_xpos[i],
                    [1, 1, 1, 1],
                    label=tip.split(".")[0] + " " + w.parts[tip][1],
                    size=0.004,
                )
            self.marker(d.subtree_com[1], [1, 0.54, 0.12, 1], label="COM")
            for i in range(1, len(w.axes) + 1):
                self.marker(
                    d.xanchor[i], [0.92, 0.65, 0.16, 1], d.xanchor[i] + d.xaxis[i] * 0.04, size=0.002
                )
            if "rays" in w.sensors.cfg:
                for axis in w.sensors.rays:
                    self.marker(center, [0.5, 0.86, 1, 0.8], center + rot @ axis * 0.44, size=0.0015)
        for vec, color in [
            ((1.0, 0.0), [1, 1, 1, 1]),
            (self.move, [0.24, 1, 0.3, 1]),
            (self.aim, [1, 0.3, 0.16, 1]),
        ]:
            if any(vec):
                pos = center + np.array([0, 0, 0.075])
                self.marker(pos, color, pos + rot @ np.array([*vec, 0]) * 0.25, size=0.006)
        for e in w.events:
            if e["hit"] or e["received"] or e["jam"]:
                self.marker(e["point"], [1, 1, 0.1, 1], size=0.055)
        pixels = self.render.render()
        image = QImage(pixels.data, 620, 420, pixels.strides[0], QImage.Format_RGB888)
        self.setPixmap(
            QPixmap.fromImage(image).scaled(self.size(), Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

    def mousePressEvent(self, event):
        self.start = event.position()

    def mouseMoveEvent(self, event):
        delta = event.position() - self.start
        self.start = event.position()
        self.cam.azimuth -= delta.x() * 0.4
        self.cam.elevation = np.clip(self.cam.elevation + delta.y() * 0.4, -89, -2)
        self.draw()

    def wheelEvent(self, event):
        self.cam.distance = np.clip(
            self.cam.distance * 0.85 ** (event.angleDelta().y() / 120), 0.25, 14
        )
        self.draw()
