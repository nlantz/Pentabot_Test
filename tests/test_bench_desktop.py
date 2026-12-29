"""Use a clean interpreter so another test importing MuJoCo cannot select GLFW."""

import os
from pathlib import Path
import sys
import subprocess


def test_offscreen(tmp_path):
    subprocess.run(
        [sys.executable, __file__, str(tmp_path)],
        check=True,
        timeout=60,
        env=dict(os.environ, MUJOCO_GL="egl", QT_QPA_PLATFORM="offscreen", PYTHONPATH=str(Path.cwd())),
    )


if __name__ == "__main__":
    from PySide6.QtWidgets import QApplication
    from workbench.desktop import Editor
    from workbench.design import load

    app = QApplication([])
    tmp_path = Path(sys.argv[1])
    e = Editor(load())
    e.show()
    app.processEvents()
    assert not e.grab().isNull()
    e.steps.setValue(1000000)
    e.per_skill.setValue(333328)
    assert e.spec["training"]["budget"] == 1000000
    assert e.spec["training"]["per_skill"] == 333328
    e.details.setCurrentText("Sensors")
    e.start_train()
    assert e.details.currentText() == "Preflight" and "Train anyway" in e.status.text()
    e.override.setChecked(True)
    e.per_skill.setValue(1)
    e.start_train()
    assert "one batch" in e.status.text()
    e.per_skill.setValue(333328)
    e.watts.setValue(30)
    e.suite.setCurrentText("minimal")
    e.height_unit.setCurrentText("ft")
    e.height.setValue(1)
    e.leg.setValue(2)
    e.tip.setCurrentText("spike")
    e.apply_leg()
    app.processEvents()
    assert e.spec["power"]["watts"] == 30
    assert len(e.spec["sensing"]["channels"]) == 1
    assert e.spec["targets"]["launch"]["height"] == 0.3048
    assert e.spec["robot"]["overrides"]["L2"] == {"tip": {"type": "spike"}}
    assert e.world.model.nu == 15
    e.write(tmp_path / "changed.json")
    assert load(tmp_path / "changed.json") == e.spec
    e.source.setPlainText('{"version":1,"robot":{"mass":-1}}')
    assert not e.update_design()
    assert "robot.mass" in e.status.text()
    e.close()
