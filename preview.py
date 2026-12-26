"""Run with OCP CAD Viewer open in VS Code."""

from ocp_vscode import show

from pentabot import Angles, Design, RESET

design = Design()
angles = list(RESET)
# angles[0] = Angles(yaw=30, pitch=-25, knee=90)
show(design.pose(angles).assembly)
