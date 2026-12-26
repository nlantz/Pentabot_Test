"""Interactive MuJoCo physics inspection. Expand Control in the right panel."""

import argparse
from queue import SimpleQueue
import time
import threading

import mujoco.viewer

from physics import CONTROL_STEPS, DT, Robot


def run(demo: bool = False):
    robot = Robot()
    d = robot.data
    keys: SimpleQueue[int] = SimpleQueue()
    paused = False
    existing = set(threading.enumerate())
    with mujoco.viewer.launch_passive(robot.model, d, key_callback=keys.put,
                                       show_left_ui=False) as view:
        rendering = set(threading.enumerate()) - existing
        view.cam.distance = 1.05
        view.cam.elevation = -30
        frame = 0
        while view.is_running():
            start = time.monotonic()
            if demo:
                if frame == 0:
                    robot.reset(clearance=.18)
                if frame == 60:
                    d.ctrl[2] = 1.1
                if frame == 110:
                    robot.push(30)
                if frame == 200:
                    print(f"Demo complete at {d.time:.2f} s. Body position {d.qpos[:3]}")
                    break
            while not keys.empty():
                key = keys.get()
                if key == ord("R"):
                    robot.reset()
                elif key == ord("D"):
                    robot.reset(clearance=.18)
                elif key == ord("I"):
                    robot.reset(orientation=(0., 1., 0., 0.))
                elif key == ord("P"):
                    robot.push(30)
                elif key == ord(" "):
                    paused = not paused
            if not paused:
                robot.step()
            view.cam.lookat[:] = d.qpos[:3]
            view.set_texts((None, None, "R reset   D drop   I invert   P push   Space pause\n"
                            f"Foot contacts {robot.feet().sum()}   Body contact {robot.dragging()}",
                            None))
            view.sync()
            frame += 1
            time.sleep(max(0., DT * CONTROL_STEPS - (time.monotonic() - start)))
    # Passive viewer closes asynchronously. Finish GLFW teardown before Python exits.
    for thread in rendering:
        thread.join(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Drop, move L1, push and exit.")
    run(parser.parse_args().demo)
