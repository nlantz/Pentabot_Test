"""MuJoCo inspection, live policy control and evaluation trace playback."""

import argparse
from collections import deque
from pathlib import Path
from queue import SimpleQueue
import threading
import time

import mujoco.viewer
import numpy as np

from physics import CONTROL_STEPS, DT, Robot

COMMANDS = {
    "W": (0, .05), "S": (0, -.05),
    "A": (1, .05), "D": (1, -.05),
    "Q": (2, .1), "E": (2, -.1),
}


def motion_text(label, values):
    return f"\n{label} {values[0]:+.2f} {values[1]:+.2f} m/s   {values[2]:+.2f} rad/s"


def run(demo: bool = False, policy: Path | None = None, replay: Path | None = None):
    controller = None
    trace = None
    window = round(.5 / (DT * CONTROL_STEPS))
    motion: deque = deque(maxlen=window)
    push_frame = None
    if policy:
        from evaluate import Controller
        controller = Controller(policy)
        speed = controller.env.config["speed_mps"][controller.env.stage - 1]
        controller.env.reset(options=dict(command=[speed, 0, 0]))
        robot = controller.env.robot
    else:
        robot = Robot()
    if replay:
        with np.load(replay) as data:
            trace = data["qpos"], data["commands"], data.get("velocity")
            push_frame = int(data.get("push_step", 0)) or None
    d = robot.data
    keys: SimpleQueue[int] = SimpleQueue()
    paused = False
    existing = set(threading.enumerate())
    with mujoco.viewer.launch_passive(robot.model, d, key_callback=keys.put,
                                       show_left_ui=False, show_right_ui=not (policy or replay)) as view:
        rendering = set(threading.enumerate()) - existing
        view.cam.distance = 1.05
        view.cam.elevation = -30
        frame = 0
        while view.is_running():
            start = time.monotonic()
            if demo:
                if frame == 0 and not controller:
                    robot.reset(clearance=.18)
                if frame == 60 and not controller:
                    d.ctrl[2] = 1.1
                if frame == 110:
                    robot.push(30)
                    push_frame = frame
                if frame == 200:
                    print(f"Demo complete at {d.time:.2f} s. Body position {d.qpos[:3]}")
                    break
            while not keys.empty():
                key = chr(keys.get())
                if key == " ":
                    paused = not paused
                elif trace is not None:
                    if key == "R":
                        frame = 0
                elif key == "P":
                    robot.push(30)
                    push_frame = frame
                elif controller:
                    env = controller.env
                    if key in COMMANDS:
                        index, change = COMMANDS[key]
                        env.command[index] += change
                    elif key == "X":
                        env.command[:] = 0
                    elif key in ("R", "I"):
                        env.reset(options=dict(command=env.command, inverted=key == "I"))
                        motion.clear()
                        push_frame = None
                elif key == "R":
                    robot.reset()
                elif key == "D":
                    robot.reset(clearance=.18)
                elif key == "I":
                    robot.reset(orientation=(0., 1., 0., 0.))
            if trace is not None:
                d.qpos[:] = trace[0][frame]
                mujoco.mj_forward(robot.model, d)
                text = f"Replay {frame+1}/{len(trace[0])}   R restart   Space pause"
                text += motion_text("Target", trace[1][frame])
                if trace[2] is not None:
                    motion.clear()
                    motion.extend(trace[2][max(0, frame+1-window):frame+1])
            elif controller:
                if not paused:
                    record = controller.env.step(controller.action())[-1]
                    motion.append(record["velocity"])
                text = "W/S vx   A/D vy   Q/E yaw   X stop   R reset   I invert   P push   Space pause"
                text += motion_text("Target", controller.env.command)
            else:
                if not paused:
                    robot.step()
                text = "R reset   D drop   I invert   P push   Space pause"
            if motion:
                text += motion_text("Measured", np.mean(motion, axis=0))
            if push_frame is not None and 0 <= frame - push_frame < window:
                text += f"\nPush at {push_frame*DT*CONTROL_STEPS:.2f} s"
            view.cam.lookat[:] = d.qpos[:3]
            view.set_texts((None, None, text + f"\nFoot contacts {robot.feet().sum()}   "
                            f"Body contact {robot.dragging()}", None))
            view.sync()
            if not paused:
                frame += 1
            if trace is not None and frame >= len(trace[0]):
                break
            time.sleep(max(0., DT * CONTROL_STEPS - (time.monotonic() - start)))
    # Passive viewer closes asynchronously. Finish GLFW teardown before Python exits.
    for thread in rendering:
        thread.join(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Four-second run with a push.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--policy", type=Path, help="Trusted local checkpoint directory")
    mode.add_argument("--replay", type=Path, help="Evaluation .npz trace")
    args = parser.parse_args()
    if args.replay and args.demo:
        parser.error("Choose a demo or a replay")
    run(**vars(args))
