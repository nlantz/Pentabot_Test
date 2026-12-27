"""MuJoCo inspection, live policy control and evaluation trace playback."""

import argparse
from collections import deque
import json
from pathlib import Path
from queue import SimpleQueue
import threading
import time

import glfw
import mujoco.viewer
import numpy as np

from physics import CONTROL_STEPS, DT, Robot

PERIOD = DT * CONTROL_STEPS


class Driver:
    """Keyboard input shared by walking and arena control."""

    def __init__(self, controller) -> None:
        self.controller = controller
        self.robot = controller.env.robot
        self.held: set[int] = set()
        self.paused = False
        self.slow = False

    def stop(self):
        self.held.clear()
        self.controller.env.command[:] = 0

    def request(self):
        raise NotImplementedError

    def reset(self, inverted):
        raise NotImplementedError

    def replay(self):
        raise NotImplementedError

    def step(self):
        raise NotImplementedError

    def text(self):
        raise NotImplementedError

    def key(self, key, action):
        if action == glfw.RELEASE:
            self.held.discard(key)
        elif action == glfw.PRESS:
            if key == glfw.KEY_X:
                self.stop()
            elif key == glfw.KEY_J:
                self.request()
            elif key in (glfw.KEY_R, glfw.KEY_I):
                self.reset(key == glfw.KEY_I)
            elif key == glfw.KEY_SPACE:
                self.paused = not self.paused
            elif key == glfw.KEY_L:
                self.slow = not self.slow
            elif key == glfw.KEY_P:
                self.robot.push(30)
                self.push_at = self.robot.data.time
            else:
                self.held.add(key)

    def command(self):
        env = self.controller.env
        def axis(plus, minus):
            return (plus in self.held) - (minus in self.held)
        direction = np.array([axis(glfw.KEY_W, glfw.KEY_S), axis(glfw.KEY_A, glfw.KEY_D)])
        speed = env.config["speed_mps"][env.stage-1]
        planar = direction * speed / max(1., np.linalg.norm(direction))
        return np.array([*planar, axis(glfw.KEY_Q, glfw.KEY_E) * env.config["yaw_rad_s"]])


class Pilot(Driver):
    """Translate key transitions into world-frame commands for a live policy."""

    def __init__(self, checkpoint: Path):
        from evaluate import Controller
        from jump import Jump
        super().__init__(Controller(checkpoint))
        skill = checkpoint / "jump.json"
        self.jump = (Jump(self.controller, json.loads(skill.read_text())["weights"], record=True)
                     if skill.exists() else None)
        self.motion: deque = deque(maxlen=round(.5 / (DT * CONTROL_STEPS)))
        self.reset(False)

    def request(self):
        if self.jump:
            self.jump.request()

    def replay(self):
        return self.jump.replay() if self.jump else None

    def reset(self, inverted):
        if self.jump:
            self.jump.reset()
        self.push_at = -1.
        self.held.clear()
        self.motion.clear()
        self.controller.env.reset(options=dict(command=[0., 0., 0.], inverted=inverted))

    def stop(self):
        super().stop()
        if self.jump:
            self.jump.cancel()

    def step(self):
        if self.paused:
            return
        env = self.controller.env
        if self.jump:
            requested = self.jump.busy
            record = self.jump.step(self.command())
            if requested and self.jump.phase == "Timeout":
                self.held.clear()
        else:
            env.command = self.command()
            record = env.step(self.controller.action())[-1]
        self.motion.append(record["velocity"])

    def text(self):
        env = self.controller.env
        result = "Hold W/S X   A/D Y   Q/E turn   X stop   R reset   I invert   P push"
        result += motion_text("Target", env.command)
        if self.motion:
            result += motion_text("Measured", np.mean(self.motion, axis=0))
        if self.jump:
            result += f"\nJ jump   {self.jump.phase}   B replay last jump"
            result += self.jump.stats().display()
        if 0 <= self.robot.data.time - self.push_at < .5:
            result += f"\nPush at {self.push_at:.2f} s"
        return result


def motion_text(label, values):
    return f"\n{label} {values[0]:+.2f} {values[1]:+.2f} m/s   {values[2]:+.2f} rad/s"


class Replay:
    def __init__(self, trace, source=None):
        self.robot = (Robot(source.design, source.servo, source.cage) if source else Robot())
        if isinstance(trace, Path):
            with np.load(trace) as data:
                trace = dict(data)
        self.frames = trace["qpos"]
        self.commands = trace["commands"]
        self.velocity = trace.get("velocity")
        self.push = int(trace.get("push_step", 0))
        self.stats = trace.get("stats")
        self.period = float(trace.get("period", PERIOD))
        self.paused = self.slow = False
        self.frame = -1

    def key(self, key, action):
        if action != glfw.PRESS:
            return
        if key == glfw.KEY_SPACE:
            self.paused = not self.paused
        elif key == glfw.KEY_R:
            self.frame = -1
        elif key == glfw.KEY_L:
            self.slow = not self.slow

    def step(self):
        if self.frame < 0 or not self.paused:
            self.frame += 1
            self.robot.data.qpos[:] = self.frames[self.frame]
            mujoco.mj_forward(self.robot.model, self.robot.data)

    def text(self):
        i = self.frame
        result = f"Replay {i+1}/{len(self.frames)}   R restart"
        result += motion_text("Target", self.commands[i])
        if self.robot.cage:
            result += f"\n{self.frame*self.period:.3f} s   Body height {self.robot.data.qpos[2]:.2f} m"
            for wall in sorted(set(self.robot.wall_contacts())):
                result += "   Contact " + ("+X", "+Y", "-X", "-Y")[wall]
        if self.stats is not None:
            from jump import JumpStats
            result += JumpStats(*self.stats[i]).display()
        if self.velocity is not None:
            start = max(0, i+1-round(.5 / PERIOD))
            result += motion_text("Measured", self.velocity[start:i+1].mean(axis=0))
        if self.push and 0 <= (i-self.push)*PERIOD < .5:
            result += f"\nPush at {self.push*PERIOD:.2f} s"
        return result


def panel_marks(scene, robot):
    """Draw 20 cm height bands and mark real contacts in live and replay views."""
    cage = robot.cage
    if cage is None:
        return

    def line(start, end, radius, color):
        if scene.ngeom >= scene.maxgeom:
            return
        geom = scene.geoms[scene.ngeom]
        scene.ngeom += 1
        shape = mujoco.mjtGeom.mjGEOM_CAPSULE
        mujoco.mjv_initGeom(geom, shape, np.zeros(3), np.zeros(3), np.eye(3).ravel(),
                           np.array(color, dtype=np.float32))
        mujoco.mjv_connector(geom, shape, radius, np.array(start), np.array(end))
        geom.emission = .45

    x, y = cage.width/2, cage.depth/2
    for sign in (-1, 1):
        for z in np.arange(0., min(cage.height, 4.), .2):
            base = z == 0.
            radius = .006 if base else .0013
            alpha = .9 if base else .3
            line([sign*x, -y, z], [sign*x, y, z], radius, [.25, .72, 1., alpha])
            line([-x, sign*y, z], [x, sign*y, z], radius, [1., .62, .17, alpha])
        for side in (-1, 1):
            line([sign*x, side*y, 0.], [sign*x, side*y, cage.height], .005, [.7, .85, .97, .85])
    for contact in robot.data.contact:
        if any(g in robot.walls for g in contact.geom):
            line(contact.pos, contact.pos+[0, 0, .001], .018, [1., .96, .3, 1.])


def play(player: Driver | Replay, demo=False):
    # The native passive viewer exposes key-down only. Own the GLFW event
    # loop for driving so releases, focus loss and single presses are distinct.
    if not glfw.init():
        raise RuntimeError("GLFW could not open a display")
    live = player
    model = player.robot.model
    try:
        window = glfw.create_window(1100, 720, "Pentabot", None, None)
        if not window:
            raise RuntimeError("Could not open the Pentabot window")
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        context = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)
        scene = mujoco.MjvScene(model, maxgeom=200)
        camera, options = mujoco.MjvCamera(), mujoco.MjvOption()
        camera.distance, camera.elevation, camera.azimuth = 1.15, -28, 0

        if player.robot.cage:
            camera.distance, camera.elevation, camera.azimuth = 1.62, -25, 42

        def key_event(win, key, scancode, action, mods):
            nonlocal player
            if key == glfw.KEY_ESCAPE:
                glfw.set_window_should_close(win, True)
            elif key == glfw.KEY_B and action == glfw.PRESS and isinstance(live, Driver):
                trace = live.replay()
                if trace is not None:
                    live.stop()
                    player = Replay(trace, live.robot)
                    player.slow = True
            else:
                player.key(key, action)

        def focus(win, focused):
            if not focused and isinstance(player, Driver):
                player.stop()

        def zoom(win, dx, dy):
            camera.distance = np.clip(camera.distance * .9 ** dy, .25, 5.)

        previous = glfw.get_cursor_pos(window)

        def orbit(win, x, y):
            nonlocal previous
            if glfw.get_mouse_button(win, glfw.MOUSE_BUTTON_LEFT):
                camera.azimuth -= .3 * (x - previous[0])
                camera.elevation = np.clip(camera.elevation - .3 * (y - previous[1]), -89, -1)
            previous = x, y

        glfw.set_key_callback(window, key_event)
        glfw.set_window_focus_callback(window, focus)
        glfw.set_scroll_callback(window, zoom)
        glfw.set_cursor_pos_callback(window, orbit)
        frame = 0
        while not glfw.window_should_close(window):
            start = time.monotonic()
            glfw.poll_events()
            if demo and player is live and not player.paused:
                if frame == 25:
                    player.key(glfw.KEY_J, glfw.PRESS)
                if frame == 110:
                    player.key(glfw.KEY_P, glfw.PRESS)
            player.step()
            robot = player.robot
            data = robot.data
            # Leave enough headroom for the high jumps under the HUD.
            height = max(.22, data.qpos[2]-.12) if robot.cage else .10
            camera.lookat[:] = [*data.qpos[:2], height]
            viewport = mujoco.MjrRect(0, 0, *glfw.get_framebuffer_size(window))
            mujoco.mjv_updateScene(model, data, options, None, camera, mujoco.mjtCatBit.mjCAT_ALL, scene)
            panel_marks(scene, robot)
            mujoco.mjr_render(viewport, scene, context)
            text = player.text()
            footer = f"Feet {robot.feet().sum()}   Body contact {robot.dragging()}"
            footer += "\nSpace " + ("resume" if player.paused else "pause")
            footer += "   L " + ("normal speed (now 0.2x)" if player.slow else "slow motion")
            footer += "   Drag to orbit   Scroll to zoom   Esc quit"
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_TOPLEFT,
                               viewport, text, "", context)
            mujoco.mjr_overlay(mujoco.mjtFont.mjFONT_NORMAL, mujoco.mjtGridPos.mjGRID_BOTTOMLEFT,
                               viewport, footer, "", context)
            glfw.swap_buffers(window)
            if player is live and not player.paused:
                frame += 1
            if isinstance(player, Replay) and player.frame+1 == len(player.frames):
                if player is live:
                    break
                player = live
            if demo and frame >= 200:
                print(f"Demo complete at {data.time:.2f} s. Body position {data.qpos[:3]}")
                break
            period = player.period if isinstance(player, Replay) else PERIOD
            time.sleep(max(0., period * (5 if player.slow else 1) - (time.monotonic() - start)))
        context.free()
    finally:
        glfw.terminate()


def run(demo: bool = False, policy: Path | None = None, replay: Path | None = None, slow=False):
    if policy or replay:
        player = Pilot(policy) if policy else Replay(replay)
        player.slow = slow
        play(player, demo)
        return
    # Keep the native MuJoCo control panel for direct joint inspection.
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
            if demo and not paused:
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
                key = chr(keys.get())
                if key == " ":
                    paused = not paused
                elif key == "P":
                    robot.push(30)
                elif key == "R":
                    robot.reset()
                elif key == "D":
                    robot.reset(clearance=.18)
                elif key == "I":
                    robot.reset(orientation=(0., 1., 0., 0.))
            if not paused:
                robot.step()
                frame += 1
            text = "R reset   D drop   I invert   P push   Space pause"
            view.cam.lookat[:] = d.qpos[:3]
            view.set_texts((None, None, text + f"\nFoot contacts {robot.feet().sum()}   "
                            f"Body contact {robot.dragging()}", None))
            view.sync()
            time.sleep(max(0., PERIOD * (5 if slow else 1) - (time.monotonic() - start)))
    for thread in rendering:
        thread.join(timeout=5)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", action="store_true", help="Four-second run with a push.")
    parser.add_argument("--slow", action="store_true", help="Run at one fifth speed.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--policy", type=Path, help="Trusted local checkpoint directory")
    mode.add_argument("--replay", type=Path, help="Evaluation .npz trace")
    args = parser.parse_args()
    if args.replay and args.demo:
        parser.error("Choose a demo or a replay")
    run(**vars(args))
