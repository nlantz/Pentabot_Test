"""Drive Pentabot in a four-wall arena, or verify the learned maneuvers headlessly."""

import argparse
import copy
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import glfw
import numpy as np

from directional import DirectionalPolicy
from evaluate import Controller
from pentabot import LEGS
from physics import BEARINGS, Cage, DT, Robot
from locomotion import PERIOD
from simulate import Driver, motion_text, play
from wall_skill import (EXIT_STEPS, MOTORS, MOVES, STRIDES, TRACK_FROM, WALL_COUNT,
                        FlightLog, actions, approach, departure, grade, rollout)

EXAMPLES = Path(__file__).parent / "examples"
CORNERS = tuple(k for k in MOVES if WALL_COUNT[k] == 2)
PLANNER = ThreadPoolExecutor(max_workers=1)
LABELS = ("+X", "+Y", "-X", "-Y")


def select(ranges, velocity, corner):
    """Choose a wall-local frame from proximity rays and requested travel."""
    x = 0 if ranges[0] <= ranges[2] else 2
    y = 1 if ranges[1] <= ranges[3] else 3
    if max(ranges[x], ranges[y]) <= .90:
        return corner, (x, y)
    if min(ranges) <= .90:
        wall = int(np.argmin(ranges))
        return "single", (wall, (wall+1) % 4)
    wall = int(np.argmax(BEARINGS @ velocity))
    return "running", (wall, (wall+1) % 4)


def orient(weights, mirrored, inverted, lead):
    # Reflection in the wall frame reverses leg order and shoulder yaw.
    # Turning the body over also changes the signs of pitch and knee.
    values = np.array(weights, dtype=float).reshape(-1, LEGS, 3)
    order = (np.arange(LEGS) - lead) % LEGS
    if mirrored != inverted:
        order = (-order) % LEGS
        values[:, :, 0] *= -1
    if inverted:
        values[:, :, 1:] *= -1
    return values[:, order].reshape(-1, 15), order


def predict(env, run, walk, move, walls, candidates, command):
    """Try learned motions in a private model state while the live robot walks."""
    for i in range(STRIDES):
        env.step(run.action(env.observe(), i))
    saved = env.robot.data
    for index, weights in enumerate(candidates):
        env.robot.data = copy.copy(saved)
        result = rollout(env, walk, move, weights, command, walls, screen=True)
        if result["passed"]:
            return index
    return 0


class Arena(Driver):
    def __init__(self, profile="extreme", cage=Cage(), skills=EXAMPLES/"arena.json", drive_path=None):
        robot = Robot(servo=MOTORS[profile], cage=cage)
        super().__init__(Controller(EXAMPLES/"walking", robot=robot))
        self.profile = profile
        self.env = self.controller.env
        bundle = json.loads(skills.read_text())
        drive = bundle.get("steering", {}).get(profile, self.controller.run["directional"])
        if drive_path:
            drive = json.loads(drive_path.read_text())
        self.drive = DirectionalPolicy(self.env, drive)
        self.skills = {**bundle["extreme"], **bundle.get(profile, {})}
        self.practice = self.corner = "double"
        self.busy = False
        self.forecast = None
        self.reset(False)

    def reset(self, inverted, offset=(0., 0.)):
        if self.busy:
            self.stop()
        self.held.clear()
        self.result = {}
        self.frames = []
        self.phase = "Ready"
        self.busy = False
        self.move = self.practice
        cage = self.robot.cage
        xy = np.array([cage.width, cage.depth])/2 - self.skills[self.move]["start_m"]
        xy[WALL_COUNT[self.move]:] = 0.
        self.env.reset(options=dict(command=np.zeros(3), inverted=inverted, xy=xy+offset))

    def key(self, key, action):
        if action == glfw.PRESS and glfw.KEY_1 <= key <= glfw.KEY_5:
            self.practice = MOVES[key-glfw.KEY_1]
            if self.practice in CORNERS:
                self.corner = self.practice
            self.reset(False)
            self.request(practice=True)
        elif action == glfw.PRESS and key == glfw.KEY_T:
            self.corner = CORNERS[(CORNERS.index(self.corner)+1) % len(CORNERS)]
        else:
            super().key(key, action)

    def request(self, *, practice=False):
        if self.busy:
            return
        if practice:
            self.move, self.walls = self.practice, (0, 1)
        else:
            self.move, self.walls = select(self.robot.ranges(), self.command(), self.corner)
        self.axes = BEARINGS[list(self.walls), :2]
        self.busy = True
        self.phase = "Align"
        self.ticks = self.quiet = 0
        self.result = {}
        self.frames = []
        self.tracking = []
        self.disturbed = self.robot.push_steps > 0

    def stop(self):
        super().stop()
        if self.forecast:
            self.forecast.cancel()
        if self.busy:
            self.phase = "Cancelled"
            self.busy = False
            self.frames.clear()

    def _line_up(self):
        r = self.robot
        wall = self.walls[0]
        error = r.ranges()[list(self.walls)] - self.skills[self.move]["start_m"]
        error[WALL_COUNT[self.move]:] = 0.
        body = r.data.xmat[1]
        yaw = wall*np.pi/2 - np.arctan2(body[3], body[0])
        sector = 2*np.pi/LEGS
        nearest = round(yaw/sector)
        self.lead = nearest if body[8] > 0 else -nearest
        yaw -= nearest*sector
        close = np.max(np.abs(error)) < .0015 and abs(yaw) < .004
        self.quiet = self.quiet+1 if close else 0
        drive = error @ self.axes
        drive *= .30/max(.035, np.linalg.norm(drive))
        turn = np.sign(yaw)*np.clip(abs(yaw)*6., .085, .7) if abs(yaw) >= .004 else 0.
        self.env.command = np.zeros(3) if close else np.r_[drive, turn]
        self.env.step(self.controller.action())
        self.ticks += 1
        if self.quiet >= 20 and r.feet().sum() >= 3:
            self._prepare()
        elif self.ticks >= 450:
            self.stop()
            self.phase = "Timeout"

    def _prepare(self):
        self.phase, self.ticks = "Run-up", 0
        self.start = self.robot.data.qpos[:2].copy()
        skill = self.skills[self.move]
        mirrored = np.linalg.det(self.axes) < 0
        inverted = self.robot.data.xmat[1, 8] < 0
        primary, order = orient(skill["weights"], mirrored, inverted, self.lead)
        self.candidates = [primary] + [orient(w, mirrored, inverted, self.lead)[0]
                                      for w in skill.get("alternatives", [])]
        params = np.array(self.controller.run["directional"])
        params[:LEGS] = params[order]
        self.walk = DirectionalPolicy(self.env, params)
        self.env.command = approach(self.move)
        self.env.command[:2] = self.env.command[:2] @ self.axes
        self.precontact = False
        self.forecast = None
        if len(self.candidates) > 1:
            shadow = self.env.snapshot()
            self.forecast = PLANNER.submit(predict, shadow, self.walk,
                                           self.controller.directional, self.move,
                                           self.walls, self.candidates, self._exit_command())

    def _sample(self):
        if self.phase == "Run-up":
            self.precontact |= bool(self.robot.wall_contacts())
        else:
            self.log.sample()
        if self.substep % 4 == 0:
            self.frames.append((self.robot.data.qpos.copy(), self.env.command.copy()))
        self.substep += 1

    def _run(self):
        self.env.step(self.walk.action(self.env.observe(), self.ticks), sample=self._sample)
        self.ticks += 1
        if self.ticks == STRIDES:
            travel = self.robot.data.qpos[:2] - self.start
            self.speed = float(travel @ (self.env.command[:2]/.30)) / (STRIDES*PERIOD)
            self.log = FlightLog(self.robot, self.walls)
            self.choice = self.forecast.result() if self.forecast else 0
            self.targets = actions(self.robot, self.candidates[self.choice])
            self.phase = "Jump"

    def _exit_command(self):
        command = self.command()
        if np.any(command[:2]):
            local = self.axes @ command[:2]
            if self.move != "running":
                local[0] = -abs(local[0])
            if self.move in CORNERS:
                local[1] = -abs(local[1])
        else:
            local = departure(self.move)[:2]
        command[:2] = local @ self.axes
        return command

    def step(self):
        if self.paused:
            return
        self.substep = 0
        if self.busy and self.robot.push_steps:
            self.disturbed = True
        if not self.busy:
            self.env.command = self.command()
            self.env.step(self.drive.action(self.env.observe(), self.env.steps))
            return
        if self.phase == "Align":
            self._line_up()
            return
        if self.phase == "Run-up":
            self._run()
            return
        if self.phase == "Jump":
            target = next(self.targets, None)
            if target is not None:
                self.robot.data.ctrl[:] = target
                self.robot.step(sample=self._sample)
                return
            self.phase, self.ticks = "Exit", 0
        self.env.command = self._exit_command()
        action = self.controller.directional.action(self.env.observe(), self.ticks)
        record = self.env.step(action, sample=self._sample)[-1]
        if self.ticks >= TRACK_FROM:
            self.tracking.append(record["velocity"] - self.env.command)
        self.ticks += 1
        if self.ticks == EXIT_STEPS:
            self.result = grade(self.log, self.move, self.tracking)
            self.result.update(approach_mps=self.speed, precontact=self.precontact, variant=self.choice)
            self.result["disturbed"] = self.disturbed
            self.result["passed"] &= self.speed > .15 and not self.precontact and not self.disturbed
            self.phase = "PASS" if self.result["passed"] else "Miss"
            self.busy = False

    def replay(self):
        if self.busy or not self.frames:
            return None
        qpos, commands = zip(*self.frames)
        return dict(qpos=np.array(qpos), commands=np.array(commands), period=4*DT)

    def text(self):
        ranges = self.robot.ranges()
        upcoming, _ = select(ranges, self.command(), self.corner)
        text = ("1 Run   2 Wall   3 Double   4 Corner   5 Triple     B Replay"
                f"\nWASD drive   Q/E turn   J {upcoming}   T corner mode   X stop   R reset   I invert"
                f"\n{self.profile}   {self.move}   {self.phase}   " +
                "  ".join(f"{k} {v:.2f}m" for k, v in zip(LABELS, ranges)))
        text += motion_text("Command", self.env.command)
        if self.result:
            contacts = self.result["contacts"]
            text += "\n" + "   ".join(f"{LABELS[self.walls[c['wall']]]} {c['impulse_ns']:.2f} Ns"
                                     for c in contacts)
            text += (f"   Peak {self.result['peak_m']:.2f} m"
                     f"   Floor-free {self.result['touchdown_ms']-self.result['takeoff_ms']} ms")
        elif self.robot.wall_contacts():
            text += "\nContact   " + "   ".join(LABELS[i] for i in set(self.robot.wall_contacts()))
        return text


def verify(arena, move, *, offset=(0., 0.), inverted=False, practice=True):
    arena.paused = False
    arena.practice = move
    if move in CORNERS:
        arena.corner = move
    arena.reset(inverted, offset)
    arena.request(practice=practice)
    while arena.busy:
        arena.step()
    if arena.move != move or not arena.result:
        return dict(passed=False, phase=arena.phase, chosen=arena.move)
    return arena.result


def check_positions(arena, move, count, seed):
    """Vary the corner, side facing up, and initial offset for free-driving checks."""
    arena.practice = move
    arena.reset(False)
    origin = arena.robot.data.qpos[:2].copy()
    reports = []
    for i in range(count):
        sign = np.array([1 if i%2 == 0 else -1, 1 if (i//2)%2 == 0 else -1])
        offset = (sign-1)*origin + np.random.default_rng(seed+i).uniform(-.07, .07, 2)
        result = verify(arena, move, offset=offset, inverted=bool((i//4)%2), practice=False)
        reports.append(result)
    wins = sum(r["passed"] for r in reports)
    return dict(passed=wins == count, successes=wins, attempts=count, trials=reports)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", choices=MOVES)
    parser.add_argument("--slow", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--trials", type=int, default=0, help="Vary starts per move during verification")
    parser.add_argument("--seed", type=int, default=32890)
    parser.add_argument("--profile", choices=MOTORS, default="extreme")
    parser.add_argument("--drive", type=Path, help="Manual steering weights from train_drive.py")
    parser.add_argument("--skills", type=Path, default=EXAMPLES/"arena.json")
    for name, default in vars(Cage()).items():
        parser.add_argument("--"+name, type=float, default=default)
    args = parser.parse_args()
    if args.trials < 0 or (args.trials and not args.verify):
        parser.error("Use --verify and a positive trial count")
    cage = Cage(**{k: vars(args)[k] for k in vars(Cage())})
    arena = Arena(args.profile, cage, args.skills, args.drive)
    if args.verify:
        moves = [args.demo] if args.demo else MOVES
        results = {k: check_positions(arena, k, args.trials, args.seed) if args.trials
                   else verify(arena, k) for k in moves}
        print(json.dumps(results, indent=2))
        raise SystemExit(0 if all(r["passed"] for r in results.values()) else 1)
    arena.slow = args.slow
    if args.demo:
        arena.key(glfw.KEY_1+MOVES.index(args.demo), glfw.PRESS)
    play(arena)
