"""Build the README triptych from three verified MuJoCo trials with python -m docs.showcase."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw
from mobility.evidence import read
from . import wall_recovery
from .jumps import BACK, BLUE, MINT, MUTED, PEACH, S, WHITE, closeup, font, orientation, trajectory

WIDTH, HEIGHT = 420, 530
RULE = "#284552"
GRID = "#14303e"
FLOOR = 418
REPLAYS = Path("powerdrive/replays")
TICK_MS = 20
JUMP_SLOWDOWN = 3


def point(x, y):
    return round(S * x), round(S * y)


def label(pen, x, y, text, size, color=WHITE, face="mono", anchor="lt"):
    pen.text(point(x, y), text, font=font(size, face), fill=color, anchor=anchor)


def line(pen, x, y, x2, y2, color=RULE):
    pen.line([point(x, y), point(x2, y2)], color, S)


def spider(pen, pose, project, depth_axis, scale, pixels_per_metre):
    """Project five hip/knee/foot chains, depth-sorted around the chassis."""

    def rod(a, b, width, color):
        radius = width * S * scale / 2
        pen.line([a, b], color, round(2 * radius))
        for x, y in (a, b):
            pen.ellipse((x - radius, y - radius, x + radius, y + radius), fill=color)

    centre = project(pose[0])
    legs = []
    for i in range(5):
        a, b = pose[2 * i + 1 : 2 * i + 3]
        c = pose[11 + i]
        depth = (c[:2] - pose[0, :2]) @ depth_axis
        legs.append((depth, i, project(a), project(b), project(c)))
    for front in (False, True):
        for depth, i, a, b, c in sorted(legs):
            if (depth >= 0) != front:
                continue
            for p, q, base, shine in ((a, b, "#148875", MINT), (b, c, "#226c9c", BLUE)):
                rod(p, q, 12, "#06131c")
                rod(p, q, 9, base)
                rod(p, q, 4, shine)
            for p in (a, b):
                for d, col in ((15, BACK), (12, "#aac7da"), (8, "#23445a"), (4, WHITE)):
                    rod(p, p, d, col)
            rod(c, c, 13, BACK)
            rod(c, c, 9, PEACH if i == 0 else MINT)
        if not front:
            for d, col in (
                (52, BACK),
                (46, "#729bab"),
                (39, WHITE),
                (28, "#214356"),
                (20, "#0c2333"),
                (10, MINT),
            ):
                # Match the 100 mm chassis diameter even when joints are
                # enlarged for readability in the side views.
                rod(centre, centre, d * 0.1 * pixels_per_metre / (52 * scale), col)


def sprint_view(pen, pose, origin, axis):
    # Follow the chassis with a fixed view direction. The grid stays in world coordinates.
    cross = np.array([-axis[1], axis[0]])
    centre = pose[0, :2]

    def project(p):
        xy = p[:2] - centre
        return point(202 + 485 * (xy @ axis), 312 + 485 * (0.74 * (xy @ cross) - 0.67 * p[2]))

    at = (centre - origin) @ axis
    for i in range(-6, 7):
        x = (i * 0.1 - at % 0.1) * 485 + 202
        line(pen, x, 155, x, 430, GRID)
    for j in range(-4, 5):
        y = 312 + (j * 0.1 - (centre - origin) @ cross) * 485 * 0.74
        if 155 <= y <= 430:
            line(pen, 0, y, WIDTH, y, RULE if j == 0 else GRID)
    for i in range(6):
        x = 202 + (i * 0.5 - at) * 485
        if 0 < x < WIDTH:
            line(pen, x, 155, x, 430, "#234658")
            if x < WIDTH - 55:
                label(pen, x + 7, 164, f"{i*.5:g} m", 14, MUTED)
    spider(pen, pose, project, cross, 1.36, 485)


def jump_view(pen, pose, origin):
    for j in range(5):
        y = FLOOR - j * 52
        line(pen, 24, y, WIDTH - 24, y, GRID if j < 4 else "#32685f")
    label(pen, 24, FLOOR - 231, "1 m", 16, MINT)
    axis = np.array([0.8, 0.6])

    def project(p):
        return point(214 + 208 * ((p[:2] - origin) @ axis), FLOOR - 208 * p[2])

    spider(pen, pose, project, np.array([-0.6, 0.8]), 0.77, 208)


def wall_view(pen, pose, origin, skill, age, result):
    side = int(np.argmax(abs(origin)))
    axis = np.eye(2)[side] * np.sign(origin[side])
    depth = np.array([-axis[1], axis[0]])
    if closeup(age, result):

        def detail(p):
            return point(WIDTH / 2 + 500 * ((p[:2] - pose[0, :2]) @ axis), FLOOR - 500 * p[2])

        spider(pen, pose, detail, depth, 1.35, 500)
        orientation(pen, pose, detail, age, result, skill, 45, 168)
        return
    wall = WIDTH - 34
    scale = 224
    for j in range(1, 5):
        y = FLOOR - j * scale / 4
        line(pen, 24, y, wall, y, "#38615e" if j == 2 else GRID)
    label(pen, 24, FLOOR - scale / 2 - 22, "0.50 m", 16, MINT)
    for y in range(178, FLOOR, 12):
        line(pen, wall, y, wall + 11, y - 9, RULE)
    pen.line([point(wall, 166), point(wall, FLOOR)], PEACH if skill == "wall" else BLUE, 3 * S)

    def project(p):
        return point(wall + scale * (p[:2] @ axis - 2.44), FLOOR - scale * p[2])

    spider(pen, pose, project, depth, 0.83, scale)
    orientation(pen, pose, project, age, result, skill, 45, 168)


def frame(trials, t, result):
    im = Image.new("RGB", point(WIDTH * 3, HEIGHT), BACK)
    pen = ImageDraw.Draw(im)
    label(pen, 29, 22, "PENTABOT", 42, WHITE, "title")
    label(pen, WIDTH * 3 - 30, 33, "MUJOCO    /    1 kHz PHYSICS", 17, MUTED, anchor="rt")
    line(pen, 0, 84, WIDTH * 3, 84)
    for i, (frames, edges, metric, axis) in enumerate(trials):
        panel = Image.new("RGB", point(WIDTH, HEIGHT), BACK)
        draw = ImageDraw.Draw(panel)
        # Hold the standing jump's final pose while the wall recovery finishes.
        index = t % len(frames) if i == 0 else min(t // JUMP_SLOWDOWN, len(frames) - 1)
        pose = frames[index][0]
        origin = frames[0][0][0, :2]
        if i == 0:
            sprint_view(draw, pose, origin, axis)
        else:
            if i == 1:
                jump_view(draw, pose, origin)
            else:
                wall_view(draw, pose, origin, frames[index][2], index - edges[0], result)
            line(draw, 24, FLOOR, WIDTH - 24, FLOOR, MUTED)
        title = ("Sprint", "High jump", "Wall jump")[i]
        accent = (PEACH, MINT, BLUE)[i]
        label(draw, 28, 113, f"0{i+1}", 19, accent)
        label(draw, 70, 104, title, 34, WHITE, "title")
        label(draw, WIDTH - 28, 114, "1×" if i == 0 else "⅓ SPEED", 18, accent, anchor="rt")
        line(draw, 26, 450, WIDTH - 26, 450)
        for j, edge in enumerate(edges):
            active = index >= edge and (i == 0 or index - edge < 5)
            x = 28 + j * 44
            draw.rounded_rectangle(
                (point(x, 473), point(x + 35, 508)),
                radius=6 * S,
                fill=accent if active else BACK,
                outline=accent,
                width=2 * S,
            )
            label(
                draw,
                x + 18,
                490,
                "4" if i == 0 else "J",
                20,
                BACK if active else accent,
                anchor="mm",
            )
        label(draw, WIDTH - 28, 481, metric, 19, accent, anchor="rt")
        im.paste(panel.crop((0, 86 * S, WIDTH * S, HEIGHT * S)), point(i * WIDTH, 86))
        if i:
            line(pen, i * WIDTH, 100, i * WIDTH, HEIGHT - 20)
    return im.resize((WIDTH * 3, HEIGHT), Image.Resampling.LANCZOS)


def build():
    path = REPLAYS / "sprint-fail.json.gz"
    sprint, _, s = trajectory(path, passed=False)
    jump, j, h = trajectory(REPLAYS / "high-standing-pass.json.gz")
    wall, w, r = wall_recovery.trajectory()
    commands = [f["cmd"] for f in read(path)["frames"]]
    np.testing.assert_allclose(np.diff([c["t"] for c in commands]), TICK_MS / 1000)
    start = next(i for i, cmd in enumerate(commands) if any(cmd["move"]))
    # Align both jump presses and the start of the first sprint.
    lead = w[0]
    assert start >= lead and j[0] >= lead
    sprint = sprint[start - lead :]
    jump = jump[j[0] - lead :]
    duration = len(wall) * JUMP_SLOWDOWN
    assert duration % len(sprint) == 0
    axis = sprint[-1][0][0, :2] - sprint[lead][0][0, :2]
    axis /= np.linalg.norm(axis)
    trials = [
        (sprint, [lead], f'{s["segments"][0]["forward"]:.2f} m/s mean', axis),
        (jump, [lead], f'{h["launch"]["clearance"]:.3f} m clear', None),
        (wall, w, f'{r["launch"]["clearance"]:.3f} m clear', None),
    ]
    # A shared palette keeps the slow panels pixel-identical between their ticks.
    palette = frame(trials, 0, r).quantize()
    images = [
        frame(trials, t, r).quantize(palette=palette, dither=Image.Dither.NONE)
        for t in range(duration)
    ]
    images[0].save(
        Path(__file__).with_name("showcase.gif"),
        save_all=True,
        append_images=images[1:],
        duration=TICK_MS,
        loop=0,
    )


if __name__ == "__main__":
    build()
