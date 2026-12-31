"""Draw slow-motion views of two published trials by rerunning the locked physics."""

from pathlib import Path
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from mobility.evidence import read
from powerdrive import evaluate
from powerdrive.freeze import check
from . import wall_recovery

S = 2
MINT, BLUE, PEACH = "#65f3ce", "#7bcdff", "#ff9469"
WHITE, MUTED, BACK = "#ebf7fc", "#96b6c7", "#081722"


def trajectory(path, *, passed=True):
    record = read(path)
    trial = record["benchmark"]
    _, p = evaluate.variant(check(), trial["high"])
    frames = []
    original = evaluate.game

    def game(*args):
        g = original(*args)
        tick = g.tick

        def capture(cmd):
            result = tick(cmd)
            w = g.world
            expected = record["frames"][len(frames)]
            np.testing.assert_allclose(w.data.qpos, expected["qpos"], atol=1e-8, rtol=0)
            assert g.driver.active == expected["skill"]
            frames.append(
                (np.vstack((w.data.xpos[1:12], w.data.site_xpos[:5])), cmd.jump, g.driver.active)
            )
            return result

        g.tick = capture
        return g

    try:
        evaluate.game = game
        result = evaluate.trial(p, trial["case"], trial["seed"])
        assert len(frames) == len(record["frames"])
        assert result == trial["result"] and result["passed"] == passed
    finally:
        evaluate.game = original
    edges = [i for i, r in enumerate(frames) if r[1]]
    return frames, edges, result


@lru_cache
def font(px, face):
    path = "lato/Lato-Black" if face == "title" else "dejavu/DejaVuSansMono"
    return ImageFont.truetype(f"/usr/share/fonts/truetype/{path}.ttf", px * S)


def closeup(age, result):
    launch = result["launch"]
    return (age + 1) * 0.02 >= launch["takeoff_s"] + launch["air_s"] + launch["recovery_s"]


def orientation(pen, pose, project, age, result, skill, x, y):
    """The gold dot follows the chassis +Z direction through the roll."""
    gold = "#ffcf66"
    centre = np.array(project(pose[0]))
    top = np.array(project(pose[-1]))
    direction = (top - centre) / np.linalg.norm(top - centre)

    def dot(c, radius, color):
        a, b = c
        r = radius * S
        pen.ellipse((a - r, b - r, a + r, b + r), fill=color)

    dot(top, 6, BACK)
    dot(top, 4, gold)
    origin = np.array([x, y]) * S
    dot(origin, 15, "#315264")
    dot(origin, 13, BACK)
    end = origin + direction * 10 * S
    pen.line([tuple(origin), tuple(end)], gold, 3 * S)
    dot(end, 3, gold)
    launch = result["launch"]
    touchdown = launch["takeoff_s"] + launch["air_s"]
    elapsed = (age + 1) * 0.02
    if closeup(age, result):
        knee = result["knee_deg"][age]
        if age < result["drive_start"]:
            status = "UPSIDE DOWN"
        elif age < result["drive_end"]:
            status = "3 + W   /   REVERSING KNEES"
        else:
            status = "INVERTED STANCE"
        pen.text(
            ((x + 24) * S, (y + 36) * S),
            f"MEAN KNEE ANGLE   {knee:+.0f}°",
            font=font(17, "mono"),
            fill=WHITE,
            anchor="lm",
        )
    elif elapsed >= touchdown:
        status = "LANDING"
    elif skill == "wall":
        status = "WALL PUSH"
    elif pose[-1, 2] - pose[0, 2] < 0.04:
        status = "FLIPPING"
    else:
        status = "UPRIGHT"
    pen.text(((x + 24) * S, y * S), status, font=font(16, "mono"), fill=gold, anchor="lm")


def draw(a, b, t):
    size = (1100, 480)
    im = Image.new("RGB", tuple(x * S for x in size), BACK)
    pen = ImageDraw.Draw(im)

    def pt(x, y):
        return (round(S * x), round(S * y))

    def label(x, y, text, px, color=WHITE, face="mono"):
        pen.text(pt(x, y), text, fill=color, font=font(px, face), anchor="lt")

    def bar(a, b, w, c):
        pen.line((a, b), fill=c, width=round(w * S))
        for x, y in [a, b]:
            r = w * S / 2
            pen.ellipse((x - r, y - r, x + r, y + r), fill=c)

    def line(x, y, u, v, c):
        pen.line((pt(x, y), pt(u, v)), c, S)

    label(36, 27, "HIGH   /   J   /   ⅓ SPEED", 16, MINT)
    label(35, 59, "Standing jump", 31, WHITE, "title")
    label(555, 27, "WALL   /   J + J   /   ⅓ SPEED", 16, BLUE)
    label(554, 59, "Wall jump", 31, WHITE, "title")
    label(914, 28, f"{t*20:+5d} ms", 17)
    line(510, 24, 510, 456, "#1c3c4c")
    line(38, 164, 480, 164, "#234750")
    label(37, 142, "1.00 m", 13, MUTED)
    for k in range(5):
        line(38, 164 + 55 * k, 480, 164 + 55 * k, "#143442" if k else "#38615e")
    line(38, 384, 480, 384, "#6898aa")
    line(555, 384, 1030, 384, "#6898aa")
    zoom = closeup(t, b[2])
    if not zoom:
        line(555, 264, 1030, 264, "#38615e")
        label(555, 240, "0.50 m", 14, MINT)
        for z in range(128, 384, 16):
            line(1031, z, 1045, z - 10, "#264254")
        line(1030, 118, 1030, 384, BLUE)
    for wall, (frames, edges, r) in enumerate((a, b)):
        pos, press, skill = frames[min(edges[0] + t, len(frames) - 1)]
        origin = frames[edges[0]][0][0, :2]
        u = np.array([0.8, 0.6])
        if wall:
            axis = np.argmax(abs(origin))
            u = np.eye(2)[axis] * np.sign(origin[axis])
        v = np.array([-u[1], u[0]])
        scale = (600 if zoom else 240) if wall else 220

        def project(p):
            if wall and zoom:
                x = 792 + scale * ((p[:2] - pos[0, :2]) @ u)
            elif wall:
                x = 1030 + scale * (p[:2] @ u - 2.44)
            else:
                x = 258 + scale * ((p[:2] - origin) @ u)
            return pt(x, 384 - scale * p[2])

        def leg(i):
            hip, knee, tip = pos[1 + i * 2], pos[2 + i * 2], pos[11 + i]
            for q, w, c in [(hip, knee, MINT), (knee, tip, BLUE)]:
                bar(project(q), project(w), 10, BACK)
                bar(project(q), project(w), 6, c)
            for q in (hip, knee):
                bar(project(q), project(q), 11, "#376072")
                bar(project(q), project(q), 5, WHITE)
            bar(project(tip), project(tip), 8, PEACH if not i else MINT)

        for front in (False, True):
            for i in range(5):
                if ((pos[1 + i * 2, :2] - pos[0, :2]) @ v > 0) == front:
                    leg(i)
            if not front:
                p = project(pos[0])
                for width, c in [(38, BACK), (33, WHITE), (22, "#19445b"), (10, MINT)]:
                    bar(p, p, width * (1.58 if wall and zoom else 1), c)
        if wall:
            orientation(pen, pos, project, t, r, skill, 578, 138)
        x = 555 if wall else 38
        for j, e in enumerate(edges):
            now = t - (e - edges[0])
            col = PEACH if 0 <= now <= 4 else (BLUE if wall else MINT) if now >= 0 else MUTED
            xx = x + j * 44
            pen.rounded_rectangle(
                (pt(xx, 414), pt(xx + 34, 448)), radius=6 * S, outline=col, width=2 * S
            )
            label(xx + 12, 423, "J", 16, col)
        label(x + len(edges) * 44 + 6, 423, skill.upper(), 16, MUTED)
        if wall:
            label(850, 422, f'{r["wall"]["impulse"]:.2f} N·s push', 17, BLUE)
        else:
            label(280, 422, f'{r["launch"]["clearance"]:.3f} m clear', 17, MINT)
    return im.resize(size, Image.Resampling.LANCZOS)


def build(folder, out):
    left = trajectory(folder / "high-standing-pass.json.gz")
    right = wall_recovery.trajectory()
    images = [draw(left, right, t) for t in range(-8, len(right[0]) - right[1][0])]
    images[0].save(out, save_all=True, append_images=images[1:], duration=60, loop=0, disposal=2)


if __name__ == "__main__":
    build(Path("powerdrive/replays"), Path("docs/jumps.gif"))
