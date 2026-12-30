"""Draw a projected rig from the recorded walking commands. Run python -m docs.banner."""

from pathlib import Path
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from mobility.evidence import read
from mobility.benchmark import SPEC, build
from workbench.driver import Command


def frames():
    source = read("mobility/replays/drive10-human-key2.json.gz")
    game = build("drive10", source["scene"], source["seed"])
    w = game.world
    for index, frame in enumerate(source["frames"][:225]):
        game.tick(Command(**frame["cmd"]))
        np.testing.assert_allclose(w.data.qpos, frame["qpos"], atol=1e-7, rtol=0)
        if index >= 50 and (index - 50) % 3 == 0:
            yield draw(w.data, frame["cmd"]["move"][0])


def draw(state, request):
    scale = 2
    size = (1100, 372)
    image = Image.new("RGB", tuple(s * scale for s in size), "#081722")
    d = ImageDraw.Draw(image)

    def p(x, y):
        return round(x * scale), round(y * scale)

    def label(x, y, text, size, color, face="mono"):
        path = (
            "/usr/share/fonts/truetype/"
            + {
                "mono": "dejavu/DejaVuSansMono.ttf",
                "title": "lato/Lato-Black.ttf",
                "body": "lato/Lato-Regular.ttf",
            }[face]
        )
        d.text(p(x, y), text, font=ImageFont.truetype(path, size * scale), fill=color, anchor="lt")

    def segment(a, b, width, color):
        d.line((a, b), width=int(width * scale), fill=color)
        for x, y in [a, b]:
            r = width * scale / 2
            d.ellipse((x - r, y - r, x + r, y + r), fill=color)

    base = state.xpos[1]

    def project(xyz, floor=False):
        x, y, z = xyz
        x -= base[0]
        y -= base[1]
        return p(
            837 + 700 * (0.88 * x - 0.475 * y),
            216 + 700 * (0.32 * x + 0.59 * y - (0 if floor else 0.74 * z)),
        )

    for i in range(-10, 12):
        a = 0.08 * i
        color = "#1a3844" if i % 5 == 0 else "#102b38"
        d.line([project((a, b, 0)) for b in (-2, 2)], color, scale)
        d.line([project((b, a, 0)) for b in (-2, 2)], color, scale)
    d.rectangle((0, 0, *p(522, 372)), fill="#081722")
    d.polygon((p(521, 0), p(600, 0), p(521, 372)), fill="#081722")
    mint = "#61f5cf"
    white = "#edf7fc"
    label(48, 42, "M U J O C O    /    L O C O M O T I O N", 14, mint)
    label(43, 92, "PENTABOT", 84, white, "title")
    label(48, 197, "Five legs. Fifteen joints. One driver.", 26, "#bdd3df", "body")
    d.line((p(50, 268), p(470, 268)), "#285262", 2)
    for x, name, value in [
        (50, "CONTROL", "50 Hz"),
        (212, "PHYSICS", "1 kHz"),
        (370, "MASS", "2 kg"),
    ]:
        label(x, 290, name, 14, "#8aa8b8")
        label(x, 315, value, 19, white)
    links = []
    for i in range(5):
        a, b = state.xpos[2 + 2 * i : 4 + 2 * i]
        c = state.site_xpos[i]
        for v, u in [(a, b), (b, c)]:
            segment(project(v, True), project(u, True), 13, "#06111b")
        links.append((a, b, c, i))

    def limb(a, b, c, i):
        for v, u, col, bright in [(b, c, "#237ab0", "#77caff"), (a, b, "#1caa9a", mint)]:
            segment(project(v), project(u), 17, "#061520")
            segment(project(v), project(u), 12, col)
            segment(project(v), project(u), 5, bright)
        for point in (a, b):
            center = project(point)
            for width, col in [(22, "#061520"), (17, "#adcddd"), (12, "#184051"), (6, white)]:
                segment(center, center, width, col)
        foot = project(c)
        segment(foot, foot, 16, "#081722")
        segment(foot, foot, 11, "#ff8355" if i == 0 else mint)

    for front in (False, True):
        for a, b, c, i in links:
            if (project(a)[1] > project(base)[1]) == front:
                limb(a, b, c, i)
        if not front:
            center = project(base)
            for width, col in [
                (88, "#061520"),
                (81, "#83a9be"),
                (74, "#cbe1eb"),
                (61, white),
                (42, "#22465b"),
                (34, "#0c2431"),
            ]:
                segment(center, center, width, col)
            segment(center, center, 17, mint)
    label(931, 26, "DRIVE10 / WALK", 14, white)
    label(926, 330, f"X  {request+0.:+.2f} m/s", 15, mint)
    return image.resize(size, Image.Resampling.LANCZOS)


if __name__ == "__main__":
    images = list(frames())
    images[0].save(
        Path(__file__).with_name("pentabot.gif"),
        save_all=True,
        append_images=images[1:],
        duration=60,
        loop=0,
    )
