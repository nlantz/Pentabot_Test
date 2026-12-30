"""SDL2 game-controller events with raw joystick fallback. No display required."""

import ctypes as ct
from ctypes.util import find_library
from math import hypot
import struct

from .driver import Command

KEYS = {
    "forward": ("W", "S"),
    "left": ("A", "D"),
    "aim_forward": ("Up", "Down"),
    "aim_left": ("Left", "Right"),
}


def mapping(device):
    keyboard = device == "Keyboard"
    names = ["jump", "attack", "brace", "climb", "cancel", "pause", "reset", "yaw_left", "yaw_right"]
    codes = (
        ["J", "K", "B", "C", "X", "Space", "R", "Q", "E"] if keyboard else [0, 2, 1, 3, 4, 6, 8, 9, 10]
    )
    return dict(
        axes=dict(forward=1, left=0, aim_forward=3, aim_left=2),
        buttons=dict(zip(names, codes)),
        dead=[0 if keyboard else 0.1] * 2,
        sensitivity=[1.0, 1.0],
        invert=[],
        center={},
        span={},
    )


class Device:
    def __init__(self, name="Keyboard", profile=None):
        self.name = name
        self.profile = profile or mapping(name)
        self.clear()

    def clear(self):
        self.raw, self.held, self.edges = {}, set(), set()

    def button(self, key, down):
        if down and key not in self.held:
            self.edges.add(key)
            self.held.add(key)
        elif not down:
            self.held.discard(key)

    def axis(self, index, value):
        self.raw[index] = value

    def hints(self):
        lower = self.name.lower()
        labels = (
            ["Cross", "Circle", "Square", "Triangle"]
            if any(s in lower for s in ("sony", "playstation", "dual", "ps4", "ps5"))
            else ["A", "B", "X", "Y"]
        )
        if "generic" in lower or "raw" in lower:
            labels = []
        return "  ".join(
            f"{k} {labels[v] if isinstance(v,int) and 0<=v<len(labels) else v}"
            for k, v in self.profile["buttons"].items()
        )

    def read(self, t):
        p = self.profile
        # Sample a brief movement tap once even if both events arrived between ticks.
        movement = self.held | self.edges if self.name == "Keyboard" else self.held

        def axis(key):
            i = p["axes"][key]
            high, low = KEYS[key]
            keys = movement if key in ("forward", "left") else self.held
            v = self.raw.get(i, int(low in keys) - int(high in keys))
            centered = (v - p["center"].get(str(i), 0)) / p["span"].get(str(i), 1)
            return centered if key in p["invert"] else -centered

        def stick(i, prefix):
            x, y = axis(prefix + "forward"), axis(prefix + "left")
            norm = hypot(x, y)
            dead = p["dead"][i]
            factor = (
                min(1.0, (norm - dead) / (1 - dead) * p["sensitivity"][i]) / norm
                if norm > dead
                else 0.0
            )
            return (x * factor, y * factor)

        values = {
            name: key
            in (self.held if name in ("brace", "climb", "yaw_left", "yaw_right") else self.edges)
            for name, key in p["buttons"].items()
        }
        self.edges.clear()
        yaw = int(values.pop("yaw_left")) - int(values.pop("yaw_right"))
        return Command(t, stick(0, ""), yaw, stick(1, "aim_"), **values)


class Gamepad:
    """One active device. SDL maps Xbox/PlayStation into standard axes/buttons."""

    def __init__(self):
        self.pad = self.handle = None
        self.message = "No controller"
        self.sdl = ct.CDLL(find_library("SDL2-2.0") or "libSDL2-2.0.so.0")
        for prefix in ("Joystick", "GameController"):
            getattr(self.sdl, "SDL_" + prefix + "Open").restype = ct.c_void_p
            getattr(self.sdl, "SDL_" + prefix + "NameForIndex").restype = ct.c_char_p
            getattr(self.sdl, "SDL_" + prefix + "Close").argtypes = [ct.c_void_p]
        if self.sdl.SDL_InitSubSystem(0x2000) != 0:
            raise OSError("SDL2 controller initialization failed")
        self.scan()

    def scan(self):
        s = self.sdl
        for index in range(s.SDL_NumJoysticks()):
            self.mapped = bool(s.SDL_IsGameController(index))
            self.prefix = "GameController" if self.mapped else "Joystick"
            self.handle = getattr(s, "SDL_" + self.prefix + "Open")(index)
            if self.handle:
                name = getattr(s, "SDL_" + self.prefix + "NameForIndex")(index) or b"Generic"
                self.id = s.SDL_JoystickGetDeviceInstanceID(index)
                self.pad = Device(name.decode(errors="replace") + ("" if self.mapped else " raw"))
                return

    def disconnect(self):
        if self.handle:
            self.pad.clear()
            getattr(self.sdl, "SDL_" + self.prefix + "Close")(self.handle)
            self.pad = self.handle = None

    def poll(self):
        event = ct.create_string_buffer(64)
        unplug = False
        while self.sdl.SDL_PollEvent(event):
            kind, _, id, index = struct.unpack_from("IIiB", event)
            if kind in (0x605, 0x653) and not self.handle:
                self.scan()
            if not self.handle or id != self.id:
                continue
            if kind in (0x606, 0x654):
                self.disconnect()
                unplug = True
            elif kind == (0x650 if self.mapped else 0x600):
                self.pad.axis(index, struct.unpack_from("h", event, 16)[0] / 32768)
            elif kind in ((0x651, 0x652) if self.mapped else (0x603, 0x604)):
                self.pad.button(index, kind in (0x651, 0x603))
        return unplug


def tester():
    import time

    reader = Gamepad()
    while True:
        reader.poll()
        pad = reader.pad
        print(
            (pad.name, pad.raw, pad.held, pad.read(time.monotonic())) if pad else reader.message,
            end="\r",
            flush=True,
        )
        time.sleep(0.02)


if __name__ == "__main__":
    tester()
