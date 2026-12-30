import argparse
from .plant import episode
from .model import profile
import numpy as np


def view(p, key, i):
    print(
        key, i, "t command sw     Z   com  low       vz   tilt spin   wallN power depth(mm)  pitch knee"
    )
    t = 0
    for name, c, sim in episode(p, key, i):
        d, w, r = sim.d, sim.w, sim.trace
        if c.jump or t:
            t += 1
            print(
                f"{t*20:3d} {d.active:6s} "
                + "".join(str(int(x)) for x in d.samples["switches"]["value"])
                + f" {w.data.qpos[2]:.3f} {r[-1,5]:.3f} {r[-1,7]:6.3f} {w.data.qvel[2]:6.2f} {np.rad2deg(np.arccos(min(r[-1,9],1))):5.1f} {r[-1,4]:5.2f} {r[:,24:28].sum()/20:5.1f} {r[:,0].mean():6.1f} {r[:,1].max()*1000:4.1f}   {w.data.qpos[8::3].mean():.2f} {w.data.qpos[9::3].mean():.2f}"
            )
            if t >= 45:
                break


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("name")
    a.add_argument("key")
    a.add_argument("i", type=int, nargs="?", default=0)
    args = a.parse_args()
    view(profile(args.name), args.key, args.i)
