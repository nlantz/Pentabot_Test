"""A user-triggered launch, free flight and second-press push on top of Drive10."""

import numpy as np
from mobility.pilot import Puppet, settings
from mobility.maneuver import unit
from .model import physical, servo


class Powered(Puppet):
    def __init__(self, w, p):
        super().__init__(w, settings("drive10"))
        self.p = p
        for k, amount in p.get("stance", {}).items():
            self.gait.params[k] += amount
        if "stride_stance" in p:
            gait = self.gait.params["walk_params"]
            for k, amount in p["stride_stance"].items():
                gait[k] = gait.get(k, 0.0) + amount
        self.config = dict(self.config, slew=0.12)
        self.bus_cfg = w.bus.cfg
        self.maneuver = False
        self.power(1)
        self.high = p.get("high_default", False)

    def set_height(self, high):
        if not {"boost", "inverted_boost"} <= self.p.keys():
            raise ValueError("This profile has one jump height")
        self.high = bool(high)
        self.history.append(
            dict(t=self.last_time, skill="jump_height", status="high" if self.high else "quick")
        )

    def power(self, v, kp=35, kd=0.65):
        if not 1 <= v <= self.p["voltage"]:
            raise ValueError("outside configured drive voltage")
        for k, x in dict(servo(v), kp=kp, kv=kd).items():
            self.bus_cfg[k].fill(x)
        self.config["slew"] = 0.12 * v
        self.scale = v / self.p["voltage"]

    def request(self, cmd, sensors):
        # The stock dispatcher clears movement on the cancel edge.
        # Clear the independent high-speed request on that tick too.
        if cmd.cancel:
            from workbench.driver import Command

            self.input = Command(cmd.t)
        else:
            self.input = physical(cmd, 2)
        cmd = physical(cmd)
        if cmd.cancel or cmd.climb or cmd.brace:
            self.maneuver = False
        if not self.maneuver:
            sprint = (
                "running" in self.p and np.linalg.norm(self.gait.velocity[:2]) > 0.72 and any(cmd.move)
            )
            # An ongoing run can have a brief unsupported phase. Start the
            # requested extension on that edge, even in the swing phase.
            # It can propel the body only if the feet actually find support.
            prepare = (
                sprint
                and cmd.jump
                and not cmd.cancel
                and not cmd.brace
                and not cmd.climb
                and cmd.t - self.jumped >= self.config["launch_s"] + self.config["flight_s"]
                and not any(sensors.inspect()["switches"]["value"])
            )
            if prepare:
                from dataclasses import replace

                obs = super().request(replace(cmd, jump=False), sensors)
                self.active = "launch"
                self.jumped = cmd.t
                self.direction = cmd.move
                self.airborne = False
                self.pushed = -10.0
                self.history.append(dict(t=cmd.t, skill="launch", status="accepted"))
            else:
                obs = super().request(cmd, sensors)
            if self.active != "launch" or self.jumped != cmd.t:
                return obs
            self.sign = 1 if self.samples["imu"]["value"][2] <= 0 else -1
            self.inverted = self.sign < 0 and not getattr(self.gait, "stood_up", False)
            self.bearing = unit(cmd.move)
            self.motion = float(np.linalg.norm(self.gait.velocity[:2]))
            self.speed = float(np.linalg.norm(self.input.move))
            self.front = self.gait.radial @ self.bearing
            self.j = self.p.get("inverse", self.p["jump"]) if self.inverted else self.p["jump"]
            if (
                not any(self.bearing)
                and not self.inverted
                and np.linalg.norm(self.gait.velocity) > 0.07
            ):
                if self.p.get("turning") == "drive10":
                    return obs
                self.j = self.p.get("turning", self.j)
            if not any(self.bearing) and self.inverted and np.linalg.norm(self.gait.velocity) > 0.07:
                self.j = self.p.get("inverted_turning", self.j)
            if self.motion > 0.075 and any(self.bearing):
                self.j = self.p.get("inverted_mobile" if self.inverted else "mobile", self.j)
            elif any(self.bearing):
                self.j = self.p.get("inverted_aim" if self.inverted else "aim", self.j)
            if self.high and not any(self.bearing) and np.linalg.norm(self.gait.velocity) <= 0.07:
                self.j = self.p["inverted_boost" if self.inverted else "boost"]
            if sprint:
                self.j = self.p["running"]
                if "experts" in self.p:
                    from .experts import choose

                    self.j = choose(self, self.p["experts"])
            if "begin_options" in self.j:
                from .wallnet import apply

                self.j = apply(self, self.j["begin_options"])
            self.maneuver = True
            self.touched = False
            self.base = self.reference.copy()
            return obs

        self.samples = {
            k: v for k, v in sensors.inspect().items() if k in ("encoders", "imu", "switches")
        }
        contact = np.array(self.samples["switches"]["value"]) > 0.5
        self.support = bool(contact.any())
        self.move = np.asarray(cmd.move)
        self.yaw = cmd.yaw
        self.time = self.last_time = cmd.t
        self.reason = ""
        old = self.active
        age = cmd.t - self.jumped
        front_only = self.support and not np.any(contact & (self.front < 0.32))
        if age >= 0.04 + 0.02 * self.j.get("hold_steps", 0) - 1e-8 and (
            not self.support or (age >= self.j["release"] and front_only)
        ):
            self.airborne = True
        if self.airborne and self.support:
            self.touched = True
        landed = self.airborne and self.support and not front_only
        if cmd.jump:
            if (
                age >= 0.06 - 1e-8
                and any(self.bearing)
                and self.pushed < self.jumped
                and not landed
                and age < self.config["flight_s"]
            ):
                self.pushed = cmd.t
                if "apex_s" in self.j:
                    # Use a different push when still on the rising side
                    # of the arc. Blend only after the driver's second edge.
                    j = self.j
                    a = np.clip((j["apex_s"] - age) / 0.065, 0.0, 1.0)
                    self.j = {
                        **j,
                        **{
                            k[5:]: j[k[5:]] * (1 - a) + a * v
                            for k, v in j.items()
                            if k.startswith("rise_") and k != "apex_s"
                        },
                    }
                if "axial" in self.j:
                    # When the commanded bearing points nearly along
                    # a leg, a single tip needs to take most of the load.
                    alignment = np.clip((max(self.front) - 0.915) / 0.075, 0.0, 1.0)
                    self.j = {
                        **self.j,
                        **{
                            name[6:]: self.j[name[6:]] + alignment * value
                            for name, value in self.j.items()
                            if name.startswith("axial_")
                        },
                    }
                if "push_options" in self.j:
                    from .wallnet import apply

                    self.j = apply(self, self.j["push_options"])
                self.history.append(dict(t=cmd.t, skill="wall", status="accepted"))
            else:
                self.reason = "requires a fresh directed jump in flight"
                self.history.append(dict(t=cmd.t, skill="wall", status="rejected", reason=self.reason))
        expired = age >= self.config["launch_s"] + self.config["flight_s"]
        if landed or (expired and (self.support or not self.j.get("tuck_time"))):
            self.maneuver = False
            self.gait.velocity.fill(0)
            self.gait.prev = None
            if self.inverted and "inverted_turning" in self.p and hasattr(self.gait, "last_high"):
                del self.gait.last_high
            self.gait.bias = 0.0
            self.gait.phase = 0.0
            if "handover" in self.j:
                self.racing = False
                self.gait.velocity[:2] = self.j["handover"] * np.asarray(self.input.move)
                self.gait.phase = self.j["phase"] % 1.0
            self.active = "drive"
            self.history.append(dict(t=cmd.t, skill=old, status="returned", elapsed=age))
        elif self.airborne and cmd.t - self.pushed < self.config["push_s"] - 1e-8:
            self.active = "wall"
        elif self.airborne or age >= self.config["launch_s"] - 1e-8:
            self.active = "flight"
        else:
            self.active = "launch"
        if old != self.active:
            self.history.append(dict(t=cmd.t, skill=self.active, status="active", ended=old))
        return np.empty(0)

    def apply(self, outputs):
        self.path = None
        if "limiter" in self.p:
            from .load import measure

            self.strain = measure(self)
        if not self.maneuver:
            if (
                self.active == "drive"
                and "race" in self.p
                and np.linalg.norm(self.input.move) > self.p.get("race_above", 0.52)
            ):
                from .run import stride

                if (
                    self.samples["imu"]["value"][2] > 0
                    and "high_race" in self.p
                    and not getattr(self.gait, "stood_up", False)
                ):
                    return stride(self, self.p["high_race"])
                if "jog" in self.p and np.linalg.norm(self.input.move) <= self.p.get("jog_limit", 1.1):
                    if "brisk" in self.p:
                        from .march import blend

                        return stride(self, blend(self.p, np.linalg.norm(self.input.move)))
                    return stride(self, self.p["jog"])
                if "limiter" in self.p:
                    from .load import limited

                    return stride(self, limited(self, self.p["race"]))
                return stride(self, self.p["race"])
            self.racing = False
            self.power(1)
            if "incline" in self.p and self.active == "drive" and self.samples["imu"]["value"][2] > 0:
                from .inversion import prepare

                prepare(self, self.p["incline"])
            if "ground" in self.p and self.active == "drive" and self.samples["imu"]["value"][2] < 0:
                from .ground import support

                support(self, self.p["ground"])
            action = super().apply(outputs)
            if self.active == "drive" and "shorten" in self.p and self.samples["imu"]["value"][2] < 0:
                from .compact import shorten

                return shorten(self, action, self.p["shorten"])
            return action
        j = self.j
        self.power(j.get("voltage", self.p["voltage"]), j.get("kp", 80), j.get("kd", 0.75))
        if "wind" in j or "burst" in j:
            tick = round((self.time - self.jumped) / 0.02)
            load_ticks = j.get("hold_steps", 0)
            tick -= load_ticks
            if tick < 0:
                self.power(1.0)
            elif tick == 2 and "brake" in j and self.active == "launch":
                self.power(j["brake"], j["brake_kp"], j["brake_kd"])
            elif tick == 1 and "follow" in j and self.active == "launch":
                self.power(j["follow"], j["follow_kp"], j["follow_kd"])
            elif tick < j["prep"] and "soft" in j:
                self.power(j["soft"])
            elif self.active == "wall" and "engage" in j and self.time - self.pushed < 0.02 - 1e-8:
                self.power(j["entry_speed"], j["entry_kp"], j["entry_kd"])
            elif self.active == "wall" and "kick" in j:
                self.power(j["kick"], j.get("push_kp", j["stiff"]), j.get("push_kd", 0.65))
            elif self.active == "flight" and "return" in j:
                if "cushion" in j and self.pushed >= self.jumped:
                    self.power(j["damping_speed"], j["damping_kp"], j["damping_kd"])
                elif (
                    "settle" in j
                    and self.pushed < self.jumped
                    and self.time - self.jumped >= j["settle"]
                ):
                    self.power(j["open_speed"], j["open_kp"], 0.65)
                else:
                    self.power(j["return"], j["stiff"], 0.65)
        self.reaching = self.active == "flight" and not self.touched
        if (
            "sector" in j
            and self.active == "flight"
            and self.pushed >= self.jumped
            and not self.support
        ):
            self.reaching = True
        target = self.jump()
        desired = np.clip(target, *self.limits.T)
        self.previous = np.clip((desired - self.reference) / self.config["slew"], -1, 1)
        return self.previous.copy()

    def joint_change(self, action, driving):
        change = super().joint_change(action, driving)
        if self.path is not None:
            return self.path * self.scale
        if self.maneuver and self.active == "launch" and "burst" in self.j:
            k = round((self.time - self.jumped) / 0.02) - self.j["prep"] - self.j.get("hold_steps", 0)
            if k == 0 and "contact_ms" in self.j:
                from .pulse import pressure

                return pressure(self, action) * self.scale
            if k == 0 or ("coast" in self.j and k in (1, 2)):
                # A linear change in reference velocity. Integral and
                # configured peak slew remain bounded at every substep.
                slope = self.j.get(("slope", "rising", "coast")[k], 0.0)
                room = np.minimum(abs(action), 1.0 - abs(action))
                delta = np.clip(slope * action, -room, room)
                change = (action + np.linspace(-1.0, 1.0, 20)[:, None] * delta) / 20.0
        return change * self.scale

    def pose(self, xy, down):
        q = self.gait.ik(xy, down, self.sign)
        if self.inverted:
            q[1::3] += q[2::3]
            q[2::3] *= -1
        return q

    def jump(self):
        j = self.j
        tick = round((self.time - self.jumped) / 0.02)
        radial = self.gait.radial
        v = self.bearing
        amount = min(self.speed / 0.5, 1.0)
        if self.active != "launch" and "sector" in j:
            from .reach import extension

            return extension(self, j)
        if self.active == "launch" and "burst" in j:
            tick -= j.get("hold_steps", 0)
            if tick < 0:
                return self.base
            if tick < j["prep"]:
                base = self.pose(j["span"] * radial + v * amount * j.get("preload", 0), j["crouch"])
                self.load = self.base + (base - self.base) * min(1, (tick + 1) / j["prep"])
                return self.load
            if tick == j["prep"]:
                self.load = self.reference.copy()
            k = tick - j["prep"]
            # Extend from the current commanded stance. Match mirrored
            # knees even on the elbow-down inverted branch.
            start = self.load.reshape(5, 3)
            if "momentum" in j:
                from .running import extend

                return extend(self, j, start, k, amount)
            end = start.copy()
            a = min(1.0, k)
            pitch = j["burst"] + a * j["extra"]
            knee = j["unfold"] + a * j["finish"]
            end[:, 1] += self.sign * pitch if not self.inverted else knee - pitch
            end[:, 2] -= knee if self.inverted else self.sign * knee
            if k >= 2:
                target = self.pose(
                    j["end"] * radial - amount * v * j["sweep"],
                    j["depth"] + j["bias"] * amount * self.front,
                )
                if k == 2 and "coast" in j:
                    from .release import balance

                    return balance(self, target, j)
                return target
            angle = j.get("turn", 0.08)
            sweep = angle + float(a) * j.get("second", angle)
            end[:, 0] -= amount * sweep * (self.gait.tangent @ v)
            end[:, 1] += self.sign * amount * self.front * (j.get("trim", 0) + a * j.get("hip_feed", 0))
            end[:, 2] += amount * self.front * (j.get("toe", 0) + a * j.get("knee_feed", 0))
            return end.ravel()
        if self.active == "launch" and "wind" in j:
            # Blend the loading stroke with the current reference so the feet
            # continue carrying load during the transition out of a gait.
            base = self.pose(j["span"] * radial + v * amount * j.get("preload", 0), j["crouch"])
            delta = (
                self.pose(
                    j["end"] * radial - v * amount * j["sweep"],
                    j["depth"] + amount * j["bias"] * self.front,
                )
                - base
            )
            if tick < j["prep"]:
                return self.base + (base - self.base) * min(1, (tick + 1) / j["wind"])
            first = tick - j["prep"]
            if first < 2:
                return base + delta * np.tile([j["yawstep"], j["pitchstep"], j["kneestep"]], 5) * (
                    1 + first * j["ramp"]
                )
            return base + delta
        if self.active == "launch":
            prep = j["prep"]
            if tick < prep:
                return self.pose(j["span"] * radial + v * j.get("preload", 0) * amount, j["crouch"])
            return self.pose(
                j["end"] * radial - v * amount * j["sweep"],
                j["depth"] + amount * j["bias"] * self.front,
            )
        f = np.maximum(0.0, self.front)
        push = self.active == "wall"
        length = j["push"] if push else j["reach"] if self.pushed < self.jumped else 0.0
        xy = j["rest"] * radial + length * f[:, None] * v
        if "align" in j:
            xy += j["align"] * f[:, None] * (v - radial)
        if (
            self.active == "flight"
            and self.pushed < self.jumped
            and self.time - self.jumped < j.get("tuck_time", 0)
            and "fold" in j
        ):
            if "pinch" in j:
                from .scissor import tuck
            else:
                from .fold import tuck

            return tuck(self, j)
        if self.active == "flight" and self.time - self.jumped < j.get("tuck_time", 0):
            return self.pose(xy, j["tuck_depth"] - f * j["lift"])
        if "handover" in j and self.active == "flight" and self.pushed < self.jumped:
            imu = np.asarray(self.samples["imu"]["value"])
            age = self.time - self.jumped
            fade = np.clip((age - j["absorb"]) / 0.085, 0.0, 1.0)
            xy += fade * j["lead_foot"] * self.bearing
            z = j["catch"] - f * j["lift"] + j["shin"] * fade
            z += np.clip(
                j["roll"] * (xy @ imu[:2])
                + j["balance_rate"] * (xy[:, 1] * imu[3] - xy[:, 0] * imu[4]),
                -0.065,
                0.065,
            )
            return self.pose(xy, z)
        return self.pose(xy, j["catch"] - f * (j.get("high", j["lift"]) if push else j["lift"]))
