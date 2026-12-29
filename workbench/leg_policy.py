"""Shared drive actor. Only static design data and policy observations enter the network."""

import torch
from torch import nn

from .driver import COMMAND


def leg_layout(w):
    """Index each leg's own channels in the flat observation, in motor order."""
    n = len(w.axes)
    joints = [[j for j, leg in enumerate(w.leg_index) if leg == i] for i in range(len(w.feet))]
    width = max(map(len, joints))
    local = [[] for _ in joints]
    shared = []

    def joint_block(start):
        for row, indexes in zip(local, joints):
            row.extend(start + j for j in indexes)
            row.extend([-1] * (width - len(indexes)))

    pos = 0
    for channel in w.sensors.layout:
        name = channel["id"]
        size = len(channel["scale"])
        if name in ("encoders", "load"):
            joint_block(pos)
            if name == "encoders":
                joint_block(pos + n)
        elif name in ("switches", "force"):
            stride = size // len(joints)
            for i, row in enumerate(local):
                row.extend(range(pos + stride * i, pos + stride * (i + 1)))
        else:
            shared.extend(range(pos, pos + size))
        shared.extend([pos + size, pos + size + 1])  # age and validity
        pos += size + 2
    joint_block(pos)  # previous target
    joint_block(pos + n)  # directed strike mask
    command = pos + 2 * n
    shared.extend(range(command, command + len(COMMAND)))
    joint_block(command + len(COMMAND))  # previous action
    return dict(
        local=local,
        shared=shared,
        feet=w.feet[:, :2].tolist(),
        widths=list(map(len, joints)),
        command=command,
    )


class SharedLegActor(nn.Module):
    """Encode all legs with one MLP and share pooled support context before decoding."""

    def __init__(self, local, shared, feet, widths, command):
        super().__init__()
        self.command = command
        self.register_buffer("local", torch.tensor(local), persistent=False)
        self.register_buffer("shared", torch.tensor(shared), persistent=False)
        mask = torch.arange(max(widths))[None, :] < torch.tensor(widths)[:, None]
        self.register_buffer("mask", mask, persistent=False)
        xy = torch.tensor(feet, dtype=torch.float32)
        self.register_buffer("radial", nn.functional.normalize(xy, dim=1), persistent=False)
        self.register_buffer("radius", xy.norm(dim=1), persistent=False)
        size = len(local[0]) + len(shared) + max(widths) + 3
        self.encoder = nn.Sequential(nn.Linear(size, 48), nn.Tanh())
        self.decoder = nn.Sequential(
            nn.Linear(96, 48), nn.Tanh(), nn.Linear(48, max(widths)), nn.Tanh()
        )
        nn.init.orthogonal_(self.decoder[-2].weight, gain=0.01)
        nn.init.zeros_(self.decoder[-2].bias)

    def forward(self, obs):
        batch = len(obs)
        own = obs[:, self.local.clamp_min(0)].masked_fill(self.local < 0, 0)
        shared = obs[:, self.shared].unsqueeze(1).expand(-1, len(self.local), -1)
        # Continuous radial and tangential requests help opposite legs learn
        # from one another without assigning a phase or ordering the legs.
        move = obs[:, self.command : self.command + 2]
        radial = move @ self.radial.T
        tangent = move[:, 1:] * self.radial[:, 0] - move[:, :1] * self.radial[:, 1]
        turn = obs[:, self.command + 2 : self.command + 3] * self.radius
        intent = torch.stack((radial, tangent, turn), dim=-1)
        mask = self.mask.float().expand(batch, -1, -1)
        features = self.encoder(torch.cat((own, shared, intent, mask), dim=2))
        context = features.mean(dim=1, keepdim=True).expand_as(features)
        offsets = self.decoder(torch.cat((features, context), dim=2))
        return offsets[:, self.mask]
