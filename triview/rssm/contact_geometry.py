"""Register Newton colliders once and query external surfaces for active regions."""

import torch
from torch import nn

from triview.training.kinematics import BodyState


def register_regions(table, active, body_names):
    names = table["regions"]
    if not active or len(set(active)) != len(active):
        raise ValueError("Expected distinct active contact regions")
    regions = tuple(names.index(name) for name in active)
    return dict(
        regions=regions,
        bodies=tuple(body_names.index(name) for name in active),
        shapes=[s for s in table["shapes"] if s[1] in regions],
        group_hash=table["hash"],
    )


class RegionGeometry(nn.Module):
    """Mesh witnesses for spheres and capsules at the last solver input."""

    def __init__(self, cfg):
        super().__init__()
        spec = cfg.contact_spec
        active = spec["regions"]
        shapes = [[s for s in spec["shapes"] if s[1] == link] for link in active]
        if not all(shapes):
            raise ValueError("Missing collision geometry for an active region")
        width = max(map(len, shapes))
        samples = torch.zeros(len(active), 3 * width, 3)
        radii = torch.zeros(len(active), 3 * width)
        for row, colliders in enumerate(shapes):
            for col, (_, _, radius, p, q) in enumerate(colliders):
                x, y = torch.tensor(p), torch.tensor(q)
                samples[row, 3 * col : 3 * col + 3] = torch.stack((x, (x + y) * 0.5, y))
                radii[row, 3 * col : 3 * col + 3] = radius

        def buffer(name, x):
            self.register_buffer(name, torch.as_tensor(x), persistent=False)

        buffer("regions", active)
        buffer("coverage", [i in active for i in range(len(cfg.regions))])
        buffer("bodies", spec["bodies"])
        buffer("samples", samples)
        buffer("radii", radii)
        buffer("terrain_valid", (radii[:, ::3] > 0).repeat_interleave(4, -1))
        buffer("group_ids", [2 * i + j for i in active for j in (0, 1)])
        buffer("strata", [0, 1] * len(active))

    def forward(self, task, state, xi):
        com = task.physics.com(xi)
        bodies = task.analytic.kinematics(state, com)
        p, rot, v, w = (x.index_select(1, self.bodies) for x in bodies)
        offset = (rot @ com.index_select(1, self.bodies).unsqueeze(-1)).squeeze(-1)
        frames = BodyState(p, rot, v - torch.cross(w, offset, dim=-1), w)
        ground = task.grounded_terrain.mesh.contacts(frames, self.samples, self.radii)
        valid = ground.valid & self.terrain_valid
        kind = (ground.normal[..., 2].abs() <= 0.35).long()
        values = (ground.gap, ground.normal, ground.point - p[:, :, None], ground.velocity, valid)
        return tuple(x.flatten(1, 2) for x in values), kind
