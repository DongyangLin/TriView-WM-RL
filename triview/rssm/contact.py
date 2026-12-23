"""Newton substeps in world coordinates -> control-period targets in destination heading."""

import torch
from triview.training.rotations import yaw_mat


def contact_targets(substeps, rotation):
    # Fixed four equal 5 ms substeps. Newton already reports N and N m.
    total, moment, normal = substeps.split(3, -1)
    events = (total.norm(dim=-1) > 1.0).to(total)
    vectors = torch.stack((total.mean(-2), moment.mean(-2), normal[..., -1, :]), -2)
    local = vectors @ yaw_mat(rotation).unsqueeze(-3)
    peak = normal[..., -3:, :].norm(dim=-1).amax(-1, keepdim=True)
    return torch.cat((events.amax(-1, keepdim=True), local.flatten(-2), peak, events), -1)
