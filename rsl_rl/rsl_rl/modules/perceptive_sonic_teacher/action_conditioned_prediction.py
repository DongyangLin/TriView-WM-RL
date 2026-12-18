"""One training-only 1053→280 predictor and physical one-step delta labels."""
import torch
from torch import nn

RAW_START = 536
RAW_DIM = 16  # feet_world[6], pelvis_quat_wxyz[4], pelvis_v_world[3], omega_world[3]
PACKED_DIM = 571  # old path/state/masks + physical state/masks + identity


class ActionConditionedPredictor(nn.Module):
    def __init__(self, fused_dim, hidden_dims, activation):
        super().__init__()
        layers, dim = [], fused_dim + 29
        for width in hidden_dims:
            layers.extend([nn.Linear(dim, width), activation()])
            dim = width
        self.trunk = nn.Sequential(*layers)
        self.output = nn.Linear(dim, 280)

    def forward(self, fused, raw_command):
        if raw_command.shape != (fused.shape[0], 29):
            raise ValueError("Predictor requires the CURRENT 29-D raw composed action")
        action = raw_command.detach().clone()
        if not torch.isfinite(action).all():
            raise ValueError("Non-finite raw action condition")
        output = self.output(self.trunk(torch.cat((fused, action), -1)))
        # Named views of ONE output layer, not independently learned heads.
        return dict(zip(("path_height", "sole_height", "contact_logits", "height_scan",
                         "foot_displacement", "base_velocity_change"),
                        output.split((8, 2, 2, 256, 6, 6), dim=-1)))


def inverse_rotate(q, v):
    """Rotate world vectors into a frozen wxyz body frame (no env dependency)."""
    q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    xyz = -q[..., 1:]
    t = 2 * torch.cross(xyz, v, dim=-1)
    return v + q[..., :1]*t + torch.cross(xyz, t, dim=-1)


def physical_delta_targets(current, following, transition_valid):
    if current.shape != following.shape or current.shape[-1] != PACKED_DIM:
        raise ValueError("Action-conditioned dynamics requires 571-D physical-state labels")
    a = current.detach()[:, RAW_START:RAW_START+RAW_DIM]
    b = following.detach()[:, RAW_START:RAW_START+RAW_DIM]
    va = current.detach()[:, RAW_START+RAW_DIM:RAW_START+2*RAW_DIM] > .5
    vb = following.detach()[:, RAW_START+RAW_DIM:RAW_START+2*RAW_DIM] > .5
    va &= torch.isfinite(a)
    vb &= torch.isfinite(b)
    a, b = torch.where(va, a, 0.), torch.where(vb, b, 0.)
    q = a[:, 6:10]
    frame_valid = va[:, 6:10].all(-1) & (q.norm(dim=-1) > 1e-6)
    q = torch.where(frame_valid[:, None], q, q.new_tensor([1., 0., 0., 0.]))
    w, x, y, z = q.unbind(-1)
    yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    c, s = yaw.cos()[:, None], yaw.sin()[:, None]
    feet = (b[:, :6]-a[:, :6]).reshape(-1, 2, 3)
    foot_delta = torch.stack((c*feet[..., 0]+s*feet[..., 1],
                              -s*feet[..., 0]+c*feet[..., 1], feet[..., 2]), -1).flatten(1)
    # BOTH endpoint velocities use R_body,t: no spurious delta from changing frames.
    dv = inverse_rotate(q, b[:, 10:13]-a[:, 10:13])
    dw = inverse_rotate(q, b[:, 13:16]-a[:, 13:16])
    valid_frame = frame_valid & transition_valid.detach().reshape(-1).bool()
    foot_valid = (va[:, :6] & vb[:, :6]).reshape(-1, 2, 3).all(-1)
    foot_valid = (foot_valid & valid_frame[:, None]).repeat_interleave(3, -1)
    base_valid = torch.stack(((va[:, 10:13] & vb[:, 10:13]).all(-1),
                              (va[:, 13:16] & vb[:, 13:16]).all(-1)), -1)
    base_valid = (base_valid & valid_frame[:, None]).repeat_interleave(3, -1)
    base_delta = torch.cat((dv, dw), -1)
    return {"foot_displacement": (torch.where(foot_valid, foot_delta, 0.), foot_valid),
            "base_velocity_change": (torch.where(base_valid, base_delta, 0.), base_valid)}


def physical_delta_loss(predictions, current, following, valid, *, foot_scale=.02,
                        linear_velocity_scale=.1, angular_velocity_scale=.5):
    if min(foot_scale, linear_velocity_scale, angular_velocity_scale) <= 0:
        raise ValueError("Physical delta scales must be positive")
    targets = physical_delta_targets(current, following, valid)
    losses, stats = {}, {}
    for name, (target, mask) in targets.items():
        pred = predictions[name]
        if pred.shape != target.shape:
            raise ValueError(f"Wrong {name} shape")
        scale = target.new_tensor([foot_scale]*6 if name == "foot_displacement" else
                                  [linear_velocity_scale]*3+[angular_velocity_scale]*3)
        y = target / scale
        error = torch.where(mask, pred-y, 0.).square()
        denom = mask.sum().clamp_min(1)
        losses[name] = error.sum()/denom
        baseline = torch.where(mask, y, 0.).square()  # persistence -> zero DELTA
        with torch.no_grad():
            stats[f"next_{name}_valid_fraction"] = mask.float().mean()
            stats[f"next_{name}_persistence_mse"] = baseline.sum()/denom
            stats[f"next_{name}_mse_gain_vs_persistence"] = (baseline-error).sum()/denom
            sections = [("xy_m", [0, 1, 3, 4], .002), ("z_m", [2, 5], .002)] if name == "foot_displacement" else [
                ("linear_m_s", [0, 1, 2], .02), ("angular_rad_s", [3, 4, 5], .05)]
            for suffix, ids, threshold in sections:
                m = mask[:, ids]
                e = error[:, ids]*scale[ids].square()
                zero = target[:, ids].square()
                changed = m & (target[:, ids].abs() > threshold)
                key = f"next_{name}_{suffix}"
                for tag, values, selected in [("rmse", e, m), ("persistence_rmse", zero, m),
                                               ("changed_rmse", e, changed)]:
                    stats[f"{key}_{tag}"] = torch.where(selected, values, 0.).sum().div(selected.sum().clamp_min(1)).sqrt()
                stats[f"{key}_changed_fraction"] = changed.sum()/m.sum().clamp_min(1)
    return losses, stats
