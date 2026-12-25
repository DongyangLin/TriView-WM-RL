"""Compare live, unstratified final contacts and the frozen v1.13 stumble cohort."""

from pathlib import Path

import torch

from triview.sim.rewards.grounded_physics import stumble_score
from triview.training.reference_context import seed_fields
from triview.training.state import unflatten_state
from triview.training.trainer import frozen_parameters

FIELDS = ("state", "memory", "action", "physics", "context", "body_contact")
REFERENCE = Path(__file__).resolve().parents[2] / "logs/triview_v1.13_speed_final/rank_0/model_5999.pt"


def due(it):
    return it in (0, 33, 99) or (it + 1) % 500 == 0


def predict(model, task, rows, gradients=False):
    state = unflatten_state(rows["state"])
    previous = task.layout.memory(rows["memory"])["previous_action"]
    action = rows["action"].detach().requires_grad_(gradients)
    details = []
    step = model.dynamics_step(state, previous, action, rows["physics"], task, details=details)
    contact = step.contact.index_select(1, model.feet)
    force = contact[..., 7:10]
    truth = rows["body_contact"].index_select(1, model.feet)[..., 7:10]
    gate = contact[..., -1].sigmoid().detach()
    terrain = seed_fields(task.layout, rows["context"])["terrain"]
    ratio, floor = task.physics_rewards.stumble_thresholds(terrain)

    def event(x):
        return x[..., :2].norm(dim=-1) > (ratio * x[..., 2].abs()).clamp_min(floor)

    return step.valid, details[0], event(truth), event(force), gate, force, truth, action, ratio, floor


@torch.enable_grad()
def fixed(runner, path=REFERENCE):
    if not path.is_file():
        return {"available": 0}
    source = torch.load(path, weights_only=True, mmap=True, map_location="cpu")
    meta = source["metadata"]
    if meta["runner_version"] != 13 or meta["scene_fingerprint"] != runner.metadata["scene_fingerprint"]:
        return {"available": 0}
    data = source["replay"]["data"]
    uid = meta["layout"]["reward_names"].index("foot_stumble")
    ordinary = torch.arange(data["valid"].shape[1]) % 4 != 0
    index = (data["valid"] & ordinary & (data["reward_components"][..., uid] < 0)).nonzero(as_tuple=True)
    # Historical body forces cannot be unsummed. Retain only pure terrain feet.
    index = tuple(x[:768] for x in index)
    bits = data["contact_object_bits"][index][:, meta["dynamics_config"]["feet"], -1]
    external = (bits == 1).to(runner.device)
    rows = {k: data[k][index].to(runner.device) for k in FIELDS}
    model, task = runner.model, runner.task
    valid, detail, truth, hit, gate, force, _, action, ratio, floor = predict(model, task, rows, True)
    if int(truth.sum()) != 776:
        raise ValueError("Unexpected historical stumble cohort")
    side = detail.group_ids == (2 * model.feet[:, None] + 1)
    select = truth & external & valid[:, None]
    seen = select & (detail.visible[:, None] & side).any(-1)
    raw = (detail.raw.detach() @ side.float().T)[seen]
    impulse = detail.impulse @ side.float().T
    out = dict(
        available=1,
        positives=int((truth & external).sum()),
        excluded_mixed_or_internal=int((truth & ~external).sum()),
        visible=int(seen.sum()),
        invalid=int((~valid).sum()),
        hits=int((select & hit).sum()),
        gated_hits=int((select & hit & (gate > 0.5)).sum()),
    )
    if raw.numel():
        out.update(
            raw_median=float(raw.median()),
            raw_max=float(raw.max()),
            impulse_mean=float(impulse.detach()[seen].mean()),
        )
    scale = task.physics_rewards.terms[2].weight * task.physics_rewards.step_dt
    for name, target in (
        ("impulse", (impulse * select).sum(-1)),
        ("force_xy", (force[..., :2].norm(dim=-1) * select).sum(-1)),
        ("reward", scale * stumble_score(force, ratio, floor, smooth=True, weight=gate * external)),
    ):
        grad = torch.autograd.grad(target.sum(), action, retain_graph=True)[0].norm(dim=-1)
        grad = grad[select.any(1)]
        if not grad.numel():
            continue
        out[name + "_grad_mean"] = float(grad.mean())
        out[name + "_grad_below_1e_minus_8"] = int((grad < 1.0e-8).sum())
    return out


@torch.no_grad()
def natural(runner):
    replay = runner.replay
    data = replay.data
    totals = {}
    rows = (
        replay.ptr - replay.size + torch.arange(replay.size, device=data["valid"].device)
    ) % replay.config.steps
    for times in rows.split(max(1, 1024 // replay.config.num_envs)):

        def read(k):
            return data[k].index_select(0, times).flatten(0, 1).to(runner.device)

        live = read("valid")
        inputs = {k: read(k) for k in FIELDS}
        valid, detail, truth, hit, gate, force, measured, *_ = predict(runner.model, runner.task, inputs)
        target = read("last_group_impulse").index_select(-1, detail.group_ids)
        sonic = (
            torch.arange(len(live), device=live.device) % replay.config.num_envs % replay.config.sonic_stride
            == 0
        )
        for group, lanes in (("ordinary", ~sonic), ("sonic", sonic)):
            use = (live & valid & lanes)[:, None]
            loaded = use & (target > 0.0)
            side = loaded & (detail.strata == 1)
            effective = gate * hit
            detected = effective > 0.5
            row = dict(
                samples=use.sum(),
                invalid=(lanes & live & ~valid).sum(),
                positives=(use & truth).sum(),
                negatives=(use & ~truth).sum(),
                tp=(use & detected & truth).sum(),
                fp=(use & detected & ~truth).sum(),
                covered=torch.where(use & truth, effective, 0.0).sum(),
                vertical=torch.where(use, force[..., 2] - measured[..., 2], 0.0).sum(),
                missing=(loaded & ~detail.visible).sum(),
                loaded=loaded.sum(),
                side_loaded=side.sum(),
                side_missing=(side & ~detail.visible).sum(),
                side_error=torch.where(side, (detail.impulse - target).abs(), 0.0).sum(),
                groups=use.sum() * target.shape[1],
                error=torch.where(use, (detail.impulse - target).abs(), 0.0).sum(),
            )
            for name, value in row.items():
                key = (group, name)
                totals[key] = totals.get(key, 0) + value
    report = {}
    for group in ("ordinary", "sonic"):
        s = {k: float(v) for (g, k), v in totals.items() if g == group}
        report[group] = dict(
            s,
            recall=s["tp"] / max(1, s["positives"]),
            precision=s["tp"] / max(1, s["tp"] + s["fp"]),
            false_positive_rate=s["fp"] / max(1, s["negatives"]),
            penalty_coverage=s["covered"] / max(1, s["positives"]),
            vertical_bias_N=s["vertical"] / max(1, 2 * s["samples"]),
            missing_fraction=s["missing"] / max(1, s["loaded"]),
            side_missing_fraction=s["side_missing"] / max(1, s["side_loaded"]),
            loaded_side_mae_Ns=s["side_error"] / max(1, s["side_loaded"]),
            impulse_mae_Ns=s["error"] / max(1, s["groups"]),
        )
    return report


def audit(runner):
    from .audit_v1 import flatten

    with frozen_parameters(runner.model):
        results = dict(natural=natural(runner), fixed=fixed(runner))
    return dict(flatten(results, "audit/last_contact"))
