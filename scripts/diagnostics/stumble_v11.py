"""Hold recorded actions fixed and audit endpoint foot events on the original terrain mesh."""

import torch

from triview.sim.rewards.grounded_physics import stumble_score
from triview.training.reference_context import seed_fields
from triview.training.state import PhysicalState, select_lanes
from triview.training.v1_loss import at


def classification(truth, estimate):
    tp = int((truth & estimate).sum())

    def ratio(num, denom):
        return num / denom if denom else None

    return dict(
        false_positive_rate=ratio(int((~truth & estimate).sum()), int((~truth).sum())),
        precision=ratio(tp, int(estimate.sum())),
        recall=ratio(tp, int(truth.sum())),
    )


def event_metrics(truth, raw, score, use, scale):
    t, r, s = truth[use], raw[use], score[use]
    result = dict(feet=t.numel(), positive=int(t.sum()))
    if t.numel():
        # Avoid synchronizing the device for every threshold in the PR curve.
        t, r, s = t.cpu(), r.cpu(), s.cpu()
        result.update(
            raw=classification(t, r),
            gated=classification(t, s > 0.5),
            raw_bias=float(scale * (r.float() - t.float()).sum(-1).mean()),
            gated_bias=float(scale * (s - t.float()).sum(-1).mean()),
        )
        for i, foot in enumerate(("left", "right")):
            result[foot] = dict(
                positive=int(t[:, i].sum()),
                raw=classification(t[:, i], r[:, i]),
                gated=classification(t[:, i], s[:, i] > 0.5),
            )
        result["pr"] = {str(i / 20.0): classification(t, s > i / 20.0) for i in range(20)}
    return result


@torch.enable_grad()
def stumble_audit(model, task, batch, sources=None):
    detailed = sources is not None or model.config.action_value
    terrain = seed_fields(task.layout, batch.context)["terrain"]
    names = task.physics_rewards.terrain_names
    terrain_id = terrain[:, 0, 1:].argmax(-1)
    groups = {
        "sonic": batch.sonic_only,
        "train_flat": ~batch.sonic_only & (terrain_id == names.index("flat")),
    }
    for name in names:
        if "stair" in name or "grid" in name:
            groups[name] = terrain_id == names.index(name)
    scale = task.physics_rewards.terms[2].weight * task.physics_rewards.step_dt
    actions = batch.action[:, :8].detach().requires_grad_()
    mask = batch.mask()
    live = mask[:, 0]
    state, xi = at(batch.state, 0), batch.physics[:, 0]
    previous = task.layout.memory(batch.memory[:, 0])["previous_action"]
    report = {}
    for t, action in enumerate(actions.unbind(1)):
        details = [] if getattr(model.config, "contact_layout", None) else None
        options = {} if details is None else {"details": details}
        step = model.dynamics_step(state, previous, action, xi, task, **options)
        live = live & mask[:, t] & step.valid
        if t in (0, 7) or (detailed and t in (1, 3)):
            ratio, floor = task.physics_rewards.stumble_thresholds(terrain[:, t])
            feet = step.contact.index_select(1, model.feet)
            force = feet[..., 7:10]
            weight = feet[..., -1].sigmoid().detach()

            def event(f):
                return f[..., :2].norm(dim=-1) > (ratio * f[..., 2].abs()).clamp_min(floor)

            truth = event(batch.body_contact[:, t].index_select(1, model.feet)[..., 7:10])
            raw = event(force)
            row = report[f"h{t+1}"] = {}
            if detailed:
                bits = sources[:, t].index_select(1,model.feet)[..., -1] if sources is not None else None
                support = None if details is None else details[0].support.index_select(1, model.support_rows)
                row["forces"] = endpoint_metrics(model,task,batch,t,state,step,xi,live,force,weight,truth,raw,bits,support)

            def derivative(gate):
                cost = scale * stumble_score(force, ratio, floor, smooth=True, weight=gate)
                return torch.autograd.grad(torch.where(live, cost, 0.0).sum(), actions, retain_graph=True)[0]

            raw_norm = derivative(None).flatten(1).norm(dim=-1)
            grad = derivative(weight)
            norm = grad.flatten(1).norm(dim=-1)
            for group, lanes in groups.items():
                use = live & lanes
                stats = row[group] = event_metrics(truth, raw, weight * raw, use, scale)
                if stats["feet"]:
                    stats.update(
                        raw_action_grad_norm=float(raw_norm[use].mean()),
                        action_grad_norm=float(norm[use].mean()),
                    )
            if not t:
                # Match only the explicit smooth force proxy with a frozen gate.
                def scores(f, w):
                    xy = f[..., :2].norm(dim=-1)
                    proxy = ((xy - ratio * f[..., 2].abs()) / 5).sigmoid() * ((xy - floor) / 5).sigmoid()
                    return torch.stack(((weight * proxy).sum(-1), (w * event(f)).sum(-1)))

                eps = 0.001
                u = torch.ones_like(action)
                u[:, 1::2] = -1
                with torch.no_grad():

                    def branch(sign):
                        out = model.dynamics_step(state, previous, action + sign * eps * u, xi, task)
                        side = out.contact.index_select(1, model.feet)
                        return scores(side[..., 7:10], side[..., -1].sigmoid()), out.valid

                    a, av = branch(1)
                    b, bv = branch(-1)
                    keep = live & av & bv
                    if keep.any():
                        proxy_fd, hard_fd = (scale * (a - b) / (2 * eps))[:, keep]
                        ad = (grad[:, 0] * u).sum(-1)[keep]
                        row["derivative"] = dict(
                            samples=int(keep.sum()),
                            proxy_mae=float((ad - proxy_fd).abs().mean()),
                            recomputed_hard_mae=float((ad - hard_fd).abs().mean()),
                        )
        state = PhysicalState(*(select_lanes(live, x, old.detach()) for x, old in zip(step.state, state)))
        previous = action
    return report


@torch.no_grad()
def endpoint_metrics(model,task,batch,t,start,step,xi,live,force,weight,truth,raw,bits,support=None):
    from triview.rssm.contact_decoder import candidates,last_input
    cfg=model.config
    pose=last_input(start,step.state,cfg.physics_dt,cfg.substeps)
    if getattr(cfg, "contact_layout", None):
        geometry = model.dynamics.impulses.geometry
        (gap, _, _, _, valid), kind = geometry(task, pose, xi)
        width = kind.shape[1] * kind.shape[2]
        close = (valid[:, :width] & (gap[:, :width] < .002)).reshape_as(kind)
        def feet(x):
            out = x.new_zeros((len(x), len(cfg.regions)))
            return out.index_copy(1, geometry.regions, x).index_select(1, model.feet)
        both = feet((close & (kind == 0)).any(-1) & (close & (kind == 1)).any(-1))
        seen = valid[:, :width].reshape_as(kind).any(-1)
        no_candidate = ~feet(seen)
    else:
        allowed = (model.dynamics.impulses.allowed if cfg.action_value else
                   xi.new_tensor([[True,True],[True,False]],dtype=torch.bool))
        c=candidates(task,pose,xi,allowed)
        close=c.valid & (c.gap<.002)
        both=(close & (c.group==0)).any(2) & (close & (c.group==1)).any(2)
        no_candidate = ~c.valid.any(-1)
    predicted = task.mesh_frame(step.state,xi)
    measured = task.mesh_frame(at(batch.next_state,t),xi)
    pred, actual = predicted.frames, measured.frames
    label=batch.body_contact[:,t].index_select(1,model.feet)[...,7:10]
    xy=label[...,:2].norm(dim=-1)
    context = seed_fields(task.layout,batch.context)["terrain"][:,t]
    terrain = context[:,1:].argmax(-1)
    # The shared physics kernel uses only the load norm for slip. Yaw does not change it.
    def slip(frame, loads):
        zeros = loads.new_zeros(len(loads),1)
        return task.physics_rewards(frame.bodies,task.analytic.foot_indices,loads,
                                    zeros,zeros,context,smooth=False)[:,3]
    if support is None:
        slip_error = slip(predicted,force) - slip(measured,label)
    else:
        actual_slip = batch.reward_components[:, t, batch.reward_names.index("foot_slip")]
        slip_error = slip(predicted,support) - actual_slip
    groups=dict(all=torch.ones_like(truth),strong=xy>100,multiface=both,
                flat=(terrain==task.physics_rewards.terrain_names.index("flat"))[:,None],
                no_candidate=no_candidate)
    if support is not None and bits is not None:
        groups.update(external=bits != 0, uncovered=bits == 0)
    elif bits is not None:
        ground,robot=(bits&1)!=0,(bits&~1)!=0
        groups.update(terrain=ground & ~robot,self_contact=robot & ~ground,
                      mixed=ground & robot,uncovered=~(ground | robot))
    report={}
    for name,mask in groups.items():
        use=live[:,None]&mask.expand_as(truth)
        n=int(use.sum())
        if not n:
            continue
        y=truth[use]
        scores=(raw*weight)[use]
        positive=int(y.sum())
        threshold=scores>.5
        result=report[name]=dict(count=n,positive=positive,
            false_positive=int((threshold&~y).sum()),false_negative=int((~threshold&y).sum()),
            horizontal_mae_N=float((force[...,:2].norm(dim=-1)-xy).abs()[use].mean()),
            vertical_mae_N=float((force[...,2]-label[...,2]).abs()[use].mean()),
            foot_mm=float((pred.position-actual.position).norm(dim=-1)[use].mean()*1000),
            foot_speed_error=float((pred.linear_velocity-actual.linear_velocity).norm(dim=-1)[use].mean()),
            slip_reward_mae=float(slip_error[use.any(1)].abs().mean()),
            **classification(y,threshold))
        if positive:
            result["penalty_coverage"]=float(scores[y].mean())
            sorted_score,order=scores.sort(descending=True)
            ranked=y[order].float().cumsum(0)
            end=torch.cat((sorted_score[1:]!=sorted_score[:-1],torch.ones_like(y[:1])))
            hits=ranked[end]
            precision=hits/torch.arange(1,n+1,device=force.device)[end]
            result["ap"]=float((hits.diff(prepend=hits.new_zeros(1))*precision).sum()/positive)
    return report
