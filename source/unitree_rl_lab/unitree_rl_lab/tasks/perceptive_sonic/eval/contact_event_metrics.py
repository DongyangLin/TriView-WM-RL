"""Read-only sidecar contact audit, independent of rewards and foot positions."""
import json
from pathlib import Path
import numpy as np


def enable_eval_sidecar_if_available(env_cfg, *, disabled=False):
    """Restore eval-only labels stripped by DAgger, without enabling rewards.

    Respect explicit manifest selections and SMPL/opt-out. Libraries without
    labels retain the existing zero-coverage contract.
    """
    motion = getattr(getattr(env_cfg, "commands", None), "motion", None)
    if disabled or motion is None or getattr(motion, "reference_contact_events_manifest", None) is not None:
        return False
    library = getattr(motion, "motion_lib_cfg", None)
    roots = getattr(motion, "motion_file", None)
    if roots is None:
        roots = library.get("motion_file") if isinstance(library, dict) else getattr(library, "motion_file", None)
    roots = roots if isinstance(roots, (list, tuple)) else [roots]
    manifests = {Path(str(root)).expanduser().resolve() / "reference_contact_events_manifest_v1.json"
                 for root in roots if root is not None}
    existing = [p for p in manifests if p.is_file()]
    if len(existing) > 1:
        raise ValueError("Contact audit needs exactly one sidecar manifest")
    if not existing:
        return False
    motion.reference_contact_events_manifest = str(existing[0])
    return True


def _runs(mask):
    edges = np.diff(np.r_[False, mask, False].astype(np.int8))
    return list(zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1)))


def _debounce_contacts(raw, valid, steps):
    """Vectorized over environments and feet; accepts [T,2] or [T,N,2]."""
    contact, rises = np.zeros_like(raw), np.zeros_like(raw)
    state = np.zeros(raw.shape[1:], dtype=bool)
    streak = np.zeros(raw.shape[1:], dtype=np.int32)
    previous_valid = np.zeros(valid.shape[1:], dtype=bool)
    for t in range(len(raw)):
        continuous = (valid[t] & previous_valid)[..., None]
        state = np.where(continuous, state, raw[t])
        streak = np.where(continuous & (raw[t] != state), streak + 1, 0)
        switch = continuous & (streak >= steps)
        # Confirmation suppresses chatter, but event time remains the FIRST
        # sample of the confirmed run. Do not add artificial timing delay.
        onset = t - steps + 1
        if onset >= 0:
            rises[onset] |= switch & ~state
            for j in range(onset, t):
                contact[j] = np.where(switch, raw[t], contact[j])
        state = np.where(switch, raw[t], state)
        streak = np.where(switch, 0, streak)
        contact[t] = state & valid[t][..., None]
        previous_valid = valid[t]
    return contact, rises


def audit_contact_trace(reference, actual, valid, dt, *, early_tolerance_s=.1,
                        debounce_steps=2, _confirmed=None):
    """Audit one episode [T,2], L/R. Endpoints are half-open sample intervals.

    Contact edges require consecutive on/off samples; confirmed events are dated
    to the first qualifying sample. Initial contact is a state, never a touchdown. Timing
    matches the first same-foot onset within [ref start-.1s, ref end). Contact
    already present at reference start counts as covered, without inventing an
    onset timestamp. Complete islands alone contribute full-event miss/duration
    metrics; censored islands still expose observed repeated plants.
    """
    ref = np.asarray(reference, dtype=bool)
    raw = np.asarray(actual, dtype=bool)
    valid = np.asarray(valid, dtype=bool)
    if ref.shape != raw.shape or ref.ndim != 2 or ref.shape[1] != 2 or valid.shape != (len(ref),):
        raise ValueError("contact traces require [T,2] and valid [T]")
    if not np.isfinite(dt) or dt <= 0 or debounce_steps < 1 or early_tolerance_s < 0:
        raise ValueError("positive dt and debounce_steps required")
    # Invalid/reset samples break continuity and never create touchdown events.
    contact, rises = _debounce_contacts(raw, valid, debounce_steps) if _confirmed is None else _confirmed
    touchdowns = []
    for t, foot in zip(*np.nonzero(rises & valid[:, None])):
        allowed = bool(ref[t, foot])
        touchdowns.append(dict(time_s=float(t*dt), body="left" if foot == 0 else "right",
                               allowed=allowed, wrong_body=bool(not allowed and ref[t, 1-foot]),
                               no_body_allowed=bool(not ref[t].any())))
    islands = []
    lookback = int(round(early_tolerance_s/dt))
    for foot in range(2):
        used_onsets = set()
        for lo, hi in _runs(ref[:, foot] & valid):
            complete = bool(lo > 0 and hi < len(ref) and valid[lo-1] and valid[hi]
                            and not ref[lo-1, foot] and not ref[hi, foot])
            onsets = np.flatnonzero(rises[lo:hi, foot]) + lo
            present = bool(contact[lo, foot])
            carried = present and not bool(rises[lo, foot])
            # Initial/persistent stance does not become a fabricated late plant.
            early = [int(t) for t in np.flatnonzero(rises[max(0, lo-lookback):lo, foot])
                     + max(0, lo-lookback) if int(t) not in used_onsets and not ref[int(t), foot]
                     and valid[int(t):lo+1].all() and contact[int(t):lo+1, foot].all()]
            first = early[-1] if carried and early else (int(onsets[0]) if len(onsets) and not carried else None)
            if first is not None:
                used_onsets.add(first)
            extra = max(0, len(onsets) - (0 if carried else 1))
            supported = int(contact[lo:hi, foot].sum())
            longest = max((b-a for a,b in _runs(contact[lo:hi, foot])), default=0)
            breaks = int(np.sum(contact[lo:hi-1, foot] & ~contact[lo+1:hi, foot]))
            islands.append(dict(body="left" if foot == 0 else "right", start_s=float(lo*dt),
                end_s=float(hi*dt), complete=complete, contact_at_start=present,
                matched_touchdown_s=None if first is None else float(first*dt),
                missed=bool(not supported), timing_error_s=None if first is None else float((first-lo)*dt),
                extra_touchdowns=int(extra), interruptions=breaks,
                reference_duration_s=float((hi-lo)*dt), actual_contact_duration_s=float(supported*dt),
                coverage=float(supported/(hi-lo)), longest_continuous_contact_s=float(longest*dt)))
    return touchdowns, islands


class ContactEventAccumulator:
    def __init__(self, dt):
        self.dt = float(dt)
        if not np.isfinite(self.dt) or self.dt <= 0:
            raise ValueError("Contact audit dt must be finite and positive")
        self.frames = []
        self.available = False
        self._prepared = None
        self.protocol = dict(version="sidecar_contact_events_v1", dt_s=self.dt,
            bodies=["left_ankle_roll_link", "right_ankle_roll_link"], force_threshold_N=15.,
            reference_threshold=.5, debounce_on_steps=2, debounce_off_steps=2,
            early_tolerance_s=.1, minimum_coverage=.7,
            timing="first same-foot onset in [start-.1s,end); confirmed edges dated to first qualifying sample; initial contact has no onset",
            body_correctness="current sidecar allows touched body; double stance permits either foot",
            islands="full-event miss/duration on complete islands; observed fragmentation also includes censored islands as a lower bound",
            confidence="recorded labels unweighted; no confidence gating", spatial_offsets=False)

    def observe_environment(self, env, cmd, active):
        cache = getattr(cmd, "reference_contact_events", None)
        if cache is None or not hasattr(cache, "contact_mask"):
            if self.available:
                raise RuntimeError("Sidecar disappeared during contact audit")
            return
        sensor = env.scene.sensors["contact_forces"]
        ids, _ = sensor.find_bodies(self.protocol["bodies"], preserve_order=True)
        if len(ids) != 2:
            raise ValueError("Sidecar contact audit requires ordered L/R ankle bodies")
        import torch
        force = sensor.data.net_forces_w[:, ids]
        reference = cmd.reference_contact_mask()
        if reference.shape != force.shape[:2]:
            raise ValueError("Sidecar reference must be L/R [N,2]")
        finite = torch.isfinite(reference).all(-1) & torch.isfinite(force).all(-1).all(-1)
        if bool((active & ~finite).any()):
            raise ValueError("Nonfinite active contact audit input")
        self.frames.append(((reference > .5).detach().cpu().numpy(),
            (force.norm(dim=-1) > 15.).detach().cpu().numpy(),
            (active & finite).detach().cpu().numpy()))
        self.available = True
        self._prepared = None

    def row(self, i):
        if not self.available:
            return {"contact_event_protocol": "", "contact_touchdowns_json": "[]",
                    "contact_reference_islands_json": "[]", "contact_valid_frames": 0}
        if self._prepared is None:
            reference, actual, valid = (np.stack([f[k] for f in self.frames]) for k in range(3))
            contact, rises = _debounce_contacts(actual, valid, 2)
            self._prepared = reference, actual, valid, contact, rises
        reference, actual, valid, contact, rises = (x[:, i] for x in self._prepared)
        touchdowns, islands = audit_contact_trace(reference, actual, valid, self.dt,
                                                  _confirmed=(contact, rises))
        return {"contact_event_protocol": json.dumps(self.protocol, sort_keys=True),
                "contact_touchdowns_json": json.dumps(touchdowns),
                "contact_reference_islands_json": json.dumps(islands),
                "contact_valid_frames": int(valid.sum())}
