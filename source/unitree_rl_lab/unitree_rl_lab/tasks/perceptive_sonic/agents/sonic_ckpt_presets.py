"""Official frozen GEAR-SONIC checkpoint version presets.

Select with ``PERCEPTIVE_SONIC_CKPT_VERSION`` (env + agent import default) and/or
``agent.policy.sonic_ckpt_version`` (runner applies preset before building the
policy). Known versions:

* ``sonic_release`` — original ATM we have been training against (body-frame
  anchor ori; narrower ``g1_dyn``).
* ``sonic_v1_1`` — HF ``nvidia/GEAR-SONIC`` ``sonic_v1_1`` (heading-normalized
  anchor ori; wider ``g1_dyn`` / critic). Same public IO: token 64-d, action 29-d,
  G1 enc in 640, decoder in 994.

Bypass / residual nets in this repo consume ``a_SONIC`` (29), FSQ tokens (64),
proprio, and perception — not ``g1_dyn`` hidden widths — so their *shapes* stay
compatible across these versions. Weights are still prior-specific.
"""

from __future__ import annotations

import copy
import os
from pathlib import Path
from typing import Any, Mapping, MutableMapping

SONIC_CKPT_VERSIONS = ("sonic_release", "sonic_v1_1")
DEFAULT_SONIC_CKPT_VERSION = "sonic_release"

_OFFICIAL_ROOT = Path(
    os.path.expanduser("~/humanoid/GRAIL/imports/SONIC/models/gear_sonic_official")
)

# G1 motion-ref (F=10).
_G1_RELEASE_NAMES = [
    "command_multi_future_nonflat",
    "motion_anchor_ori_b_mf_nonflat",
]
_G1_V11_NAMES = [
    "command_multi_future_nonflat",
    "motion_anchor_ori_heading_mf_nonflat",
]

# SMPL human-encoder layout.
_SMPL_RELEASE_NAMES = [
    "smpl_joints_multi_future_local_nonflat",
    "smpl_root_ori_b_multi_future",
    "joint_pos_multi_future_wrist_for_smpl",
]
_SMPL_V11_NAMES = [
    "smpl_joints_multi_future_local_nonflat",
    "smpl_root_ori_heading_multi_future",
    "joint_pos_multi_future_wrist_for_smpl",
]

_COMMON_DIMS: dict[str, tuple[int, int]] = {
    "command_multi_future_nonflat": (10, 58),
    "motion_anchor_ori_b_mf_nonflat": (10, 6),
    "motion_anchor_ori_heading_mf_nonflat": (10, 6),
    "smpl_joints_multi_future_local_nonflat": (10, 72),
    "smpl_root_ori_b_multi_future": (10, 6),
    "smpl_root_ori_heading_multi_future": (10, 6),
    "joint_pos_multi_future_wrist_for_smpl": (10, 6),
    # Episode-level one-hot routing flag, repeated across the ten future
    # frames so Isaac Lab can concatenate it with non-flat motion terms.
    "encoder_index": (10, 2),
}

# g1_dyn MLP widths (action head last layer is always 29; built from output_dim).
_G1_DYN_HIDDEN_RELEASE = [2048, 2048, 1024, 1024, 512, 512]
_G1_DYN_HIDDEN_V11 = [4096, 4096, 2048, 2048, 1024, 1024, 512, 512]


class SonicCkptPreset:
    """Immutable preset for one official ATM release."""

    __slots__ = (
        "version",
        "checkpoint",
        "g1_motion_ref_names",
        "smpl_motion_ref_names",
        "g1_dyn_hidden_dims",
    )

    def __init__(
        self,
        version: str,
        checkpoint: str,
        g1_motion_ref_names: tuple[str, ...],
        smpl_motion_ref_names: tuple[str, ...],
        g1_dyn_hidden_dims: tuple[int, ...],
    ):
        self.version = version
        self.checkpoint = checkpoint
        self.g1_motion_ref_names = g1_motion_ref_names
        self.smpl_motion_ref_names = smpl_motion_ref_names
        self.g1_dyn_hidden_dims = g1_dyn_hidden_dims

    @property
    def motion_ref_dims(self) -> dict[str, tuple[int, int]]:
        """Union dims for dual g1+smpl construct (weight load)."""
        names = set(self.g1_motion_ref_names) | set(self.smpl_motion_ref_names)
        return {n: _COMMON_DIMS[n] for n in names}


def resolve_sonic_ckpt_version(explicit: str | None = None) -> str:
    """Return a normalized version id.

    Order: ``explicit`` → ``PERCEPTIVE_SONIC_CKPT_VERSION`` → ``sonic_release``.
    """
    raw = (explicit if explicit is not None else os.environ.get("PERCEPTIVE_SONIC_CKPT_VERSION", ""))
    raw = str(raw or "").strip().lower()
    if raw in ("", "default", "auto", "release"):
        return DEFAULT_SONIC_CKPT_VERSION
    aliases = {
        "v1": "sonic_v1_1",
        "v1_1": "sonic_v1_1",
        "v1.1": "sonic_v1_1",
        "sonic_v1.1": "sonic_v1_1",
        "sonic-v1-1": "sonic_v1_1",
        "sonic_v11": "sonic_v1_1",
    }
    raw = aliases.get(raw, raw)
    if raw not in SONIC_CKPT_VERSIONS:
        raise ValueError(
            f"Unknown SONIC ckpt version {raw!r}; expected one of {SONIC_CKPT_VERSIONS}"
        )
    return raw


def _official_checkpoint_roots() -> tuple[Path, ...]:
    gear_root = os.environ.get("GEAR_SONIC_ROOT")
    if gear_root:
        return (Path(gear_root).expanduser() / "models" / "gear_sonic_official", _OFFICIAL_ROOT)
    return (_OFFICIAL_ROOT,)


def official_sonic_checkpoint_path(version: str) -> str:
    version = resolve_sonic_ckpt_version(version)
    roots = _official_checkpoint_roots()
    for root in roots:
        path = root / version / "last.pt"
        if path.is_file():
            return str(path)
    return str(roots[0] / version / "last.pt")


def is_official_sonic_checkpoint_path(path: str | None) -> bool:
    if not path:
        return True
    candidate = Path(path).expanduser().resolve()
    if candidate.name != "last.pt":
        return False
    if any(candidate.is_relative_to(root.resolve()) for root in _official_checkpoint_roots()):
        return True
    # A saved run may refer to the official installation on its training host.
    return (
        not candidate.exists()
        and candidate.parent.parent.name == "gear_sonic_official"
        and candidate.parent.name in SONIC_CKPT_VERSIONS
    )


def _mlp_encoder_params(num_input_temporal_dims: int = 10) -> dict:
    return {
        "_target_": "rsl_rl.modules.sonic.base_module.BaseModule",
        "input_dim": None,
        "output_dim": None,
        "num_input_temporal_dims": num_input_temporal_dims,
        "num_output_temporal_dims": 2,
        "module_config_dict": {
            "layer_config": {
                "type": "MLP",
                "hidden_dims": [2048, 1024, 512, 512],
                "activation": "SiLU",
            }
        },
    }


def _build_module_cfg(
    *,
    g1_names: list[str],
    smpl_names: list[str],
    g1_dyn_hidden: list[int],
    motion_encoder_mode: str,
) -> dict:
    mode = (motion_encoder_mode or "g1").strip().lower()
    if mode in ("robot",):
        mode = "g1"
    if mode == "smpl":
        sample_probs = {"smpl": 1.0, "g1": 0.0}
    elif mode == "mixed":
        # Per-sample routing comes from tokenizer ``encoder_index``.  Both
        # encoders must remain active even though each sample uses only one.
        sample_probs = {"g1": 1.0, "smpl": 1.0}
    else:
        sample_probs = {"g1": 1.0, "smpl": 0.0}
    return {
        "num_future_frames": 10,
        "proprioception_features": ["actor_obs"],
        "encoder_sample_probs": sample_probs,
        "num_fsq_levels": 32,
        "fsq_level_list": 32,
        "max_num_tokens": 2,
        "quantizer": {"_target_": "vector_quantize_pytorch.FSQ"},
        "encoders": {
            "g1": {
                "inputs": list(g1_names),
                "params": _mlp_encoder_params(10),
            },
            "smpl": {
                "inputs": list(smpl_names),
                "params": _mlp_encoder_params(10),
            },
        },
        "decoders": {
            "g1_dyn": {
                "inputs": ["token_flattened", "proprioception"],
                "outputs": ["action"],
                "has_temporal_dim": False,
                "params": {
                    "_target_": "rsl_rl.modules.sonic.base_module.BaseModule",
                    "input_dim": None,
                    "output_dim": None,
                    "num_input_temporal_dims": None,
                    "num_output_temporal_dims": None,
                    "module_config_dict": {
                        "layer_config": {
                            "type": "MLP",
                            "hidden_dims": list(g1_dyn_hidden),
                            "activation": "SiLU",
                        }
                    },
                },
            },
            "g1_kin": {
                "inputs": ["token"],
                "outputs": list(g1_names),
                "has_temporal_dim": True,
                "params": {
                    "_target_": "rsl_rl.modules.sonic.base_module.BaseModule",
                    "input_dim": None,
                    "output_dim": None,
                    "num_input_temporal_dims": 2,
                    "num_output_temporal_dims": 10,
                    "module_config_dict": {
                        "layer_config": {
                            "type": "MLP",
                            "hidden_dims": [2048, 1024, 512, 512],
                            "activation": "SiLU",
                        }
                    },
                },
            },
        },
    }


def get_sonic_ckpt_preset(version: str | None = None) -> SonicCkptPreset:
    version = resolve_sonic_ckpt_version(version)
    if version == "sonic_v1_1":
        return SonicCkptPreset(
            version=version,
            checkpoint=official_sonic_checkpoint_path(version),
            g1_motion_ref_names=tuple(_G1_V11_NAMES),
            smpl_motion_ref_names=tuple(_SMPL_V11_NAMES),
            g1_dyn_hidden_dims=tuple(_G1_DYN_HIDDEN_V11),
        )
    return SonicCkptPreset(
        version=version,
        checkpoint=official_sonic_checkpoint_path(version),
        g1_motion_ref_names=tuple(_G1_RELEASE_NAMES),
        smpl_motion_ref_names=tuple(_SMPL_RELEASE_NAMES),
        g1_dyn_hidden_dims=tuple(_G1_DYN_HIDDEN_RELEASE),
    )


def build_sonic_module_cfg(
    version: str | None = None,
    *,
    motion_encoder_mode: str = "g1",
) -> dict:
    preset = get_sonic_ckpt_preset(version)
    return _build_module_cfg(
        g1_names=list(preset.g1_motion_ref_names),
        smpl_names=list(preset.smpl_motion_ref_names),
        g1_dyn_hidden=list(preset.g1_dyn_hidden_dims),
        motion_encoder_mode=motion_encoder_mode,
    )


def apply_sonic_ckpt_preset_to_policy_cfg(
    policy_cfg: MutableMapping[str, Any],
    *,
    motion_encoder_mode: str | None = None,
    force_checkpoint: bool = False,
) -> str:
    """Mutate ``policy_cfg`` with path / module_cfg / motion_ref for the version.

    Returns the resolved version string. Official checkpoint paths are replaced
    by the preset path; a custom non-official ``sonic_checkpoint`` is kept unless
    ``force_checkpoint`` is True.
    """
    version = resolve_sonic_ckpt_version(policy_cfg.get("sonic_ckpt_version"))
    preset = get_sonic_ckpt_preset(version)
    mode = motion_encoder_mode
    if mode is None:
        # Prefer existing encoder_sample_probs if present.
        # Checkpoint dumps pin g1 vs smpl here; do NOT let ACCAD's process-level
        # PERCEPTIVE_SONIC_MOTION_ENCODER=smpl (needed only for motion-lib loading)
        # rewrite a G1-trained Student's tokenizer layout to SMPL 84-D.
        existing = (policy_cfg.get("sonic_module_cfg") or {}).get("encoder_sample_probs") or {}
        g1_p = float(existing.get("g1", 0.0) or 0.0)
        smpl_p = float(existing.get("smpl", 0.0) or 0.0)
        if smpl_p > 0.0 and g1_p > 0.0:
            mode = "mixed"
        elif smpl_p > 0.0 and g1_p <= 0.0:
            mode = "smpl"
        elif g1_p > 0.0:
            mode = "g1"
        else:
            mode = os.environ.get("PERCEPTIVE_SONIC_MOTION_ENCODER", "auto")
            if mode in ("auto", "", "default"):
                mode = "smpl" if os.environ.get("PERCEPTIVE_SONIC_SMPL_MOTION_LIBS") else "g1"
            elif mode == "robot":
                mode = "g1"

    policy_cfg["sonic_ckpt_version"] = version
    ckpt = policy_cfg.get("sonic_checkpoint")
    if force_checkpoint or is_official_sonic_checkpoint_path(ckpt):
        policy_cfg["sonic_checkpoint"] = preset.checkpoint

    mode = str(mode).lower()
    dims = dict(preset.motion_ref_dims)
    if mode == "smpl":
        active_names = list(preset.smpl_motion_ref_names)
    elif mode == "mixed":
        # Routing one-hot lives in motion_ref alongside dual G1/SMPL features.
        active_names = list(preset.g1_motion_ref_names) + list(preset.smpl_motion_ref_names) + ["encoder_index"]
        dims["encoder_index"] = _COMMON_DIMS["encoder_index"]
    else:
        active_names = list(preset.g1_motion_ref_names)
    policy_cfg["motion_ref_names"] = active_names
    policy_cfg["motion_ref_dims"] = dims
    policy_cfg["sonic_module_cfg"] = build_sonic_module_cfg(version, motion_encoder_mode=str(mode))
    return version


def summarize_sonic_interface(version: str | None = None) -> Mapping[str, Any]:
    """Stable bypass-facing interface dims (independent of g1_dyn width)."""
    preset = get_sonic_ckpt_preset(version)
    return {
        "version": preset.version,
        "token_dim": 32,
        "max_num_tokens": 2,
        "latent_dim": 64,
        "action_dim": 29,
        "g1_encoder_in_dim": 640,  # 10*(58+6)
        "g1_dyn_in_dim": 994,  # 64 + proprio_flat
        "g1_dyn_hidden_dims": list(preset.g1_dyn_hidden_dims),
        "anchor_ori_feature": preset.g1_motion_ref_names[1],
    }
