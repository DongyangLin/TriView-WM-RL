"""Foot-conditioned residual control and geometry-conditioned decoder fine-tuning."""

from __future__ import annotations
import copy
from collections.abc import Sequence
from typing import Any, Literal
import torch
import torch.nn as nn
from rsl_rl.modules.perceptive_sonic_teacher.adaptor import PerceptiveSonicTeacherIntentAdaptor
from rsl_rl.modules.perceptive_sonic_teacher.encoder import PerceptiveSonicTeacherSpatialEncoder
from rsl_rl.modules.perceptive_sonic_teacher.joint_residual import (
    G1_29DOF_JOINT_ORDER,
    resolve_delta_a_active_joints,
    scatter_delta_a,
)
from rsl_rl.modules.perceptive_sonic_teacher.residual import apply_latent_residual
from rsl_rl.modules.perceptive_sonic_teacher.sonic_backbone import FrozenSonicBackbone
from rsl_rl.modules.perceptive_sonic_teacher.terrain_film import ZeroInitTerrainFiLM
from rsl_rl.modules.perceptive_sonic_teacher.utils import (
    build_perceptive_env_config,
    build_perceptive_obs_cfg,
    prod_dims,
    reshape_proprio_sequence,
)
from rsl_rl.modules.sonic.utils import to_config
from rsl_rl.modules.sonic.utils import freeze_module

ResidualMode = Literal["delta_a", "absolute_a"]
ActorArchitecture = Literal["intent", "intent_decoder_footq_film"]


class PerceptiveSonicTeacherModule(nn.Module):
    """Frozen SONIC plus terrain residuals, or a terrain-conditioned trainable decoder."""

    def __init__(
        self,
        perceptive_obs_cfg,
        num_joint_actions: int,
        sonic_module_cfg=None,
        env_config=None,
        algo_config=None,
        obs_dim_dict=None,
        freeze_sonic: bool = True,
        residual_scale: float = 0.1,
        residual_mode: ResidualMode = "delta_a",
        architecture: ActorArchitecture = "intent",
        perceptive_dim: int | None = None,
        adaptor_hidden_dims: tuple[int, ...] = (256, 256),
        query_fusion_mode: str = "branch_mlp",
        query_hidden_dims: tuple[int, ...] | None = None,
        encoder_hidden_dims: tuple[int, ...] = (256, 256),
        token_grid: tuple[int, int] = (4, 4),
        cnn_strides: tuple[int, int] = (2, 2),
        attn_heads: int = 4,
        intent_use_terrain_tokens: bool = True,
        delta_a_joint_group: str | None = None,
        delta_a_active_joint_names: Sequence[str] | None = None,
        enable_event_gru: bool = False,
        contact_event_dim: int = 0,
        gru_hidden: int = 64,
        a_sonic_bypass_attn: bool = False,
        a_feat_dim: int = 64,
        residual_mean_init_std: float = 0.0,
        intent_latent_dim: int = 256,
        intent_hidden_dims: tuple[int, ...] | None = None,
        control_hidden_dims: tuple[int, ...] | None = None,
        enable_correction_decoder: bool = False,
        correction_decoder_hidden: int = 128,
        adaptor_embed_dim: int | None = None,
        cross_attn_query: str = "proprio_only",
        foot_terrain_fusion: str = "cross_attention",
        foot_terrain_mlp_hidden_dim: int = 128,
        trunk_input: str = "h_ctx_a_proprio",
        a_sonic_history_length: int = 1,
        enable_shared_fsq: bool = False,
        fsq_dim: int = 64,
        fsq_levels: int = 32,
        enable_prediction_decoder: bool = False,
        action_decoder_hidden_dims: tuple[int, ...] | None = (512,),
        prediction_decoder_hidden_dims: tuple[int, ...] | None = (512, 512),
        proprio_frame_dim: int = 93,
        foot_patch_dim: int = 72,
        enable_foot_patch_recon: bool = False,
        foot_patch_recon_hidden_dim: int = 128,
        foot_recon_target: str = "patch",
        enable_proprio_velocity_prediction: bool = False,
        enable_action_conditioned_prediction: bool = False,
        wm_feedback_dim: int = 0,
        **kwargs,
    ):
        super().__init__()
        del kwargs
        self.perceptive_obs_cfg = to_config(perceptive_obs_cfg)
        self.residual_scale = float(residual_scale)
        self.num_joint_actions = int(num_joint_actions)
        mode = str(residual_mode).strip().lower()
        if mode not in ("delta_a", "absolute_a"):
            raise ValueError(
                f"residual_mode must be 'delta_h', 'delta_a', or 'absolute_a', got {residual_mode!r}"
            )
        self.residual_mode: ResidualMode = mode
        arch = str(architecture).strip().lower()
        allowed_arch = ("intent", "intent_decoder_footq_film")
        if arch not in allowed_arch:
            raise ValueError(f"architecture must be one of {allowed_arch}, got {architecture!r}")
        self.architecture: ActorArchitecture = arch
        self.intent_use_terrain_tokens = bool(intent_use_terrain_tokens)
        self.train_sonic_decoder = self.architecture == "intent_decoder_footq_film"
        if self.train_sonic_decoder and self.residual_mode != "absolute_a":
            raise ValueError("decoder finetuning requires residual_mode='absolute_a'.")
        if self.residual_mode == "absolute_a" and (not self.train_sonic_decoder):
            raise ValueError("residual_mode='absolute_a' requires a decoder-finetune architecture.")
        if perceptive_dim is None:
            default_perc = 64
            perceptive_dim = int(self.perceptive_obs_cfg.get("perceptive_dim", default_perc))
        self.perceptive_dim = perceptive_dim
        env_config = to_config(
            env_config
            or build_perceptive_env_config(self.perceptive_obs_cfg, self.num_joint_actions)
        )
        if obs_dim_dict is None:
            sonic_actor_obs_dim = int(self.perceptive_obs_cfg.sequence_length) * int(
                self.perceptive_obs_cfg.actor_obs_dim
            )
            obs_dim_dict = {"actor_obs": sonic_actor_obs_dim}
            for name in self.perceptive_obs_cfg.motion_ref_names:
                obs_dim_dict[name] = prod_dims(self.perceptive_obs_cfg.motion_ref_dims[name])
        sonic_module_cfg = to_config(sonic_module_cfg or {})
        sonic_module_cfg.setdefault("body_action_dim", self.num_joint_actions)
        sonic_module_cfg.setdefault("meta_action_dim", self.num_joint_actions)
        terrain_ctx_dim = int(adaptor_embed_dim) if adaptor_embed_dim is not None else 256
        if self.train_sonic_decoder:
            if self.architecture == "intent_decoder_footq_film":
                if cross_attn_query != "foot_xy_dual":
                    raise ValueError("intent_decoder_footq_film requires the original dual FootQ")
                sonic_module_cfg = copy.deepcopy(dict(sonic_module_cfg))
            else:
                sonic_module_cfg = copy.deepcopy(dict(sonic_module_cfg))
                sonic_module_cfg["extra_feature_dims"] = {"terrain_ctx": terrain_ctx_dim}
                g1_dyn = sonic_module_cfg.setdefault("decoders", {}).setdefault("g1_dyn", {})
                inputs = list(g1_dyn.get("inputs") or ["token_flattened", "proprioception"])
                if "terrain_ctx" not in inputs:
                    inputs.append("terrain_ctx")
                g1_dyn["inputs"] = inputs
            self.sonic = FrozenSonicBackbone(
                env_config=env_config,
                algo_config=algo_config or {},
                obs_dim_dict=obs_dim_dict,
                sonic_module_cfg=sonic_module_cfg,
                freeze=False,
                freeze_encoders_fsq=True,
            )
            self.sonic.freeze_non_decoder(trainable_decoder="g1_dyn")
            self.terrain_ctx_dim = int(self.sonic.terrain_ctx_dim or terrain_ctx_dim)
            if self.architecture in ("intent_decoder_footq", "intent_decoder_footq_film"):
                self.reference_sonic = copy.deepcopy(self.sonic)
                freeze_module(self.reference_sonic.sonic)
                self.reference_sonic._freeze_sonic = True
                self.reference_sonic._freeze_encoders_fsq = False
                self.reference_sonic.eval()
            else:
                self.reference_sonic = None
        else:
            self.sonic = FrozenSonicBackbone(
                env_config=env_config,
                algo_config=algo_config or {},
                obs_dim_dict=obs_dim_dict,
                sonic_module_cfg=sonic_module_cfg,
                freeze=freeze_sonic,
            )
            self.terrain_ctx_dim = 0
            self.reference_sonic = None
        del encoder_hidden_dims
        encoder_kwargs = dict(
            height_map_shape=self.perceptive_obs_cfg.height_map_shape,
            perceptive_dim=self.perceptive_dim,
            sequence_center_index=self.perceptive_obs_cfg.get(
                "height_map_center_index", self.perceptive_obs_cfg.sequence_center_index
            ),
        )
        self.perceptive_encoder = PerceptiveSonicTeacherSpatialEncoder(
            token_grid=tuple((int(v) for v in token_grid)),
            cnn_strides=tuple((int(v) for v in cnn_strides)),
            **encoder_kwargs,
        )
        self.latent_dim = int(self.sonic.latent_dim)
        if self.residual_mode == "delta_a":
            active_idx, active_names = resolve_delta_a_active_joints(
                joint_order=G1_29DOF_JOINT_ORDER,
                joint_group=delta_a_joint_group,
                active_joint_names=delta_a_active_joint_names,
                num_joint_actions=self.num_joint_actions,
            )
        else:
            active_idx = list(range(self.num_joint_actions))
            active_names = list(G1_29DOF_JOINT_ORDER[: self.num_joint_actions])
        self.delta_a_joint_group = (
            None if self.residual_mode != "delta_a" else delta_a_joint_group or "all"
        )
        self.delta_a_active_joint_names = tuple(active_names)
        self.register_buffer(
            "delta_a_active_indices", torch.tensor(active_idx, dtype=torch.long), persistent=False
        )
        if self.residual_mode == "absolute_a":
            residual_out_dim = self.num_joint_actions
        elif self.residual_mode == "delta_a":
            residual_out_dim = len(active_idx)
        else:
            residual_out_dim = self.latent_dim
        intent_out = residual_out_dim
        adaptor_cls = PerceptiveSonicTeacherIntentAdaptor
        adaptor_kwargs: dict[str, Any] = dict(
            joint_dim=self.num_joint_actions,
            latent_dim=self.latent_dim,
            proprio_seq_dim=self.perceptive_obs_cfg.proprio_seq_dim,
            sequence_length=self.perceptive_obs_cfg.sequence_length,
            token_dim=self.perceptive_dim,
            motion_ref_dim=int(self.perceptive_obs_cfg.get("adaptor_motion_ref_dim", 0)),
            control_intent_dim=int(self.perceptive_obs_cfg.get("control_intent_dim", 0)),
            hidden_dims=adaptor_hidden_dims,
            num_heads=int(attn_heads),
            out_dim=intent_out,
            enable_event_gru=bool(enable_event_gru),
            contact_event_dim=int(
                contact_event_dim or self.perceptive_obs_cfg.get("contact_event_dim", 0)
            ),
            gru_hidden=int(gru_hidden),
            residual_mean_init_std=float(residual_mean_init_std),
        )
        adaptor_kwargs.update(
            wm_feedback_dim=int(wm_feedback_dim),
            foothold_intent_dim=int(self.perceptive_obs_cfg.get("foothold_intent_dim", 0)),
            foot_scan_dim=int(self.perceptive_obs_cfg.get("foot_scan_dim", 0)),
            foot_xy_dim=int(self.perceptive_obs_cfg.get("foot_xy_dim", 0)),
            query_fusion_mode=query_fusion_mode,
            query_hidden_dims=query_hidden_dims,
            a_sonic_bypass_attn=bool(a_sonic_bypass_attn),
            a_feat_dim=int(a_feat_dim),
            cross_attn_query=str(cross_attn_query),
            foot_terrain_fusion=foot_terrain_fusion,
            foot_terrain_mlp_hidden_dim=int(foot_terrain_mlp_hidden_dim),
            terrain_num_tokens=int(token_grid[0]) * int(token_grid[1]),
            trunk_input=str(trunk_input),
            a_sonic_history_length=int(a_sonic_history_length),
            enable_shared_fsq=bool(enable_shared_fsq),
            fsq_dim=int(fsq_dim),
            fsq_levels=int(fsq_levels),
            enable_prediction_decoder=bool(enable_prediction_decoder),
            action_decoder_hidden_dims=action_decoder_hidden_dims,
            prediction_decoder_hidden_dims=prediction_decoder_hidden_dims,
            proprio_frame_dim=int(
                proprio_frame_dim or self.perceptive_obs_cfg.get("proprio_seq_dim", 93)
            ),
            proprio_term_dims=tuple(
                (
                    int(d)
                    for d in self.perceptive_obs_cfg.get("proprio_term_dims", (3, 29, 29, 29, 3))
                )
            ),
            foot_patch_dim=int(
                foot_patch_dim or self.perceptive_obs_cfg.get("foot_scan_dim", 72) or 72
            ),
            enable_foot_patch_recon=bool(enable_foot_patch_recon),
            foot_patch_recon_hidden_dim=int(foot_patch_recon_hidden_dim),
            foot_recon_target=str(foot_recon_target),
            enable_proprio_velocity_prediction=bool(enable_proprio_velocity_prediction),
            enable_action_conditioned_prediction=bool(enable_action_conditioned_prediction),
        )
        if adaptor_embed_dim is not None:
            adaptor_kwargs["embed_dim"] = int(adaptor_embed_dim)
        self.adaptor = adaptor_cls(**adaptor_kwargs)
        self.policy_action_dim = int(intent_out)
        self.terrain_film_adapter: ZeroInitTerrainFiLM | None = None
        self._terrain_film_context: torch.Tensor | None = None
        if self.architecture == "intent_decoder_footq_film":
            g1_layers = self.sonic.sonic.decoders["g1_dyn"].module
            if (
                not isinstance(g1_layers, nn.Sequential)
                or len(g1_layers) < 3
                or (not isinstance(g1_layers[-1], nn.Linear))
                or (not isinstance(g1_layers[-2], nn.SiLU))
            ):
                raise RuntimeError("FiLM requires the official g1_dyn MLP ending in SiLU→Linear")
            self.terrain_film_adapter = ZeroInitTerrainFiLM(
                context_dim=self.terrain_ctx_dim, hidden_dim=g1_layers[-1].in_features
            )
            self._terrain_film_hook = g1_layers[-2].register_forward_hook(
                self._apply_terrain_film_hook
            )
        self.a_sonic_history_length = max(
            int(getattr(self.adaptor, "a_sonic_history_length", a_sonic_history_length)), 1
        )
        self._a_sonic_hist: torch.Tensor | None = None
        self._last_forward_output: dict[str, Any] | None = None

    def _apply_terrain_film_hook(self, _module, _inputs, hidden: torch.Tensor) -> torch.Tensor:
        context = self._terrain_film_context
        if context is None:
            return hidden
        assert self.terrain_film_adapter is not None
        return self.terrain_film_adapter(hidden, context)

    def reset_a_sonic_history(self, dones=None) -> None:
        """Clear rolling ``a_SONIC`` history on episode ends (or all envs)."""
        if self._a_sonic_hist is None or self.a_sonic_history_length <= 1:
            return
        if dones is None:
            self._a_sonic_hist.zero_()
            return
        done = dones.to(device=self._a_sonic_hist.device, dtype=torch.bool).reshape(-1)
        if done.numel() != self._a_sonic_hist.shape[0]:
            return
        self._a_sonic_hist[done] = 0.0

    def _prepare_a_sonic_for_adaptor(
        self,
        a_sonic: torch.Tensor,
        *,
        a_sonic_hist: torch.Tensor | None = None,
        update_buffer: bool = True,
    ) -> torch.Tensor:
        """Return flat adaptor input: current ``a_SONIC`` or ``T×joint`` history.

        When ``a_sonic_hist`` is provided (PPO update replay), it is used as-is and
        the live buffer is not mutated. Otherwise the live buffer is rolled.
        """
        a_cur = a_sonic.reshape(a_sonic.shape[0], -1)
        hist_len = int(self.a_sonic_history_length)
        if hist_len <= 1:
            return a_cur
        expected = hist_len * int(self.num_joint_actions)
        if a_sonic_hist is not None:
            flat = a_sonic_hist.reshape(a_sonic_hist.shape[0], -1)
            if flat.shape[-1] != expected:
                raise ValueError(f"a_sonic_hist dim {flat.shape[-1]} != expected {expected}.")
            return flat
        if not update_buffer:
            if self._a_sonic_hist is None:
                return a_cur.repeat(1, hist_len)
            return self._a_sonic_hist.reshape(a_cur.shape[0], -1)
        if (
            self._a_sonic_hist is None
            or self._a_sonic_hist.shape[0] != a_cur.shape[0]
            or self._a_sonic_hist.shape[-1] != a_cur.shape[-1]
            or (self._a_sonic_hist.shape[1] != hist_len)
        ):
            self._a_sonic_hist = a_cur.unsqueeze(1).expand(-1, hist_len, -1).clone()
        else:
            self._a_sonic_hist = torch.cat((self._a_sonic_hist[:, 1:], a_cur.unsqueeze(1)), dim=1)
        return self._a_sonic_hist.reshape(a_cur.shape[0], -1)

    def expand_delta_a(self, residual_flat: torch.Tensor) -> torch.Tensor:
        """Scatter PPO ``Δa`` into full joint space (locked dims = 0)."""
        delta_active = residual_flat.reshape(residual_flat.shape[0], -1)
        if delta_active.shape[-1] == self.num_joint_actions:
            return delta_active
        return scatter_delta_a(delta_active, self.delta_a_active_indices, self.num_joint_actions)

    @property
    def sequence_center_index(self) -> int:
        return int(self.perceptive_obs_cfg.sequence_center_index)

    def _proprio_sequence(self, proprio_seq: torch.Tensor) -> torch.Tensor:
        """Frame-major proprio history ``(B, T, D)`` for the Intent Adaptor."""
        term_dims = self.perceptive_obs_cfg.get("proprio_term_dims")
        return reshape_proprio_sequence(
            proprio_seq,
            sequence_length=int(self.perceptive_obs_cfg.sequence_length),
            proprio_dim=int(self.perceptive_obs_cfg.proprio_seq_dim),
            term_dims=term_dims,
        )

    def _encode_h_ref(self, input_data: dict[str, torch.Tensor]) -> torch.Tensor:
        h_ref = self.sonic.encode_pre_quant(input_data)
        if h_ref.shape[1] > 1:
            center = self.sequence_center_index
            return h_ref[:, center : center + 1]
        return h_ref

    def _decode_baseline(
        self, h_ref: torch.Tensor, input_data: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Frozen ``a_SONIC = G(FSQ(h_ref))`` and quantized token."""
        z_ref = self.sonic.quantize(h_ref)
        a_sonic = self.sonic.decode(
            z_ref, input_data, sequence_center_index=self.sequence_center_index
        )
        return (a_sonic, z_ref)

    def forward(self, input_data: dict[str, torch.Tensor], return_dict: bool = True, **kwargs):
        """Return PPO action mean = residual (``Δh``/``Δa``) or absolute joints."""
        a_sonic_hist_kw = kwargs.pop("a_sonic_hist", None)
        update_a_hist = bool(kwargs.pop("update_a_sonic_hist", a_sonic_hist_kw is None))
        with torch.no_grad():
            h_ref_step = self._encode_h_ref(input_data)
        if self.architecture == "intent_decoder_footq_film":
            assert self.reference_sonic is not None
            terrain_tokens = self.perceptive_encoder(input_data["height_map"])
            with torch.no_grad():
                z_ref = self.reference_sonic.quantize(h_ref_step)
                a_sonic = self.reference_sonic.decode(
                    z_ref, input_data, sequence_center_index=self.sequence_center_index
                )
            a_sonic_hist = self._prepare_a_sonic_for_adaptor(
                a_sonic, a_sonic_hist=a_sonic_hist_kw, update_buffer=update_a_hist
            )
            c_t = self.adaptor._foot_xy_dual_context(
                terrain_tokens, input_data.get("foot_xy_scanner"), a_sonic.shape[0]
            )
            if c_t.shape[-1] != self.terrain_ctx_dim:
                raise RuntimeError(
                    f"FootQ context {c_t.shape[-1]} != FiLM input {self.terrain_ctx_dim}"
                )
            if self._terrain_film_context is not None:
                raise RuntimeError("Nested terrain FiLM decoder call")
            self._terrain_film_context = c_t
            try:
                action_flat = self.sonic.decode(
                    z_ref, input_data, sequence_center_index=self.sequence_center_index
                ).reshape(a_sonic.shape[0], -1)
            finally:
                self._terrain_film_context = None
            delta = action_flat - a_sonic.detach()
            output = {
                "action_mean": action_flat,
                "delta_a": delta,
                "delta_h": delta,
                "delta_h_flat": delta,
                "a_sonic": a_sonic.detach(),
                "a_sonic_hist": a_sonic_hist.detach(),
                "h_ref": h_ref_step,
                "z_p": terrain_tokens.mean(dim=1),
                "terrain_tokens": terrain_tokens,
                "c_terrain": c_t,
                "ctx": c_t,
                "query": self.adaptor.last_query,
                "attn_weights": self.adaptor.last_attn_weights,
                "z_adapt": z_ref,
                "z_ref": z_ref,
                "input_data": input_data,
                "residual_mode": self.residual_mode,
                "architecture": self.architecture,
            }
            self._last_forward_output = output
            return output if return_dict else action_flat
        if self.intent_use_terrain_tokens:
            terrain_tokens = self.perceptive_encoder(input_data["height_map"])
        else:
            batch = input_data["height_map"].shape[0]
            terrain_tokens = input_data["height_map"].new_zeros(
                batch, int(self.perceptive_encoder.num_tokens), int(self.perceptive_dim)
            )
        z_p = terrain_tokens.mean(dim=1)
        proprio_hist = self._proprio_sequence(input_data["proprio_seq"])
        with torch.no_grad():
            a_sonic, z_ref = self._decode_baseline(h_ref_step, input_data)
        a_sonic_for_adaptor = self._prepare_a_sonic_for_adaptor(
            a_sonic, a_sonic_hist=a_sonic_hist_kw, update_buffer=update_a_hist
        )
        residual = self.adaptor(
            a_sonic_for_adaptor,
            h_ref_step,
            terrain_tokens,
            proprio_hist,
            foothold_intent=input_data.get("foothold_intent"),
            foot_scans=input_data.get("foot_scans"),
            foot_xy_scanner=input_data.get("foot_xy_scanner"),
            motion_ref=input_data.get("tokenizer"),
            control_intent=input_data.get("control_intent"),
            contact_event=input_data.get("contact_event"),
            masks=kwargs.get("masks"),
            hidden_states=kwargs.get("hidden_states"),
            time_batch=kwargs.get("time_batch"),
            wm_feedback=kwargs.get("wm_feedback"),
        )
        if residual.ndim == 3:
            residual_flat = residual
        else:
            residual_flat = residual.reshape(residual.shape[0], -1)
        adaptor_ctx = getattr(self.adaptor, "last_ctx", None)
        output = {
            "action_mean": residual_flat,
            "delta_a": residual_flat,
            "delta_h": residual_flat,
            "delta_h_flat": residual_flat,
            "a_sonic": a_sonic,
            "a_sonic_hist": a_sonic_for_adaptor.detach(),
            "h_ref": h_ref_step,
            "z_p": z_p,
            "terrain_tokens": terrain_tokens,
            "z_adapt": z_ref,
            "z_ref": z_ref,
            "input_data": input_data,
            "residual_mode": self.residual_mode,
            "architecture": self.architecture,
        }
        pre_trunk = getattr(self.adaptor, "last_pre_trunk", None)
        if torch.is_tensor(pre_trunk):
            output["pre_trunk"] = pre_trunk
        if torch.is_tensor(adaptor_ctx):
            output["ctx"] = adaptor_ctx
        adaptor_query = getattr(self.adaptor, "last_query", None)
        if torch.is_tensor(adaptor_query):
            output["query"] = adaptor_query
        attn_w = getattr(self.adaptor, "last_attn_weights", None)
        if torch.is_tensor(attn_w):
            output["attn_weights"] = attn_w
        foot_patch_pred = getattr(self.adaptor, "last_foot_patch_pred", None)
        velocity_pred = getattr(self.adaptor, "last_proprio_velocity_pred", None)
        if torch.is_tensor(velocity_pred):
            output["proprio_velocity_pred"] = velocity_pred
        if torch.is_tensor(foot_patch_pred):
            if getattr(self.adaptor, "foot_recon_target", "patch") == "future_path_height":
                output["foot_path_height_pred"] = foot_patch_pred
                output["next_state_pred"] = self.adaptor.last_next_state_pred
            else:
                output["foot_patch_recon_pred"] = foot_patch_pred
        fsq_aux = getattr(self.adaptor, "last_fsq_aux", None) or {}
        for key in (
            "z_q",
            "z_cont",
            "z_q_norm",
            "pred_proprio",
            "pred_contact_logits",
            "pred_foot_patch",
        ):
            if key in fsq_aux:
                output[key] = fsq_aux[key]
        self._last_forward_output = output
        if return_dict:
            return output
        return residual_flat

    def residual_to_joint_actions(
        self,
        residual_flat: torch.Tensor,
        input_data: dict[str, torch.Tensor] | None = None,
        h_ref: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map a (sampled) flat residual to joint position targets."""
        if input_data is None or h_ref is None:
            last = self._last_forward_output
            if last is None:
                raise RuntimeError(
                    "residual_to_joint_actions requires a prior forward or explicit inputs."
                )
            if input_data is None:
                input_data = last["input_data"]
            if h_ref is None:
                h_ref = last["h_ref"]
        with torch.no_grad():
            if self.residual_mode == "absolute_a":
                return residual_flat.reshape(residual_flat.shape[0], -1)
            if self.residual_mode == "delta_a":
                last = self._last_forward_output
                if (
                    last is not None
                    and "a_sonic" in last
                    and (last["a_sonic"].shape[0] == residual_flat.shape[0])
                ):
                    a_sonic = last["a_sonic"]
                else:
                    a_sonic, _ = self._decode_baseline(h_ref, input_data)
                delta_a = self.expand_delta_a(residual_flat)
                if delta_a.shape[-1] != self.num_joint_actions:
                    raise RuntimeError(
                        f"scattered Δa dim {delta_a.shape[-1]} != num_joint_actions {self.num_joint_actions}"
                    )
                return a_sonic + self.residual_scale * delta_a
            delta_h = residual_flat.reshape_as(h_ref)
            h_tilde = apply_latent_residual(h_ref, delta_h, residual_scale=self.residual_scale)
            z_adapt = self.sonic.quantize(h_tilde)
            return self.sonic.decode(
                z_adapt, input_data, sequence_center_index=self.sequence_center_index
            )

    def get_last_forward_output(self) -> dict[str, Any] | None:
        return self._last_forward_output

    @classmethod
    def build_default_obs_cfg(cls, **kwargs):
        return build_perceptive_obs_cfg(**kwargs)
