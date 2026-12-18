"""Deterministic Teacher Adaptor for residual prediction (v1).

Architecture:
    1. Branch encode reference (``h_ref`` or ``a_SONIC``), ``z_p``, ``S_skip``.
    2. FiLM-modulate the reference branch from the fused context (terrain + proprio).
    3. MLP trunk + zero-initialized linear head predict residual.

Identity start: ``W_out = 0``, ``b_out = 0`` ⇒ residual = 0.
  - ``delta_h``: ref/out = latent_dim → ``h_tilde = h_ref``
  - ``delta_a``: ref/out = joint_dim, ref = ``a_SONIC`` → ``a = a_SONIC``
"""

from __future__ import annotations
import torch
import torch.nn as nn


def _init_residual_mean_head(linear: nn.Linear, output_std: float) -> None:
    """Initialize a residual-mean head with a requested output-scale prior.

    ``output_std=0`` preserves the SONIC identity start.  For a nonzero prior,
    scale weights by ``1/sqrt(fan_in)``: a unit-scale normalized feature vector
    then yields approximately ``output_std`` residual mean per action, rather
    than an accidental O(sqrt(fan_in) * output_std) perturbation.
    """
    scale = float(output_std)
    if scale < 0.0:
        raise ValueError(f"residual_mean_init_std must be non-negative, got {scale}")
    if scale == 0.0:
        nn.init.zeros_(linear.weight)
    else:
        nn.init.normal_(linear.weight, mean=0.0, std=scale / float(linear.in_features) ** 0.5)
    nn.init.zeros_(linear.bias)


class PerceptiveSonicTeacherIntentAdaptor(nn.Module):
    """Foot-conditioned terrain attention and residual action prediction."""

    def __init__(
        self,
        joint_dim: int,
        latent_dim: int,
        proprio_seq_dim: int,
        sequence_length: int,
        token_dim: int,
        foothold_intent_dim: int = 0,
        foot_scan_dim: int = 0,
        foot_xy_dim: int = 0,
        motion_ref_dim: int = 0,
        control_intent_dim: int = 0,
        hidden_dims: tuple[int, ...] = (256, 256),
        query_fusion_mode: str = "branch_mlp",
        query_hidden_dims: tuple[int, ...] | None = None,
        activation: str = "SiLU",
        embed_dim: int | None = None,
        num_heads: int = 4,
        out_dim: int | None = None,
        enable_event_gru: bool = False,
        contact_event_dim: int = 0,
        gru_hidden: int = 64,
        a_sonic_bypass_attn: bool = False,
        a_feat_dim: int = 64,
        residual_mean_init_std: float = 0.0,
        cross_attn_query: str = "proprio_only",
        foot_terrain_fusion: str = "cross_attention",
        foot_terrain_mlp_hidden_dim: int = 128,
        terrain_num_tokens: int = 16,
        trunk_input: str = "h_ctx_a_proprio",
        a_sonic_history_length: int = 1,
        enable_shared_fsq: bool = False,
        fsq_dim: int = 64,
        fsq_levels: int = 32,
        enable_prediction_decoder: bool = False,
        action_decoder_hidden_dims: tuple[int, ...] | None = (512,),
        prediction_decoder_hidden_dims: tuple[int, ...] | None = (512, 512),
        proprio_frame_dim: int = 93,
        proprio_term_dims: tuple[int, ...] = (3, 29, 29, 29, 3),
        foot_patch_dim: int = 72,
        enable_foot_patch_recon: bool = False,
        foot_patch_recon_hidden_dim: int = 128,
        foot_recon_target: str = "patch",
        enable_proprio_velocity_prediction: bool = False,
        enable_action_conditioned_prediction: bool = False,
        wm_feedback_dim: int = 0,
        foot_xy_norm_scale: float = 0.75,
        foot_xy_norm_origin_xy: tuple[float, float] = (0.25, 0.0),
        **kwargs,
    ):
        if enable_shared_fsq:
            raise ValueError(
                "Prediction uses continuous FootQ features; shared FSQ is not supported"
            )
        if enable_event_gru or contact_event_dim or a_sonic_bypass_attn:
            raise ValueError("Only feed-forward residual actors are supported")
        if wm_feedback_dim:
            raise ValueError("World-model feedback belongs to the wm branch")
        if cross_attn_query not in ("foot_xy_dual", "proprio_only"):
            raise ValueError("Expected foot_xy_dual or proprio_only query")
        if query_fusion_mode != "branch_mlp" or trunk_input not in (
            "h_ctx_a_proprio",
            "ctx_a_proprio",
        ):
            raise ValueError("Expected branch projections and a retained residual trunk")
        super().__init__()
        if kwargs:
            raise TypeError(f"Unexpected intent adaptor kwargs: {sorted(kwargs)}")
        self.enable_shared_fsq = bool(enable_shared_fsq)
        self.fsq_dim = int(fsq_dim)
        self.fsq_levels = int(fsq_levels)
        self.enable_prediction_decoder = bool(enable_prediction_decoder)
        self.proprio_frame_dim = int(proprio_frame_dim)
        self.proprio_term_dims = tuple((int(d) for d in proprio_term_dims))
        self.foot_patch_dim = int(foot_patch_dim)
        self.enable_foot_patch_recon = bool(enable_foot_patch_recon)
        self.foot_patch_recon_hidden_dim = int(foot_patch_recon_hidden_dim)
        self.foot_recon_target = str(foot_recon_target)
        self.enable_action_conditioned_prediction = bool(enable_action_conditioned_prediction)
        self.wm_feedback_dim = int(wm_feedback_dim)
        if (
            self.enable_action_conditioned_prediction
            and self.foot_recon_target != "future_path_height"
        ):
            raise ValueError("Action-conditioned heads require future_path_height")
        if enable_proprio_velocity_prediction and query_fusion_mode != "branch_mlp":
            raise ValueError("Proprio velocity prediction requires the branch_mlp proprio latent")
        if self.foot_recon_target not in ("patch", "future_path_height"):
            raise ValueError("Unknown foot reconstruction target")
        if self.foot_recon_target == "future_path_height":
            if not self.enable_foot_patch_recon or self.enable_shared_fsq:
                raise ValueError(
                    "Future path head requires continuous FootQ reconstruction, without FSQ"
                )
            if trunk_input not in ("h_ctx_a_proprio", "ctx_a_proprio") or self.foot_patch_dim != 8:
                raise ValueError(
                    "Future path/state prediction requires branch trunk input and 8 path heights"
                )
        if self.enable_foot_patch_recon:
            if (
                self.foot_recon_target == "patch"
                and str(cross_attn_query).strip().lower() != "foot_xy_dual"
            ):
                raise ValueError(
                    "enable_foot_patch_recon requires cross_attn_query='foot_xy_dual'."
                )
            if self.foot_patch_dim <= 0 or self.foot_patch_dim % 2 != 0:
                raise ValueError(
                    f"foot_patch_dim must be a positive even L|R concatenation, got {self.foot_patch_dim}."
                )
            if self.foot_patch_recon_hidden_dim <= 0:
                raise ValueError("foot_patch_recon_hidden_dim must be positive.")
        if self.proprio_frame_dim != int(sum(self.proprio_term_dims)):
            raise ValueError(
                f"proprio_frame_dim={self.proprio_frame_dim} != sum(proprio_term_dims)={sum(self.proprio_term_dims)}."
            )
        self.joint_dim = int(joint_dim)
        self.latent_dim = int(latent_dim)
        self.proprio_seq_dim = int(proprio_seq_dim)
        self.sequence_length = int(sequence_length)
        self.token_dim = int(token_dim)
        self.foothold_intent_dim = int(foothold_intent_dim)
        self.foot_scan_dim = int(foot_scan_dim)
        self.foot_xy_dim = int(foot_xy_dim)
        self.foot_xy_norm_scale = float(foot_xy_norm_scale)
        self.foot_xy_norm_origin_xy = (
            float(foot_xy_norm_origin_xy[0]),
            float(foot_xy_norm_origin_xy[1]),
        )
        self.motion_ref_dim = int(motion_ref_dim)
        self.control_intent_dim = int(control_intent_dim)
        self.out_dim = int(out_dim if out_dim is not None else self.joint_dim)
        self.a_sonic_bypass_attn = bool(a_sonic_bypass_attn)
        self.a_feat_dim = int(a_feat_dim)
        self.a_sonic_history_length = max(int(a_sonic_history_length), 1)
        self.a_input_dim = self.joint_dim * self.a_sonic_history_length
        self.query_fusion_mode = str(query_fusion_mode).strip().lower()
        self.cross_attn_query = str(cross_attn_query).strip().lower()
        self.trunk_input = str(trunk_input).strip().lower()
        if self.a_sonic_bypass_attn and self.a_feat_dim <= 0:
            raise ValueError(
                f"a_feat_dim must be positive when bypassing attn, got {self.a_feat_dim}."
            )
        if self.a_sonic_bypass_attn and (
            self.cross_attn_query in ("proprio_only", "foot_xy_dual")
            or self.trunk_input in ("h_ctx_a_proprio", "ctx_a_proprio")
        ):
            raise ValueError(
                "a_sonic_bypass_attn is incompatible with cross_attn_query in {'proprio_only','foot_xy_dual'} or trunk_input in {'h_ctx_a_proprio','ctx_a_proprio'}."
            )
        if self.cross_attn_query == "foot_xy_dual":
            expected_foot_xy = self.sequence_length * 7
            if self.foot_xy_dim <= 0:
                self.foot_xy_dim = expected_foot_xy
            if self.foot_xy_dim != expected_foot_xy:
                raise ValueError(
                    f"foot_xy_dual expects foot_xy_dim={expected_foot_xy} (T={self.sequence_length}×7 = foot XY + base vx/vy/ωz), got {self.foot_xy_dim}."
                )
            if self.token_dim % int(num_heads) != 0:
                raise ValueError(
                    f"token_dim={self.token_dim} must be divisible by num_heads={num_heads} for foot_xy_dual CrossAttn."
                )
        hidden_dims = tuple((int(v) for v in hidden_dims)) or (256, 256)
        if embed_dim is None:
            embed_dim = hidden_dims[0]
        self.embed_dim = int(embed_dim)
        if self.embed_dim % int(num_heads) != 0:
            raise ValueError(
                f"embed_dim={self.embed_dim} must be divisible by num_heads={num_heads}"
            )
        act_cls = getattr(nn, activation)
        proprio_flat_dim = self.sequence_length * self.proprio_seq_dim
        self.proprio_flat_dim = int(proprio_flat_dim)
        query_dims: list[int] = []
        query_dims.append(proprio_flat_dim)
        self.a_proj: nn.Module | None
        self.a_feat_proj: nn.Module | None
        if self.a_sonic_bypass_attn:
            self.a_proj = None
            self.a_feat_proj = nn.Sequential(
                nn.Linear(self.joint_dim, self.a_feat_dim), act_cls(), nn.LayerNorm(self.a_feat_dim)
            )
        else:
            self.a_feat_proj = None
        need_a_branch = not self.a_sonic_bypass_attn or self.trunk_input in (
            "h_ctx_a_proprio",
            "ctx_a_proprio",
        )
        if need_a_branch:
            self.a_proj = nn.Sequential(
                nn.Linear(self.a_input_dim, self.embed_dim), act_cls(), nn.LayerNorm(self.embed_dim)
            )
        self.h_proj = (
            None
            if self.trunk_input == "ctx_a_proprio" and self.cross_attn_query != "default"
            else nn.Sequential(
                nn.Linear(self.latent_dim, self.embed_dim), act_cls(), nn.LayerNorm(self.embed_dim)
            )
        )
        proprio_hidden = self.embed_dim * 2
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_flat_dim, proprio_hidden),
            act_cls(),
            nn.Linear(proprio_hidden, self.embed_dim),
            act_cls(),
            nn.LayerNorm(self.embed_dim),
        )
        self.foothold_proj = None
        self.foot_scan_proj = None
        self.motion_ref_proj = None
        self.control_intent_proj = None
        self.query_fuse = None
        self.token_proj = nn.Sequential(
            nn.Linear(self.token_dim, self.embed_dim), act_cls(), nn.LayerNorm(self.embed_dim)
        )
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=self.embed_dim, num_heads=int(num_heads), batch_first=True
        )
        self.attn_norm = nn.LayerNorm(self.embed_dim)
        self.last_ctx: torch.Tensor | None = None
        self.last_query: torch.Tensor | None = None
        self.last_attn_weights: torch.Tensor | None = None
        self.attn_ablation_mode: str = "normal"
        self.attn_mask_topk: int = 4
        self.attn_ablation_seed: int = 0
        self.record_attn_weights: bool = False
        self.foot_query_encoder: nn.Module | None = None
        self.foot_side_embed: nn.Parameter | None = None
        self.foot_token_attn: nn.MultiheadAttention | None = None
        self.foot_attn_norm: nn.Module | None = None
        self.foot_ctx_gate: nn.Module | None = None
        self.ctx_up: nn.Module | None = None
        self.foot_patch_decoder: nn.Module | None = None
        self.last_foot_ctx: torch.Tensor | None = None
        self.last_foot_patch_pred: torch.Tensor | None = None
        self.proprio_velocity_decoder = (
            nn.Linear(self.embed_dim, 3) if enable_proprio_velocity_prediction else None
        )
        self.last_proprio_velocity_pred: torch.Tensor | None = None
        if self.cross_attn_query == "foot_xy_dual":
            foot_flat = self.sequence_length * 5
            self.foot_query_encoder = nn.Sequential(
                nn.Linear(foot_flat, 128),
                act_cls(),
                nn.Linear(128, self.token_dim),
                act_cls(),
                nn.LayerNorm(self.token_dim),
            )
            self.foot_side_embed = nn.Parameter(torch.zeros(2, self.token_dim))
            nn.init.normal_(self.foot_side_embed, std=0.02)
            self.foot_token_attn = nn.MultiheadAttention(
                embed_dim=self.token_dim, num_heads=int(num_heads), batch_first=True
            )
            self.foot_attn_norm = nn.LayerNorm(self.token_dim)
            self.foot_ctx_gate = nn.Sequential(
                nn.Linear(2 * self.token_dim, self.token_dim),
                act_cls(),
                nn.Linear(self.token_dim, 2),
            )
            self.ctx_up = nn.Sequential(
                nn.Linear(self.token_dim, self.embed_dim), act_cls(), nn.LayerNorm(self.embed_dim)
            )
            if self.enable_foot_patch_recon and self.foot_recon_target == "patch":
                self.foot_patch_decoder = nn.Sequential(
                    nn.Linear(self.token_dim, self.foot_patch_recon_hidden_dim),
                    act_cls(),
                    nn.Linear(self.foot_patch_recon_hidden_dim, self.foot_patch_dim // 2),
                )
        trunk_layers: list[nn.Module] = []
        if self.trunk_input == "h_ctx_a_proprio":
            last_dim = 4 * self.embed_dim
        elif self.trunk_input == "ctx_a_proprio":
            last_dim = 3 * self.embed_dim
        else:
            last_dim = 2 * self.embed_dim
        self.pre_trunk_dim = last_dim
        last_dim += self.wm_feedback_dim
        for hidden_dim in hidden_dims:
            trunk_layers.extend([nn.Linear(last_dim, hidden_dim), act_cls()])
            last_dim = hidden_dim
        self.trunk = nn.Sequential(*trunk_layers) if trunk_layers else nn.Identity()
        self.feature_dim = int(last_dim)
        self.path_state_trunk: nn.Module | None = None
        self.path_height_head: nn.Module | None = None
        self.next_state_heads = nn.ModuleDict()
        self.last_next_state_pred: dict[str, torch.Tensor] = {}
        self.action_conditioned_predictor = None
        if (
            self.foot_recon_target == "future_path_height"
            and self.enable_action_conditioned_prediction
        ):
            from .action_conditioned_prediction import ActionConditionedPredictor

            self.action_conditioned_predictor = ActionConditionedPredictor(
                self.pre_trunk_dim, hidden_dims, act_cls
            )
        elif self.foot_recon_target == "future_path_height":
            aux_layers: list[nn.Module] = []
            aux_dim = self.pre_trunk_dim
            for hidden_dim in hidden_dims:
                aux_layers.extend([nn.Linear(aux_dim, hidden_dim), act_cls()])
                aux_dim = hidden_dim
            self.path_state_trunk = nn.Sequential(*aux_layers)
            self.path_height_head = nn.Linear(aux_dim, 8)
            if not self.enable_action_conditioned_prediction:
                self.next_state_heads.update(
                    {
                        "sole_height": nn.Linear(aux_dim, 2),
                        "contact_logits": nn.Linear(aux_dim, 2),
                        "height_scan": nn.Linear(aux_dim, 256),
                    }
                )
        self.enable_event_gru = bool(enable_event_gru) or int(contact_event_dim) > 0
        if self.a_sonic_bypass_attn and (not self.enable_event_gru):
            raise ValueError("a_sonic_bypass_attn requires enable_event_gru / contact_event.")
        self.contact_event_dim = int(contact_event_dim)
        self.gru_hidden = int(gru_hidden)
        self.event_encoder: nn.Module | None = None
        self.pre_gru: nn.Module | None = None
        self.pre_gru_act: nn.Module | None = None
        self.event_mod: nn.Module | None = None
        self.residual_head: nn.Module | None = None
        self.out_proj = nn.Linear(last_dim, self.out_dim)
        _init_residual_mean_head(self.out_proj, residual_mean_init_std)
        self.shared_fsq: nn.Module | None = None
        self.action_decoder: nn.Module | None = None
        self.proprio_bypass_proj: nn.Module | None = None
        self.prediction_trunk: nn.Module | None = None
        self.pred_proprio_head: nn.Module | None = None
        self.pred_contact_head: nn.Module | None = None
        self.pred_foot_patch_head: nn.Module | None = None
        self.last_fsq_aux: dict[str, torch.Tensor] = {}
        self.foot_terrain_fusion = str(foot_terrain_fusion)
        self.terrain_num_tokens = int(terrain_num_tokens)
        self.foot_terrain_mlp: nn.Module | None = None
        if self.foot_terrain_fusion not in {"cross_attention", "flatten_mlp"}:
            raise ValueError(f"Unknown foot_terrain_fusion: {self.foot_terrain_fusion}")
        if self.foot_terrain_fusion == "flatten_mlp":
            if self.cross_attn_query != "foot_xy_dual":
                raise ValueError("flatten_mlp requires cross_attn_query='foot_xy_dual'")
            if self.terrain_num_tokens <= 0 or int(foot_terrain_mlp_hidden_dim) <= 0:
                raise ValueError("terrain_num_tokens and MLP hidden width must be positive")
            with torch.random.fork_rng(devices=[]):
                self.foot_terrain_mlp = nn.Sequential(
                    nn.Linear(
                        (self.terrain_num_tokens + 1) * self.token_dim,
                        int(foot_terrain_mlp_hidden_dim),
                    ),
                    act_cls(),
                    nn.Linear(int(foot_terrain_mlp_hidden_dim), self.token_dim),
                )
            self.foot_token_attn = None

    def _attend_tokens(
        self, attn: nn.MultiheadAttention, query: torch.Tensor, tokens: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Cross-attn with optional eval ablations; returns ``(attn_out, alpha)``.

        ``alpha`` is head-averaged softmax weight ``(B, N_q, N_k)``.
        Ablation modes (``self.attn_ablation_mode``):

        - ``normal``: unmodified CrossAttn
        - ``top_mask``: zero the top-k tokens under mean query attention, re-attend
        - ``random_mask``: zero the same count of random tokens, re-attend
        - ``uniform_attn``: force ``α=1/N`` (mean-pool V)
        - ``no_terrain``: zero tokens before attend (ctx collapses toward residual)
        """
        mode = str(getattr(self, "attn_ablation_mode", "normal") or "normal").strip().lower()
        if mode not in ("normal", "top_mask", "random_mask", "uniform_attn", "no_terrain"):
            raise ValueError(
                f"attn_ablation_mode must be one of normal|top_mask|random_mask|uniform_attn|no_terrain, got {mode!r}."
            )
        keys = tokens
        if mode == "no_terrain":
            keys = torch.zeros_like(tokens)
        need_w = bool(self.record_attn_weights) or mode in (
            "top_mask",
            "random_mask",
            "uniform_attn",
        )
        attn_out, weights = attn(query, keys, keys, need_weights=need_w, average_attn_weights=True)
        if weights is None:
            b, nq, _ = query.shape
            nk = keys.shape[1]
            weights = query.new_full((b, nq, nk), 1.0 / float(nk))
        if mode == "uniform_attn":
            nk = keys.shape[1]
            weights = query.new_full(weights.shape, 1.0 / float(nk))
            attn_out = torch.matmul(weights, keys)
        elif mode in ("top_mask", "random_mask"):
            b, _, nk = weights.shape
            k = max(0, min(int(self.attn_mask_topk), nk))
            if k > 0:
                score = weights.mean(dim=1)
                if mode == "top_mask":
                    idx = score.topk(k, dim=-1).indices
                else:
                    g = torch.Generator(device="cpu")
                    g.manual_seed(int(self.attn_ablation_seed))
                    flat = torch.stack(
                        [torch.randperm(nk, generator=g)[:k] for _ in range(b)], dim=0
                    ).to(device=score.device)
                    idx = flat
                keep = torch.ones(b, nk, device=keys.device, dtype=keys.dtype)
                keep.scatter_(1, idx, 0.0)
                keys_m = keys * keep.unsqueeze(-1)
                attn_out, weights = attn(
                    query, keys_m, keys_m, need_weights=True, average_attn_weights=True
                )
                if weights is None:
                    weights = keep.unsqueeze(1).expand(-1, query.shape[1], -1)
                    weights = weights / weights.sum(dim=-1, keepdim=True).clamp_min(1e-08)
        if bool(self.record_attn_weights) or mode != "normal":
            self.last_attn_weights = weights.detach()
        else:
            self.last_attn_weights = None
        return (attn_out, weights)

    def _foot_xy_dual_context(
        self, terrain_tokens: torch.Tensor, foot_xy_scanner: torch.Tensor | None, batch: int
    ) -> torch.Tensor:
        """Dual foot queries (+ shared base motion) → gated ctx in ``embed_dim``."""
        assert self.foot_query_encoder is not None
        assert self.foot_side_embed is not None
        assert self.foot_attn_norm is not None
        assert self.foot_ctx_gate is not None
        assert self.ctx_up is not None
        if foot_xy_scanner is None:
            raise ValueError("foot_xy_dual CrossAttn requires foot_xy_scanner observations.")
        feat = 7
        if foot_xy_scanner.ndim == 2:
            hist = foot_xy_scanner.reshape(batch, self.sequence_length, feat)
        elif foot_xy_scanner.ndim == 3 and foot_xy_scanner.shape[-1] == feat:
            hist = foot_xy_scanner
        else:
            raise ValueError(
                f"Unexpected foot_xy_scanner shape {tuple(foot_xy_scanner.shape)}; expected (B,T,7) or flat (B,{self.sequence_length * feat})."
            )
        if hist.shape[1] != self.sequence_length or hist.shape[-1] != feat:
            raise ValueError(
                f"foot_xy_scanner temporal/layout {tuple(hist.shape)} != (B,{self.sequence_length},{feat})."
            )
        xy = hist[..., 0:4]
        base = hist[..., 4:7]
        scale = max(float(self.foot_xy_norm_scale), 1e-06)
        ox, oy = self.foot_xy_norm_origin_xy
        origin4 = xy.new_tensor([ox, oy, ox, oy])
        xy_n = (xy - origin4) / scale
        left = torch.cat([xy_n[..., 0:2], base], dim=-1).reshape(batch, -1)
        right = torch.cat([xy_n[..., 2:4], base], dim=-1).reshape(batch, -1)
        q_l = self.foot_query_encoder(left)
        q_r = self.foot_query_encoder(right)
        q = torch.stack([q_l, q_r], dim=1) + self.foot_side_embed.unsqueeze(0)
        self.last_query = q
        if terrain_tokens.shape[-1] != self.token_dim:
            raise ValueError(
                f"foot_xy_dual expects terrain token dim {self.token_dim}, got {terrain_tokens.shape[-1]}."
            )
        if self.foot_terrain_fusion == "flatten_mlp" and self.attn_ablation_mode != "normal":
            raise ValueError("Attention inference interventions do not apply to flatten_mlp")
        if str(getattr(self, "attn_ablation_mode", "normal")).strip().lower() == "no_terrain":
            self.last_attn_weights = q.new_full(
                (batch, 2, terrain_tokens.shape[1]), 1.0 / float(terrain_tokens.shape[1])
            )
            self.last_foot_ctx = q.new_zeros(batch, 2, self.token_dim)
            self.last_foot_patch_pred = (
                self.foot_patch_decoder(self.last_foot_ctx)
                if self.foot_patch_decoder is not None
                else None
            )
            return self.ctx_up(q.new_zeros(batch, self.token_dim))
        if self.foot_terrain_fusion == "flatten_mlp":
            if terrain_tokens.shape[1] != self.terrain_num_tokens:
                raise ValueError(f"flatten_mlp expects {self.terrain_num_tokens} terrain tokens")
            assert self.foot_terrain_mlp is not None
            flat = terrain_tokens.flatten(1).unsqueeze(1).expand(-1, 2, -1)
            attn_out = self.foot_terrain_mlp(torch.cat([flat, q], dim=-1))
            self.last_attn_weights = None
        else:
            assert self.foot_token_attn is not None
            attn_out, _ = self._attend_tokens(self.foot_token_attn, q, terrain_tokens)
        ctx_lr = self.foot_attn_norm(q + attn_out)
        self.last_foot_ctx = ctx_lr
        self.last_foot_patch_pred = (
            self.foot_patch_decoder(ctx_lr) if self.foot_patch_decoder is not None else None
        )
        gate_logits = self.foot_ctx_gate(torch.cat([ctx_lr[:, 0], ctx_lr[:, 1]], dim=-1))
        w = torch.softmax(gate_logits, dim=-1)
        ctx_tok = w[:, 0:1] * ctx_lr[:, 0] + w[:, 1:2] * ctx_lr[:, 1]
        return self.ctx_up(ctx_tok)

    def forward(
        self,
        a_sonic: torch.Tensor,
        h_ref: torch.Tensor,
        terrain_tokens: torch.Tensor,
        proprio_seq: torch.Tensor,
        foothold_intent: torch.Tensor | None = None,
        foot_scans: torch.Tensor | None = None,
        foot_xy_scanner: torch.Tensor | None = None,
        motion_ref: torch.Tensor | None = None,
        control_intent: torch.Tensor | None = None,
        contact_event: torch.Tensor | None = None,
        masks: torch.Tensor | None = None,
        hidden_states: torch.Tensor | tuple | None = None,
        time_batch: tuple[int, int] | None = None,
        wm_feedback: torch.Tensor | None = None,
        return_pre_trunk: bool = False,
    ) -> torch.Tensor:
        """Return residual ``Δa`` (joints) or ``Δh`` (latent) with shape ``(B, out_dim)``.

        Rollout (``masks is None``) updates the live GRU hidden. PPO update passes
        padded trajectory ``masks`` + start-of-traj ``hidden_states`` and does not
        overwrite the live hidden.

        With ``enable_shared_fsq``, trunk features are quantized to a 64-D FSQ
        latent and decoded by a zero-init action head (Gaussian PPO still wraps
        that mean). Prediction heads, when enabled, read ``z_q + proprio bypass``.
        """
        batch = a_sonic.shape[0]
        a_flat = a_sonic.reshape(batch, -1)
        if a_flat.shape[-1] != self.a_input_dim:
            raise ValueError(
                f"a_sonic flat dim {a_flat.shape[-1]} != expected a_input_dim {self.a_input_dim} (history_length={self.a_sonic_history_length})."
            )
        if proprio_seq.ndim == 3:
            proprio_flat = proprio_seq.reshape(batch, -1)
        else:
            proprio_flat = proprio_seq.reshape(batch, -1)
        if terrain_tokens.ndim != 3:
            raise ValueError(
                f"Expected terrain tokens (B, N, D), got {tuple(terrain_tokens.shape)}."
            )
        a_feat = None
        if self.a_sonic_bypass_attn:
            assert self.a_feat_proj is not None
            a_feat = self.a_feat_proj(a_flat[:, -self.joint_dim :])
        e_h = self.h_proj(h_ref.reshape(batch, -1)) if self.h_proj is not None else None
        e_p = self.proprio_proj(proprio_flat)
        self.last_proprio_velocity_pred = (
            self.proprio_velocity_decoder(e_p)
            if self.proprio_velocity_decoder is not None
            else None
        )
        e_a: torch.Tensor | None = None
        if self.a_proj is not None:
            e_a = self.a_proj(a_flat)
        if self.cross_attn_query == "foot_xy_dual":
            ctx = self._foot_xy_dual_context(terrain_tokens, foot_xy_scanner, batch)
            query = ctx.unsqueeze(1)
        elif self.cross_attn_query == "proprio_only":
            query = e_p.unsqueeze(1)
            self.last_query = query
            if str(getattr(self, "attn_ablation_mode", "normal")).strip().lower() == "no_terrain":
                nk = int(terrain_tokens.shape[1])
                self.last_attn_weights = query.new_full((batch, 1, nk), 1.0 / float(nk))
                ctx = query.new_zeros(batch, self.embed_dim)
            else:
                keys = self.token_proj(terrain_tokens)
                attn_out, _ = self._attend_tokens(self.cross_attn, query, keys)
                ctx = self.attn_norm(query + attn_out).squeeze(1)
        else:
            assert self.query_fuse is not None
            assert e_h is not None
            query_parts: list[torch.Tensor] = []
            if not self.a_sonic_bypass_attn:
                assert e_a is not None
                query_parts.append(e_a)
            query_parts.extend([e_h, e_p])
            if self.foothold_proj is not None:
                if foothold_intent is None:
                    raise ValueError(
                        "Intent adaptor was configured with privileged foothold intent but none was provided."
                    )
                foothold_flat = foothold_intent.reshape(batch, -1)
                if foothold_flat.shape[-1] != self.foothold_intent_dim:
                    raise ValueError(
                        f"Foothold intent dim {foothold_flat.shape[-1]} != expected {self.foothold_intent_dim}."
                    )
                query_parts.append(self.foothold_proj(foothold_flat))
            if self.foot_scan_proj is not None:
                if foot_scans is None:
                    raise ValueError(
                        "Intent adaptor was configured with foot scans but none were provided."
                    )
                foot_scan_flat = foot_scans.reshape(batch, -1)
                if foot_scan_flat.shape[-1] != self.foot_scan_dim:
                    raise ValueError(
                        f"Foot scan dim {foot_scan_flat.shape[-1]} != expected {self.foot_scan_dim}."
                    )
                query_parts.append(self.foot_scan_proj(foot_scan_flat))
            if self.motion_ref_proj is not None:
                if motion_ref is None:
                    raise ValueError(
                        "Intent adaptor was configured with motion reference but none was provided."
                    )
                motion_ref_flat = motion_ref.reshape(batch, -1)
                if motion_ref_flat.shape[-1] != self.motion_ref_dim:
                    raise ValueError(
                        f"Motion-ref dim {motion_ref_flat.shape[-1]} != expected {self.motion_ref_dim}."
                    )
                query_parts.append(self.motion_ref_proj(motion_ref_flat))
            if self.control_intent_proj is not None:
                if control_intent is None:
                    raise ValueError(
                        "Hierarchical adaptor requires control_intent but none was provided."
                    )
                control_flat = control_intent.reshape(batch, -1)
                if control_flat.shape[-1] != self.control_intent_dim:
                    raise ValueError(
                        f"Control-intent dim {control_flat.shape[-1]} != expected {self.control_intent_dim}."
                    )
                query_parts.append(self.control_intent_proj(control_flat))
            query = self.query_fuse(torch.cat(query_parts, dim=-1)).unsqueeze(1)
            self.last_query = query
            if str(getattr(self, "attn_ablation_mode", "normal")).strip().lower() == "no_terrain":
                nk = int(terrain_tokens.shape[1])
                self.last_attn_weights = query.new_full((batch, 1, nk), 1.0 / float(nk))
                ctx = query.new_zeros(batch, self.embed_dim)
            else:
                keys = self.token_proj(terrain_tokens)
                attn_out, _ = self._attend_tokens(self.cross_attn, query, keys)
                ctx = self.attn_norm(query + attn_out).squeeze(1)
        self.last_ctx = ctx
        if self.trunk_input == "h_ctx_a_proprio":
            assert e_a is not None and e_h is not None
            fused = torch.cat([e_h, ctx, e_a, e_p], dim=-1)
        elif self.trunk_input == "ctx_a_proprio":
            assert e_a is not None
            fused = torch.cat([ctx, e_a, e_p], dim=-1)
        else:
            fused = torch.cat([query.squeeze(1), ctx], dim=-1)
        self.last_pre_trunk = fused
        if return_pre_trunk:
            self.last_fsq_aux = {}
            return fused
        if self.path_state_trunk is not None:
            aux_features = self.path_state_trunk(fused)
            self.last_foot_patch_pred = self.path_height_head(aux_features).reshape(-1, 2, 4)
            self.last_next_state_pred = {
                name: head(aux_features) for name, head in self.next_state_heads.items()
            }
        actor_input = fused
        features = self.trunk(actor_input)
        self.last_fsq_aux = {}
        return self.out_proj(features)

    def reset(self, dones=None) -> None:
        return None

    def get_hidden_states(self):
        return None
