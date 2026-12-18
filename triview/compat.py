"""Stable IDs used by saved runs, reference archives and older launch commands.

These strings belong to file formats and CLI compatibility. They are not
import paths or names for new model classes.
"""

LEGACY_TASK = "Unitree-G1-29dof-Perceptive-Sonic-PaperBaseline1-WorldModel"
LEGACY_MOTION_ENV = "PERCEPTIVE_SONIC_MOTION_LIBS"
LEGACY_PROFILE_KEY = "teacher_profile"
REFERENCE_PROFILE = "Paper_baseline1EnvCfg"
SENSOR_LAYOUT = "teacher_proprio93_terrain_only_pinhole9x16_m"
REWARD_LAYOUT = "paper_baseline1_wm_policy_v4"
COMPACT_LAYOUT = "teacher_f_reference_dr_bounded_v8"
HEIGHTFIELD_LAYOUT = "teacher_f_tgi_support_and_side_v14"

# Replay fingerprints include the original module name. Keep the six known
# identities stable across the package move, without aliasing unrelated functions.
REPLAY_MODULE_IDS = {
    "triview.sim.rewards.base": "triview.sim.teacher_legacy_rewards",
    "triview.sim.rewards.contact": "triview.sim.mdp.sidecar_contact_rewards",
    "triview.sim.rewards.style": "triview.sim.teacher_style_rewards",
    "triview.sim.rewards.terrain": "triview.sim.mdp.terrain_rewards",
    "triview.sim.rewards.tracking": "triview.sim.mdp.keybody_rewards",
    "triview.sim.rewards.tracking_tolerance": "triview.sim.mdp.balanced_terrain_rewards",
}
