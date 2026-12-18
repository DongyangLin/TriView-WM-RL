# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Resolve exact Teacher F reward/termination DECLARATIONS without old cameras.

Uses original cfg class ASTs and original task functions. Native adapters bind
scene selections; no second hand-maintained table of weights/stds is allowed.
"""

import ast
import importlib
from pathlib import Path

from isaaclab.managers import RewardTermCfg, TerminationTermCfg, SceneEntityCfg
from isaaclab.utils import configclass

from . import teacher_legacy_rewards, teacher_style_rewards
from .teacher_termination_state import TeacherPathNoProgressState


class TeacherFunctions:
    def __getattr__(self, name):
        if name == "sonic":
            return self
        if name == "PersistentPathNoProgress":
            return TeacherPathNoProgressState
        if name == "foot_swept_clearance_penalty":
            return importlib.import_module(__package__+".mdp.perceptive_rewards").foot_swept_clearance_penalty
        for module in (teacher_legacy_rewards, teacher_style_rewards):
            if hasattr(module, name):
                return getattr(module, name)
        mdp = importlib.import_module(__package__+".mdp")
        return getattr(mdp, name)


def teacher_f_cfgs():
    path = Path(__file__).with_name("perceptive_sonic_env_cfg.py")
    tree = ast.parse(path.read_text())
    constants = {"_SONIC_BODY_NAMES", "_FOOT_BODY_NAMES", "_LEG_CHAIN_BODY_NAMES", "_TRUE_UPPER_BODY_NAMES",
                 "_LEG_VEL_BODY_NAMES", "_ADAPT_LEAD_FOOT_SCAN"}
    classes = {"PerceptiveSonicRewardsCfg", "PaperBaselineRewardsCfg", "PerceptiveSonicTerminationsCfg"}
    nodes = [node for node in tree.body if
             isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) and node.targets[0].id in constants
             or isinstance(node, ast.ClassDef) and node.name in classes]
    funcs = TeacherFunctions()
    namespace = {"configclass": configclass, "SceneEntityCfg": SceneEntityCfg,
                 "RewTerm": RewardTermCfg, "RewardTermCfg": RewardTermCfg, "DoneTerm": TerminationTermCfg,
                 "mdp": funcs, "foot_stumble_penalty": funcs.foot_stumble_penalty,
                 "foot_swept_clearance_penalty": funcs.foot_swept_clearance_penalty}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), namespace)
    return namespace["PaperBaselineRewardsCfg"](), namespace["PerceptiveSonicTerminationsCfg"]()
