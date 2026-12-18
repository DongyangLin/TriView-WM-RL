# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Exact per-step learned reward ranges from unchanged resolved Teacher terms."""
from rsl_rl.world_model_teacher.compact_model import COMPACT_LEARNED_TERMS,POSITIVE_LEARNED_TERMS


def learned_reward_ranges(env):
    ranges={name:[None,0.] for name in COMPACT_LEARNED_TERMS}
    for name in POSITIVE_LEARNED_TERMS:
        ranges[name]=[0.,env.reward_manager.get_term_cfg(name).weight*env.step_dt]
    for name in ('undesired_contacts','foot_stumble','unsupported_touchdown'):
        cfg=env.reward_manager.get_term_cfg(name);ids=cfg.params['sensor_cfg'].body_ids
        count=len(range(len(env.native_scene['robot'].body_names))[ids]) if isinstance(ids,slice) else len(ids)
        ranges[name]=[cfg.weight*env.step_dt*count,0.]
    cfg=env.reward_manager.get_term_cfg('foot_slip')
    ranges['foot_slip']=[cfg.weight*env.step_dt*cfg.params.get('max_penalty',1.),0.]
    return ranges
