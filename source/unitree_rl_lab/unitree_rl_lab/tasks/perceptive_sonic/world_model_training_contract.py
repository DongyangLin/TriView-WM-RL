# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Read Teacher F event/observation declarations without importing legacy Kit."""
import ast
from pathlib import Path
import hashlib


def teacher_f_training_contract():
    path = Path(__file__).with_name('perceptive_sonic_env_cfg.py')
    source = path.read_text()
    tree = ast.parse(source)
    velocity = next(ast.literal_eval(n.value) for n in tree.body if isinstance(n, ast.Assign)
                    and isinstance(n.targets[0], ast.Name) and n.targets[0].id == '_VELOCITY_RANGE')
    def value(node):
        if isinstance(node, ast.Name) and node.id == '_VELOCITY_RANGE':
            return velocity
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == 'SceneEntityCfg':
            return {'name': ast.literal_eval(node.args[0]), **{k.arg: value(k.value) for k in node.keywords}}
        if isinstance(node, ast.Dict):
            return {value(k): value(v) for k,v in zip(node.keys,node.values)}
        return ast.literal_eval(node)
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PerceptiveSonicEventCfg')
    events = {}
    for term in cls.body:
        if isinstance(term, ast.Assign) and isinstance(term.value, ast.Call):
            params = {k.arg: value(k.value) for k in term.value.keywords if k.arg != 'func'}
            events[term.targets[0].id] = params
    obs = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'PerceptiveSonicObservationsCfg')
    noises = {}
    for name in ('PolicyCfg', 'MotionRefG1Cfg'):
        cls = next(n for n in obs.body if isinstance(n, ast.ClassDef) and n.name == name)
        noises[name] = {}
        for term in cls.body:
            if isinstance(term, ast.Assign) and isinstance(term.value, ast.Call):
                noise = next((k.value for k in term.value.keywords if k.arg == 'noise'), None)
                if isinstance(noise, ast.Call):
                    bounds = {k.arg: value(k.value) for k in noise.keywords}
                    noises[name][term.targets[0].id] = (bounds['n_min'], bounds['n_max'])
    height_cls = next(n for n in obs.body if isinstance(n,ast.ClassDef) and n.name=='TeacherPerceptionCfg')
    height_call = next(n.value for n in height_cls.body if isinstance(n,ast.Assign) and n.targets[0].id=='height_scan')
    height_clip = next(value(k.value) for k in height_call.keywords if k.arg=='clip')
    from .world_model_numerics import STATE_ABS_LIMIT, ACCELERATION_ABS_LIMIT, DATA_ABS_LIMIT
    return {'wm_randomization_profile':'supermimic_xi33_v7','wm_push_enabled':False,'numerical_data_abs_limit':DATA_ABS_LIMIT,'numerical_state_abs_limit':STATE_ABS_LIMIT,'numerical_acceleration_abs_limit':ACCELERATION_ABS_LIMIT,'events': events, 'noise': noises, 'source_sha256': hashlib.sha256(source.encode()).hexdigest(),
            'profile': 'Paper_baseline1EnvCfg', 'height_clip': height_clip, 'height_offset': .5}
