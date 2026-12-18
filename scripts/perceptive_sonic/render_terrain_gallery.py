"""Render reproducible, robot-free terrain illustrations in Isaac Lab."""
import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--out-dir', type=Path, required=True)
parser.add_argument('--level', type=int, default=6)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--width', type=int, default=2000)
parser.add_argument('--height', type=int, default=1600)
parser.add_argument('--warmup', type=int, default=40)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
launcher = AppLauncher(args)
app = launcher.app

import json
import numpy as np
import torch
from PIL import Image
import isaaclab.sim as sim_utils
from isaaclab.sensors import Camera, CameraCfg
from isaaclab.terrains import TerrainGenerator, TerrainGeneratorCfg
from isaaclab.terrains.utils import create_prim_from_mesh
from unitree_rl_lab.tasks.perceptive_sonic.terrain_cfg import _square_sub_terrains, _strip_sub_terrains


def main():
    if not 0 <= args.level < 12:
        raise ValueError('Level must be in [0, 11]')
    args.out_dir.mkdir(parents=True, exist_ok=True)
    difficulty = (args.level + 0.5) / 12
    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(dt=1/50, device=args.device))
    light = sim_utils.DomeLightCfg(intensity=200, color=(1., 1., 1.))
    light.func('/World/Dome', light)
    sun = sim_utils.DistantLightCfg(intensity=1500, angle=0.6, color=(1., 0.97, 0.93))
    sun.func('/World/Sun', sun, orientation=(0.8805, 0.2798, -0.3647, -0.1159))
    material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.28, 0.30, 0.32), roughness=0.9, metallic=0.)
    configs = _square_sub_terrains(include_random_stairs=True, obstacle_terrain_name='discrete_obstacles')
    configs.update(_strip_sub_terrains())
    names = ['flat', 'pyramid_stairs', 'inverse_pyramid_stairs', 'rough',
             'rough_pyramid_slope', 'random_grid', 'discrete_obstacles',
             'random_inverse_pyramid_stairs',
             'long_stair_course', 'long_slope_course']
    labels = ['Flat', 'Stair descent', 'Stair ascent', 'Rough terrain', 'Slope',
              'Random grid', 'Discrete obstacles',
              'Random stair ascent', 'Long stairs', 'Long slope']
    records = []
    for i, name in enumerate(names):
        size = (18., 1.2) if name.startswith('long_') else (10., 10.)
        cfg = configs[name].copy()
        cfg.proportion = 1.
        generator_cfg = TerrainGeneratorCfg(seed=args.seed, size=size, num_rows=1, num_cols=1,
            border_width=0., curriculum=False, difficulty_range=(difficulty, difficulty),
            horizontal_scale=0.1, vertical_scale=0.005, slope_threshold=0.75,
            color_scheme='none', use_cache=False, sub_terrains={name:cfg})
        generator = TerrainGenerator(generator_cfg, device=args.device)
        mesh = generator.terrain_mesh.copy()
        center = (mesh.bounds[0] + mesh.bounds[1])/2
        offset = np.array([i*60., 0., 0.])
        mesh.apply_translation(offset)
        create_prim_from_mesh(f'/World/Terrain_{name}', mesh, visual_material=material)
        records.append(dict(name=name, label=labels[i], level=args.level, difficulty=difficulty,
            seed=args.seed, size_m=size, bounds=mesh.bounds.tolist(), center=(center+offset).tolist(),
            terrain_config=cfg.to_dict(), vertices=len(mesh.vertices), faces=len(mesh.faces)))
    camera = Camera(CameraCfg(prim_path='/World/Camera', width=args.width, height=args.height,
        update_period=0., data_types=['rgb'], spawn=sim_utils.PinholeCameraCfg(
            focal_length=44., horizontal_aperture=36., clipping_range=(0.1, 1000.))))
    sim.reset()
    for record in records:
        center = np.array(record['center'])
        strip = record['name'].startswith('long_')
        eye = center + np.array([8., -10., 11.] if not strip else [4., -5., 6.])
        target = center.copy()
        camera.set_world_poses_from_view(torch.tensor([eye.tolist()], device=args.device),
                                         torch.tensor([target.tolist()], device=args.device))
        for _ in range(args.warmup):
            sim.render()
            camera.update(1/50, force_recompute=True)
        rgb = camera.data.output['rgb'][0, ..., :3].cpu().numpy()
        filename = f"L{args.level}_{record['name']}.png"
        Image.fromarray(rgb).save(args.out_dir/filename)
        record.update(image=filename, camera_eye=eye.tolist(), camera_target=target.tolist())
        print(f'[terrain-gallery] saved {filename}', flush=True)
    def serialize(obj):
        if isinstance(obj, np.ndarray): return obj.tolist()
        if callable(obj): return f'{obj.__module__}:{obj.__name__}'
        return str(obj)
    (args.out_dir/'manifest.json').write_text(json.dumps(dict(level_convention='zero-based curriculum row; midpoint of its difficulty interval',
        source='IsaacLab native renderer + repository unseen evaluation terrain configuration',
        resolution=[args.width,args.height], terrains=records), indent=2, default=serialize)+'\n')

try:
    main()
finally:
    app.close(wait_for_replicator=False, skip_cleanup=True)
