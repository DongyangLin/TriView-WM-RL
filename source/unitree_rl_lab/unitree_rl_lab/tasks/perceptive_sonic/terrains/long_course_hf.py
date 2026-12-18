"""Long bidirectional stair / slope courses for PECP forward locomotion.

Stock Isaac Lab pyramid stairs/slopes reverse travel direction with reset pose.
These 1-D height profiles keep a flat central spawn pad and repeat

    up → landing → down → landing

in both ±x directions so either facing still starts on the same pad.  The
mixed-aspect generator assigns these courses their native 18 x 1.2 m tile, so
the profile is extruded across the entire strip.  Mesh conversion
(``long_course._long_course_to_mesh``) keeps the zero rim + ``move_y`` side
walls, but skips ``move_corners`` so ascending edges stay flush like descent.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def _course_profile(
    difficulty: float, cfg: Any, *, randomize: bool
) -> np.ndarray:
    """Return a 1-D outward-symmetric up/landing/down stair profile.

    Only whole ``up → landing → down → landing`` cycles are emitted.  A partial
    flight at the tile edge used to leave a truncated peak; when curriculum rows
    abut, that seam repeated every ~2 modules as a mid-platform gap.
    """
    cells_x = max(1, int(round(cfg.size[0] / cfg.horizontal_scale)))
    max_rise_m = cfg.step_height_range[0] + difficulty * (
        cfg.step_height_range[1] - cfg.step_height_range[0]
    )
    max_rise = max(1, int(np.floor(max_rise_m / cfg.vertical_scale + 1.0e-9)))
    min_rise = max(1, int(np.ceil(float(getattr(cfg, "min_step_height_ratio", 0.65)) * max_rise)))
    fixed_tread = max(1, int(round(cfg.step_width / cfg.horizontal_scale)))
    width_range = getattr(cfg, "step_width_range", (cfg.step_width, cfg.step_width))
    min_tread = max(1, int(np.ceil(width_range[0] / cfg.horizontal_scale)))
    max_tread = max(min_tread, int(np.floor(width_range[1] / cfg.horizontal_scale)))
    landing = max(1, int(round(cfg.landing_width / cfg.horizontal_scale)))
    steps_per_flight = int(getattr(cfg, "steps_per_flight", 6))
    # Worst-case cells for one closed cycle (randomize uses max tread).
    tread_budget = max_tread if randomize else fixed_tread
    cycle_cells = 2 * (steps_per_flight * tread_budget + landing)

    profile = np.zeros(cells_x, dtype=np.int32)
    centre = cells_x // 2
    half_spawn = max(1, int(round(0.5 * cfg.spawn_platform_width / cfg.horizontal_scale)))
    pos = min(cells_x, centre + half_spawn)
    height = 0
    phase = 0  # 0: up, 1: landing, 2: down, 3: landing

    while pos < cells_x:
        if phase == 0 and pos + cycle_cells > cells_x:
            # Not enough room for another complete pyramid — stay flat to the edge.
            break
        if phase in (0, 2):
            direction = 1 if phase == 0 else -1
            for _ in range(steps_per_flight):
                if pos >= cells_x:
                    break
                tread = (
                    int(np.random.randint(min_tread, max_tread + 1))
                    if randomize
                    else fixed_tread
                )
                rise = (
                    int(np.random.randint(min_rise, max_rise + 1))
                    if randomize
                    else max_rise
                )
                height = max(0, height + direction * rise)
                stop = min(cells_x, pos + tread)
                profile[pos:stop] = height
                pos = stop
        else:
            stop = min(cells_x, pos + landing)
            profile[pos:stop] = height
            pos = stop
        phase = (phase + 1) % 4

    for offset in range(1, centre + 1):
        right = centre + offset
        left = centre - offset
        if right < cells_x and left >= 0:
            profile[left] = profile[right]
    profile[max(0, centre - half_spawn) : min(cells_x, centre + half_spawn)] = 0
    return profile


def _outward_profile(cells_x: int, cfg: Any, fill_outward) -> np.ndarray:
    """Build a profile from a central flat pad and mirror it about x=0."""
    profile = np.zeros(cells_x, dtype=np.int32)
    centre = cells_x // 2
    half_spawn = max(1, int(round(0.5 * cfg.spawn_platform_width / cfg.horizontal_scale)))
    fill_outward(profile, min(cells_x, centre + half_spawn))
    for offset in range(1, centre + 1):
        right, left = centre + offset, centre - offset
        if right < cells_x and left >= 0:
            profile[left] = profile[right]
    profile[max(0, centre - half_spawn) : min(cells_x, centre + half_spawn)] = 0
    return profile


def _strip_height_field(profile: np.ndarray, cfg: Any) -> np.ndarray:
    """Extrude a longitudinal profile across the native strip width."""
    cells_y = max(1, int(round(cfg.size[1] / cfg.horizontal_scale)))
    return np.repeat(profile[:, None], cells_y, axis=1).astype(np.int16)


def long_stair_course_height_field(difficulty: float, cfg: Any) -> np.ndarray:
    profile = _course_profile(difficulty, cfg, randomize=False)
    return _strip_height_field(profile, cfg)


def long_slope_course_height_field(difficulty: float, cfg: Any) -> np.ndarray:
    cells_x = max(1, int(round(cfg.size[0] / cfg.horizontal_scale)))
    slope = cfg.slope_range[0] + difficulty * (cfg.slope_range[1] - cfg.slope_range[0])
    run = max(1, int(round(float(getattr(cfg, "slope_run", 2.5)) / cfg.horizontal_scale)))
    landing = max(1, int(round(cfg.landing_width / cfg.horizontal_scale)))
    cycle_cells = 2 * (run + landing)

    def fill(profile: np.ndarray, pos: int):
        height = 0.0
        phase = 0
        while pos < len(profile):
            if phase == 0 and pos + cycle_cells > len(profile):
                break
            if phase in (0, 2):
                sign = 1.0 if phase == 0 else -1.0
                for _ in range(run):
                    if pos >= len(profile):
                        return
                    height = max(0.0, height + sign * slope * cfg.horizontal_scale)
                    profile[pos] = int(round(height / cfg.vertical_scale))
                    pos += 1
            else:
                stop = min(len(profile), pos + landing)
                profile[pos:stop] = int(round(height / cfg.vertical_scale))
                pos = stop
            phase = (phase + 1) % 4

    profile = _outward_profile(cells_x, cfg, fill)
    return _strip_height_field(profile, cfg)
