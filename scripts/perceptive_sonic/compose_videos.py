"""Compose Student RGB + depth PiP (top-right, ~10% frame area).

Typical Student record layout::

    .../success/<motion>/L4/pyramid_stairs/00_....mp4
    .../success/<motion>/L4/pyramid_stairs/00_...._depth.mp4

Examples::

    # Single pair (depth auto = rgb with ``_depth`` before ``.mp4``)
    python scripts/perceptive_sonic/compose_videos.py \\
      --rgb .../00_m0000_L4_pyramid_stairs_T3_....mp4

    # Explicit paths
    python scripts/perceptive_sonic/compose_videos.py \\
      --rgb a.mp4 --depth a_depth.mp4 --out a_with_depth.mp4

    # Batch a record tree
    python scripts/perceptive_sonic/compose_videos.py \\
      --dir logs/rsl_rl/.../videos/tok5_L4_pyramid_arc_jog
"""

from __future__ import annotations
import argparse
import os
import pathlib
import sys


def _resize_rgb(frame, tw: int, th: int):
    """Resize HxWx3 uint8 to th x tw."""
    try:
        import cv2

        return cv2.resize(frame, (tw, th), interpolation=cv2.INTER_AREA)
    except Exception:
        import numpy as np

        h, w = frame.shape[:2]
        ys = np.linspace(0, h - 1, th).astype(np.int32)
        xs = np.linspace(0, w - 1, tw).astype(np.int32)
        return frame[ys][:, xs]


def _pip_size(fw: int, fh: int, area_frac: float, depth_aspect: float) -> tuple[int, int]:
    """Return (pip_w, pip_h) so pip area ≈ area_frac * frame area, keep depth aspect."""
    target_area = max(1.0, float(area_frac) * float(fw) * float(fh))
    pip_h = int(round((target_area / max(depth_aspect, 1e-06)) ** 0.5))
    pip_w = int(round(pip_h * depth_aspect))
    pip_w = max(16, min(pip_w, fw - 4))
    pip_h = max(16, min(pip_h, fh - 4))
    return (pip_w, pip_h)


def _default_depth_path(rgb_path: pathlib.Path) -> pathlib.Path:
    if rgb_path.stem.endswith("_depth"):
        raise ValueError(f"RGB path looks like a depth video already: {rgb_path}")
    return rgb_path.with_name(f"{rgb_path.stem}_depth{rgb_path.suffix}")


def _default_out_path(rgb_path: pathlib.Path) -> pathlib.Path:
    return rgb_path.with_name(f"{rgb_path.stem}_with_depth{rgb_path.suffix}")


def compose_pair(
    rgb_path: pathlib.Path,
    depth_path: pathlib.Path,
    out_path: pathlib.Path,
    *,
    area_frac: float = 0.1,
    margin: int = 12,
    border: int = 2,
    fps: float | None = None,
) -> pathlib.Path:
    import imageio.v2 as imageio
    import numpy as np

    rgb_reader = imageio.get_reader(rgb_path)
    depth_reader = imageio.get_reader(depth_path)
    rgb_meta = rgb_reader.get_meta_data()
    depth_meta = depth_reader.get_meta_data()
    out_fps = float(fps if fps is not None else rgb_meta.get("fps", 50.0) or 50.0)
    rgb_frames = rgb_reader.count_frames()
    depth_frames = depth_reader.count_frames()
    n_rgb = int(rgb_frames) if rgb_frames not in (None, float("inf")) and rgb_frames > 0 else None
    n_dep = (
        int(depth_frames) if depth_frames not in (None, float("inf")) and depth_frames > 0 else None
    )
    first_rgb = np.asarray(rgb_reader.get_data(0))
    first_dep = np.asarray(depth_reader.get_data(0))
    if first_rgb.ndim != 3 or first_rgb.shape[-1] < 3:
        raise ValueError(f"Unexpected RGB frame shape {first_rgb.shape} in {rgb_path}")
    if first_dep.ndim == 2:
        first_dep = np.stack([first_dep] * 3, axis=-1)
    if first_dep.ndim != 3:
        raise ValueError(f"Unexpected depth frame shape {first_dep.shape} in {depth_path}")
    fh, fw = (int(first_rgb.shape[0]), int(first_rgb.shape[1]))
    dh, dw = (int(first_dep.shape[0]), int(first_dep.shape[1]))
    depth_aspect = float(dw) / float(max(dh, 1))
    pip_w, pip_h = _pip_size(fw, fh, area_frac, depth_aspect)
    x1 = max(0, fw - margin - pip_w)
    y1 = max(0, margin)
    x2, y2 = (x1 + pip_w, y1 + pip_h)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        out_path, fps=out_fps, codec="libx264", quality=8, macro_block_size=1
    )
    written = 0
    i = 0
    try:
        while True:
            try:
                rgb = np.asarray(rgb_reader.get_data(i))
            except IndexError:
                break
            try:
                dep = np.asarray(depth_reader.get_data(min(i, n_dep - 1 if n_dep else i)))
            except IndexError:
                dep = np.asarray(depth_reader.get_data(max(0, i - 1))) if i > 0 else first_dep
            if rgb.ndim != 3:
                break
            frame = rgb[..., :3].copy()
            if dep.ndim == 2:
                dep = np.stack([dep] * 3, axis=-1)
            dep = dep[..., :3]
            pip = _resize_rgb(dep, pip_w, pip_h)
            if border > 0:
                b = int(border)
                frame[max(0, y1 - b) : min(fh, y2 + b), max(0, x1 - b) : min(fw, x2 + b)] = 255
            frame[y1:y2, x1:x2] = pip
            writer.append_data(frame.astype(np.uint8))
            written += 1
            i += 1
            if n_rgb is not None and i >= n_rgb:
                break
    finally:
        writer.close()
        rgb_reader.close()
        depth_reader.close()
    actual_area = pip_w * pip_h / float(fw * fh)
    print(
        f"[compose] {rgb_path.name} + depth → {out_path} | frames={written} fps={out_fps:.1f} pip={pip_w}x{pip_h} area={actual_area:.1%} margin={margin}"
    )
    return out_path


def _discover_pairs(root: pathlib.Path) -> list[tuple[pathlib.Path, pathlib.Path]]:
    pairs: list[tuple[pathlib.Path, pathlib.Path]] = []
    for rgb in sorted(root.rglob("*.mp4")):
        if rgb.stem.endswith("_depth") or rgb.stem.endswith("_with_depth"):
            continue
        depth = _default_depth_path(rgb)
        if depth.is_file():
            pairs.append((rgb, depth))
    return pairs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--rgb", type=pathlib.Path, help="RGB mp4 path")
    parser.add_argument(
        "--depth", type=pathlib.Path, default=None, help="Depth mp4 (default: <rgb>_depth.mp4)"
    )
    parser.add_argument(
        "--out", type=pathlib.Path, default=None, help="Output mp4 (default: <rgb>_with_depth.mp4)"
    )
    parser.add_argument(
        "--dir",
        type=pathlib.Path,
        default=None,
        help="Recursively compose every RGB/depth pair under this directory",
    )
    parser.add_argument(
        "--area_frac",
        type=float,
        default=0.1,
        help="PiP area as a fraction of the full frame (default 0.10 ≈ 10%%)",
    )
    parser.add_argument(
        "--margin", type=int, default=12, help="Inset from top/right edges in pixels"
    )
    parser.add_argument(
        "--border", type=int, default=2, help="White border around PiP (0 to disable)"
    )
    parser.add_argument(
        "--fps", type=float, default=None, help="Override output FPS (default: RGB fps)"
    )
    args = parser.parse_args(argv)
    if args.dir is None and args.rgb is None:
        parser.error("Provide --rgb or --dir")
    if args.area_frac <= 0 or args.area_frac >= 1:
        parser.error("--area_frac must be in (0, 1)")
    jobs: list[tuple[pathlib.Path, pathlib.Path, pathlib.Path]] = []
    if args.dir is not None:
        root = args.dir.resolve()
        if not root.is_dir():
            print(f"[compose] not a directory: {root}", file=sys.stderr)
            return 2
        for rgb, depth in _discover_pairs(root):
            jobs.append((rgb, depth, _default_out_path(rgb)))
        if not jobs:
            print(f"[compose] no RGB/_depth pairs under {root}", file=sys.stderr)
            return 1
    else:
        rgb = args.rgb.resolve()
        depth = (args.depth or _default_depth_path(rgb)).resolve()
        out = (args.out or _default_out_path(rgb)).resolve()
        if not rgb.is_file():
            print(f"[compose] missing RGB: {rgb}", file=sys.stderr)
            return 2
        if not depth.is_file():
            print(f"[compose] missing depth: {depth}", file=sys.stderr)
            return 2
        jobs.append((rgb, depth, out))
    for rgb, depth, out in jobs:
        compose_pair(
            rgb,
            depth,
            out,
            area_frac=float(args.area_frac),
            margin=int(args.margin),
            border=int(args.border),
            fps=args.fps,
        )
    print(f"[compose] done ({len(jobs)} video(s))")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
