"""Render G1 reference contacts or human SMPL mesh videos."""

from __future__ import annotations
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import argparse
import hashlib
import importlib.util
import json
import multiprocessing
import os
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path
import cv2
import imageio.v2 as imageio
import joblib

os.environ.setdefault("MUJOCO_GL", "egl")
import mujoco
import numpy as np
import torch
from omegaconf import OmegaConf
from smplx import SMPLX

os.environ.setdefault("MUJOCO_GL", "egl")
REPO_ROOT = Path(__file__).resolve().parents[2]
CONTACT_MODULE_PATH = (
    REPO_ROOT
    / "source/unitree_rl_lab/unitree_rl_lab/tasks/perceptive_sonic/mdp/sonic/reference_contact_events.py"
)
CONTACT_SPEC = importlib.util.spec_from_file_location(
    "perceptive_sonic_reference_contact_render", CONTACT_MODULE_PATH
)
if CONTACT_SPEC is None or CONTACT_SPEC.loader is None:
    raise ImportError(f"cannot load {CONTACT_MODULE_PATH}")
CONTACT_MODULE = importlib.util.module_from_spec(CONTACT_SPEC)
sys.modules[CONTACT_SPEC.name] = CONTACT_MODULE
CONTACT_SPEC.loader.exec_module(CONTACT_MODULE)
ReferenceContactEvents = CONTACT_MODULE.ReferenceContactEvents
DEFAULT_LIBRARY = Path(
    "~/ws_build_0001/combined_motion_foot_support_no_slow_no_net_split_seed42_v3"
)
DEFAULT_GEAR_ROOT = Path("~/ws_build_0001/GRAIL/imports/SONIC")
DEFAULT_MJCF = (
    DEFAULT_GEAR_ROOT / "gear_sonic/data/assets/robot_description/mjcf/g1_29dof_rev_1_0.xml"
)
LEFT_RGB = np.array([0.1, 0.38, 1.0, 1.0], dtype=np.float32)
RIGHT_RGB = np.array([1.0, 0.36, 0.05, 1.0], dtype=np.float32)
TOUCHDOWN_RGB = np.array([0.1, 1.0, 0.2, 1.0], dtype=np.float32)
LIFTOFF_RGB = np.array([0.95, 0.1, 0.95, 1.0], dtype=np.float32)
_WORKER_FK = None
_WORKER_MJCF: Path | None = None
FAMILY_SELECTION_PATTERNS: dict[str, tuple[str, ...]] = {
    "asymmetric_injured": (
        "injured_l|inj_left|left_leg",
        "injured_r|inj_right|right_leg",
        "injured_torso|inj_torso",
        "injured|asym|limp",
    ),
    "grail_terrain": ("slope", "stair", "curb", "rough|cobble|stone"),
    "low_crouched": ("crouch", "low_height|low_walk", "stoop|squat", "crouch|low"),
    "normal_walk_jog_run": ("run", "jog", "walk", "neutral|street|walk"),
    "obstacle_stair": ("obstacle", "going_up|up_stair", "going_down|down_stair", "stair|step"),
    "sideways_backward": ("backward", "sideway_090", "sideway_045|sideway_135", "sideway|strafe"),
    "simple_jump_hop_leap": ("hop", "leap", "broad_jump|long_jump", "jump"),
    "speed_stride_variation": (
        "sprint|moderate_speed_running|sprint_run",
        "brisk|fast",
        "very_slow|slow",
        "pace|stride",
    ),
    "turning_curved": ("arc", "turn_walk", "turn_jog|turn_run", "turn|spin|curve"),
}


@dataclass(frozen=True)
class Selection:
    family: str
    family_index: int
    key: str
    source_path: Path
    sidecar_path: Path
    target_frames: int
    confidence: float
    ambiguous_events: int


def _extract_payload(data: object) -> dict:
    if not isinstance(data, dict) or not data:
        raise ValueError("motion PKL is empty or not a dict")
    if "pose_aa" in data and "root_trans_offset" in data:
        return data
    if len(data) != 1:
        raise ValueError("motion PKL outer dict is ambiguous")
    payload = next(iter(data.values()))
    if not isinstance(payload, dict):
        raise ValueError("motion payload is not a dict")
    return payload


def _safe_filename(family: str, index: int, key: str) -> str:
    readable = re.sub("[^A-Za-z0-9_.-]+", "_", key).strip("_")[:88]
    digest = hashlib.sha1(key.encode("utf-8")).hexdigest()[:8]
    return f"{family}__{index:02d}__{readable}__{digest}.mp4"


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _select_motions(
    split_root: Path,
    *,
    per_family: int,
    preferred_duration_s: float,
    max_source_duration_s: float,
    excluded_keys: set[str] | None = None,
) -> list[Selection]:
    excluded_keys = excluded_keys or set()
    family_manifest = _load_json(split_root / "motion_family_manifest.json")
    contact_manifest = _load_json(split_root / "reference_contact_events_manifest_v1.json")
    families = family_manifest["records"]
    contact_records = contact_manifest["records"]
    grouped: dict[str, list[tuple[float, str, dict]]] = defaultdict(list)
    for key, family_record in families.items():
        if key in excluded_keys:
            continue
        record = contact_records.get(key)
        if record is None:
            continue
        duration = float(record["target_frames"]) / float(record["target_fps"])
        total_events = int(record["left_flight_events"]) + int(record["right_flight_events"])
        has_both_feet = (
            min(int(record["left_flight_events"]), int(record["right_flight_events"])) > 0
        )
        duration_penalty = abs(duration - preferred_duration_s) / preferred_duration_s
        too_long_penalty = max(0.0, duration - max_source_duration_s) * 0.1
        score = (
            3.0 * float(has_both_feet)
            + 2.0 * float(record["mean_event_confidence"])
            - 0.3 * int(record["ambiguous_flight_events"])
            - 0.35 * int(record["low_confidence_flight_events"])
            - 0.12 * duration_penalty
            - too_long_penalty
            + 0.01 * min(total_events, 20)
        )
        grouped[str(family_record.get("family", "unknown"))].append((score, key, record))
    selections: list[Selection] = []
    for family in sorted(grouped):
        candidates = sorted(grouped[family], key=lambda item: (-item[0], item[1]))
        picked: list[tuple[float, str, dict]] = []
        roots: set[str] = set()
        for pattern in FAMILY_SELECTION_PATTERNS.get(family, ()):
            for candidate in candidates:
                root = re.sub("_M$", "", candidate[1])
                if root in roots or not re.search(pattern, candidate[1], re.IGNORECASE):
                    continue
                picked.append(candidate)
                roots.add(root)
                break
            if len(picked) == per_family:
                break
        for candidate in candidates:
            if len(picked) >= per_family:
                break
            root = re.sub("_M$", "", candidate[1])
            if root in roots:
                continue
            picked.append(candidate)
            roots.add(root)
        if len(picked) < per_family:
            raise RuntimeError(f"family {family!r} has only {len(picked)} selectable motions")
        for index, (_, key, record) in enumerate(picked, 1):
            selections.append(
                Selection(
                    family=family,
                    family_index=index,
                    key=key,
                    source_path=Path(record["source_path"]),
                    sidecar_path=Path(record["sidecar_path"]),
                    target_frames=int(record["target_frames"]),
                    confidence=float(record["mean_event_confidence"]),
                    ambiguous_events=int(record["ambiguous_flight_events"]),
                )
            )
    return selections


def _preflight_selections(
    selections: list[Selection], fk, mjcf: Path
) -> tuple[list[str], dict[str, float]]:
    """Reject motions whose scalar MuJoCo pose cannot reproduce contact FK."""
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    data = mujoco.MjData(model)
    rejected = []
    alignment_errors = {}
    for selection in selections:
        payload = _extract_payload(joblib.load(selection.source_path))
        labels = ReferenceContactEvents(
            selection.sidecar_path, expected_frames=selection.target_frames
        ).arrays
        qpos = _motion_qpos(payload, fk, float(labels["fps"]))
        try:
            alignment_errors[selection.key] = _validate_pose_alignment(
                model, data, qpos, labels["sole_points_w"]
            )
        except ValueError as exc:
            print(
                f"[contact-render] preflight reject family={selection.family} key={selection.key}: {exc}",
                flush=True,
            )
            rejected.append(selection.key)
    return (rejected, alignment_errors)


def _make_fk(gear_root: Path, mjcf: Path):
    if str(gear_root) not in sys.path:
        sys.path.insert(0, str(gear_root))
    from gear_sonic.utils.motion_lib.torch_humanoid_batch import Humanoid_Batch

    cfg = OmegaConf.create(
        {
            "asset": {"assetRoot": str(mjcf.parent) + "/", "assetFileName": mjcf.name},
            "extend_config": [],
        }
    )
    return Humanoid_Batch(cfg, device=torch.device("cpu"))


def _motion_qpos(payload: dict, fk, target_fps: float) -> np.ndarray:
    pose = np.asarray(payload["pose_aa"], dtype=np.float32)
    trans = np.asarray(payload["root_trans_offset"], dtype=np.float32)
    source_fps = float(payload.get("fps", 30.0))
    with torch.no_grad():
        result = fk.fk_batch(
            torch.from_numpy(pose)[None],
            torch.from_numpy(trans)[None],
            return_full=True,
            fps=source_fps,
            target_fps=target_fps,
            interpolate_data=True,
            use_parallel_fk=False,
        )
    root_xyzw = result.local_rotation[0, :, 0].cpu().numpy()
    dof = result.dof_pos[0].cpu().numpy()
    qpos = np.empty((len(dof), 7 + dof.shape[1]), dtype=np.float64)
    qpos[:, :3] = result.global_translation[0, :, 0].cpu().numpy()
    qpos[:, 3:7] = root_xyzw[:, [3, 0, 1, 2]]
    qpos[:, 7:] = dof
    return qpos


def _contact_anchors(arrays: dict[str, np.ndarray]) -> np.ndarray:
    frames = int(arrays["num_frames"])
    anchors = np.full((frames, 2, 3), np.nan, dtype=np.float32)
    for index, foot in enumerate(arrays["contact_interval_foot"]):
        start = int(arrays["contact_interval_start"][index])
        end = int(arrays["contact_interval_end"][index])
        anchors[start:end, int(foot)] = arrays["contact_interval_point_w"][index]
    return anchors


def _append_sphere(
    scene: mujoco.MjvScene, position: np.ndarray, radius: float, rgba: np.ndarray
) -> None:
    if scene.ngeom >= scene.maxgeom:
        raise RuntimeError("MuJoCo render scene geom capacity exhausted")
    geom = scene.geoms[scene.ngeom]
    mujoco.mjv_initGeom(
        geom,
        mujoco.mjtGeom.mjGEOM_SPHERE,
        np.array([radius, radius, radius], dtype=np.float64),
        np.asarray(position, dtype=np.float64),
        np.eye(3, dtype=np.float64).reshape(-1),
        np.asarray(rgba, dtype=np.float32),
    )
    geom.category = mujoco.mjtCatBit.mjCAT_DECOR
    scene.ngeom += 1


def _annotate(
    image: np.ndarray,
    selection: Selection,
    frame: int,
    frames: int,
    fps: float,
    contact: np.ndarray,
    boundary: str | None,
    event_confidence: float | None,
) -> np.ndarray:
    output = np.ascontiguousarray(image.copy())
    overlay = output.copy()
    cv2.rectangle(overlay, (0, 0), (output.shape[1], 78), (8, 8, 8), -1)
    cv2.rectangle(
        overlay, (0, output.shape[0] - 42), (output.shape[1], output.shape[0]), (8, 8, 8), -1
    )
    cv2.addWeighted(overlay, 0.72, output, 0.28, 0, output)
    key_label = selection.key
    if len(key_label) > 105:
        key_label = key_label[:102] + "..."
    cv2.putText(
        output,
        f"{selection.family}  sample {selection.family_index}/4",
        (14, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.62,
        (245, 245, 245),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        output, key_label, (14, 51), cv2.FONT_HERSHEY_SIMPLEX, 0.39, (210, 210, 210), 1, cv2.LINE_AA
    )
    state = f"t={frame / fps:5.2f}s  frame={frame:04d}/{frames - 1:04d}  L={('CONTACT' if contact[0] else 'FLIGHT')}  R={('CONTACT' if contact[1] else 'FLIGHT')}"
    if boundary:
        state += f"  {boundary}"
    if event_confidence is not None:
        state += f"  event_q={event_confidence:.2f}"
    cv2.putText(
        output, state, (14, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.43, (235, 235, 235), 1, cv2.LINE_AA
    )
    legend = (
        "BLUE: left contact   ORANGE: right contact   GREEN: touchdown/target   MAGENTA: liftoff"
    )
    cv2.putText(
        output,
        legend,
        (14, output.shape[0] - 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.42,
        (235, 235, 235),
        1,
        cv2.LINE_AA,
    )
    return output


def _validate_pose_alignment(
    model: mujoco.MjModel, data: mujoco.MjData, qpos: np.ndarray, sole_points: np.ndarray
) -> float:
    body_ids = (
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link"),
        mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link"),
    )
    sole_offset = np.array([0.035, 0.0, -0.035], dtype=np.float64)
    errors = []
    for frame in sorted({0, len(qpos) // 2, len(qpos) - 1}):
        data.qpos[:] = qpos[frame]
        mujoco.mj_forward(model, data)
        for foot, body_id in enumerate(body_ids):
            predicted = data.xpos[body_id] + data.xmat[body_id].reshape(3, 3) @ sole_offset
            errors.append(np.linalg.norm(predicted - sole_points[frame, foot]))
    maximum = float(max(errors))
    if maximum > 0.002:
        raise ValueError(f"MuJoCo/FK sole alignment error {maximum:.6f} m exceeds 2 mm")
    return maximum


def _render_one(
    selection: Selection,
    *,
    fk,
    mjcf: Path,
    output_path: Path,
    width: int,
    height: int,
    max_duration_s: float | None,
    frame_stride: int,
) -> dict:
    labels = ReferenceContactEvents(
        selection.sidecar_path, expected_frames=selection.target_frames
    ).arrays
    payload = _extract_payload(joblib.load(selection.source_path))
    fps = float(labels["fps"])
    qpos = _motion_qpos(payload, fk, fps)
    if len(qpos) != selection.target_frames:
        raise ValueError(f"FK/sidecar frame mismatch: {len(qpos)} != {selection.target_frames}")
    model = mujoco.MjModel.from_xml_path(str(mjcf))
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=height, width=width, max_geom=10000)
    camera = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, camera)
    camera.azimuth = 135.0
    camera.elevation = -18.0
    camera.distance = 3.0
    alignment_error = _validate_pose_alignment(model, data, qpos, labels["sole_points_w"])
    anchors = _contact_anchors(labels)
    contact = labels["contact_mask"].astype(bool)
    liftoff_lookup = {
        (int(frame), int(foot)): int(event_id)
        for event_id, (frame, foot) in enumerate(
            zip(labels["flight_event_liftoff_frame"], labels["flight_event_foot"], strict=True)
        )
    }
    touchdown_lookup = {
        (int(frame), int(foot)): int(event_id)
        for event_id, (frame, foot) in enumerate(
            zip(labels["flight_event_touchdown_frame"], labels["flight_event_foot"], strict=True)
        )
    }
    frame_limit = len(qpos)
    if max_duration_s is not None:
        frame_limit = min(frame_limit, max(1, int(round(max_duration_s * fps))))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_name(f".{output_path.stem}.tmp.mp4")
    writer = imageio.get_writer(
        temporary_path,
        fps=fps / frame_stride,
        codec="libx264",
        quality=8,
        pixelformat="yuv420p",
        macro_block_size=None,
        ffmpeg_log_level="warning",
    )
    completed = False
    try:
        rendered_frames = list(range(0, frame_limit, frame_stride))
        for frame in rendered_frames:
            data.qpos[:] = qpos[frame]
            mujoco.mj_forward(model, data)
            root = qpos[frame, :3]
            camera.lookat[:] = root + np.array([0.0, 0.0, 0.25])
            renderer.update_scene(data, camera=camera)
            boundary_labels = []
            event_confidence = None
            for foot, base_color in enumerate((LEFT_RGB, RIGHT_RGB)):
                sole = labels["sole_points_w"][frame, foot]
                if contact[frame, foot]:
                    _append_sphere(renderer.scene, anchors[frame, foot], 0.045, base_color)
                    tracker_color = base_color.copy()
                    tracker_color[3] = 0.45
                    _append_sphere(renderer.scene, sole, 0.022, tracker_color)
                else:
                    flight_color = base_color.copy()
                    flight_color[3] = 0.75
                    _append_sphere(renderer.scene, sole, 0.03, flight_color)
                    event_id = int(labels["flight_event_id_per_frame"][frame, foot])
                    if event_id >= 0:
                        target_color = TOUCHDOWN_RGB.copy()
                        target_color[3] = 0.35
                        _append_sphere(
                            renderer.scene,
                            labels["flight_event_touchdown_pos_w"][event_id],
                            0.038,
                            target_color,
                        )
                        event_confidence = float(labels["flight_event_confidence"][event_id])
                boundary_start = max(0, frame - frame_stride + 1)
                liftoff_matches = [
                    liftoff_lookup[boundary_frame, foot]
                    for boundary_frame in range(boundary_start, frame + 1)
                    if (boundary_frame, foot) in liftoff_lookup
                ]
                touchdown_matches = [
                    touchdown_lookup[boundary_frame, foot]
                    for boundary_frame in range(boundary_start, frame + 1)
                    if (boundary_frame, foot) in touchdown_lookup
                ]
                liftoff_id = liftoff_matches[-1] if liftoff_matches else None
                if liftoff_id is not None:
                    _append_sphere(renderer.scene, sole, 0.07, LIFTOFF_RGB)
                    boundary_labels.append(f"{('L' if foot == 0 else 'R')} LIFTOFF")
                    event_confidence = float(labels["flight_event_confidence"][liftoff_id])
                touchdown_id = touchdown_matches[-1] if touchdown_matches else None
                if touchdown_id is not None:
                    _append_sphere(renderer.scene, sole, 0.07, TOUCHDOWN_RGB)
                    boundary_labels.append(f"{('L' if foot == 0 else 'R')} TOUCHDOWN")
                    event_confidence = float(labels["flight_event_confidence"][touchdown_id])
            image = renderer.render()
            image = _annotate(
                image,
                selection,
                frame,
                frame_limit,
                fps,
                contact[frame],
                " | ".join(boundary_labels) if boundary_labels else None,
                event_confidence,
            )
            writer.append_data(image)
        completed = True
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        import sys

        sys.stdout.flush()
        sys.stderr.flush()
        writer.close()
        renderer.close()
        if not completed and temporary_path.exists():
            temporary_path.unlink()
    temporary_path.replace(output_path)
    return {
        "family": selection.family,
        "family_index": selection.family_index,
        "motion_key": selection.key,
        "source_path": str(selection.source_path),
        "sidecar_path": str(selection.sidecar_path),
        "video_path": str(output_path),
        "frames": len(rendered_frames),
        "source_frames": frame_limit,
        "duration_s": frame_limit / fps,
        "fps": fps / frame_stride,
        "source_fps": fps,
        "frame_stride": frame_stride,
        "mean_event_confidence": selection.confidence,
        "ambiguous_flight_events": selection.ambiguous_events,
        "max_pose_alignment_error_m": alignment_error,
    }


def _init_render_worker(gear_root_s: str, mjcf_s: str) -> None:
    global _WORKER_FK, _WORKER_MJCF
    torch.set_num_threads(1)
    _WORKER_MJCF = Path(mjcf_s)
    _WORKER_FK = _make_fk(Path(gear_root_s), _WORKER_MJCF)


def _render_task(task: tuple[Selection, str, int, int, float | None, int]) -> dict:
    selection, output_path_s, width, height, max_duration_s, frame_stride = task
    if _WORKER_FK is None or _WORKER_MJCF is None:
        raise RuntimeError("render worker was not initialized")
    return _render_one(
        selection,
        fk=_WORKER_FK,
        mjcf=_WORKER_MJCF,
        output_path=Path(output_path_s),
        width=width,
        height=height,
        max_duration_s=max_duration_s,
        frame_stride=frame_stride,
    )


def _write_gallery(output_dir: Path, records: list[dict]) -> None:
    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped[record["family"]].append(record)
    sections = []
    for family, items in sorted(grouped.items()):
        cards = []
        for record in items:
            relative = Path(record["video_path"]).relative_to(output_dir)
            cards.append(
                "<article><video controls preload='metadata' src='{}'></video><p><b>{}</b><br>q={:.3f}, duration={:.2f}s</p></article>".format(
                    relative.as_posix(),
                    record["motion_key"],
                    record["mean_event_confidence"],
                    record["duration_s"],
                )
            )
        sections.append(f"<h2>{family}</h2><section>{''.join(cards)}</section>")
    html = (
        "<!doctype html><meta charset='utf-8'><title>Reference contact events</title><style>body{font-family:sans-serif;background:#181818;color:#eee;margin:24px}section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:18px}article{background:#252525;padding:10px;border-radius:8px}video{width:100%}p{overflow-wrap:anywhere;font-size:12px}h2{margin-top:34px}</style><h1>Reference motion contact-event videos</h1>"
        + "".join(sections)
        + "</html>"
    )
    (output_dir / "index.html").write_text(html, encoding="utf-8")


def _parse_contacts_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--split", choices=("train",), default="train")
    parser.add_argument("--gear-root", type=Path, default=DEFAULT_GEAR_ROOT)
    parser.add_argument("--mjcf", type=Path, default=DEFAULT_MJCF)
    parser.add_argument(
        "--output", type=Path, default=REPO_ROOT / "artifacts/reference_contact_event_videos"
    )
    parser.add_argument("--per-family", type=int, default=4)
    parser.add_argument("--preferred-duration-s", type=float, default=8.0)
    parser.add_argument("--max-source-duration-s", type=float, default=14.0)
    parser.add_argument(
        "--max-render-duration-s",
        type=float,
        default=None,
        help="Optional prefix cap; default renders each selected motion in full.",
    )
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--frame-stride", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, help="Smoke-test only: render first N selections")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args(argv)


def contacts_main(argv=None) -> None:
    args = _parse_contacts_args(argv)
    library = args.library.expanduser().resolve()
    split_root = library / args.split
    gear_root = args.gear_root.expanduser().resolve()
    mjcf = args.mjcf.expanduser().resolve()
    output_dir = args.output.expanduser().resolve()
    preflight_fk = _make_fk(gear_root, mjcf)
    excluded_keys: set[str] = set()
    for _ in range(20):
        selections = _select_motions(
            split_root,
            per_family=args.per_family,
            preferred_duration_s=args.preferred_duration_s,
            max_source_duration_s=args.max_source_duration_s,
            excluded_keys=excluded_keys,
        )
        rejected, alignment_errors = _preflight_selections(selections, preflight_fk, mjcf)
        if not rejected:
            break
        excluded_keys.update(rejected)
    else:
        raise RuntimeError("could not find MuJoCo/FK-aligned selections after 20 rounds")
    if args.limit is not None:
        selections = selections[: args.limit]
    output_dir.mkdir(parents=True, exist_ok=True)
    if args.frame_stride < 1:
        raise ValueError("--frame-stride must be >= 1")
    print(
        f"[contact-render] selections={len(selections)} output={output_dir} resolution={args.width}x{args.height}",
        flush=True,
    )
    records = []
    tasks = []
    for index, selection in enumerate(selections, 1):
        filename = _safe_filename(selection.family, selection.family_index, selection.key)
        output_path = output_dir / selection.family / filename
        if output_path.is_file() and args.resume:
            print(f"[contact-render] {index}/{len(selections)} existing {output_path}")
            capture = cv2.VideoCapture(str(output_path))
            video_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            video_fps = float(capture.get(cv2.CAP_PROP_FPS))
            capture.release()
            source_frames = min(
                selection.target_frames,
                int(round(args.max_render_duration_s * 50.0))
                if args.max_render_duration_s is not None
                else selection.target_frames,
            )
            records.append(
                {
                    "family": selection.family,
                    "family_index": selection.family_index,
                    "motion_key": selection.key,
                    "source_path": str(selection.source_path),
                    "sidecar_path": str(selection.sidecar_path),
                    "video_path": str(output_path),
                    "frames": video_frames,
                    "source_frames": source_frames,
                    "duration_s": video_frames / video_fps,
                    "fps": video_fps,
                    "source_fps": 50.0,
                    "frame_stride": args.frame_stride,
                    "mean_event_confidence": selection.confidence,
                    "ambiguous_flight_events": selection.ambiguous_events,
                    "max_pose_alignment_error_m": alignment_errors[selection.key],
                }
            )
            continue
        print(
            f"[contact-render] {index}/{len(selections)} {selection.family} q={selection.confidence:.3f} key={selection.key}",
            flush=True,
        )
        tasks.append(
            (
                selection,
                str(output_path),
                args.width,
                args.height,
                args.max_render_duration_s,
                args.frame_stride,
            )
        )
    with ProcessPoolExecutor(
        max_workers=max(1, args.workers),
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_init_render_worker,
        initargs=(str(gear_root), str(mjcf)),
    ) as executor:
        for completed, record in enumerate(executor.map(_render_task, tasks, chunksize=1), 1):
            records.append(record)
            print(
                f"[contact-render] wrote {completed}/{len(tasks)} {record['video_path']} frames={record['frames']} align_error={record['max_pose_alignment_error_m']:.2e}m",
                flush=True,
            )
    records.sort(key=lambda record: (record["family"], record["family_index"]))
    manifest = {
        "format_version": 1,
        "library": str(library),
        "split": args.split,
        "marker_legend": {
            "left_contact": "solid blue sphere",
            "right_contact": "solid orange sphere",
            "flight_sole": "small blue/orange moving sphere",
            "nominal_touchdown": "translucent green sphere",
            "liftoff_boundary": "magenta flash sphere",
            "touchdown_boundary": "green flash sphere",
        },
        "records": records,
    }
    (output_dir / "render_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    _write_gallery(output_dir, records)
    print(
        f"[contact-render] complete videos={len(records)} gallery={output_dir / 'index.html'}",
        flush=True,
    )


DEFAULT_MODEL_DIR = Path(
    "/opt/ci/ws0001/ws_build_0001/GRAIL/imports/GEM-SMPL/inputs/checkpoints/body_models/smplx"
)


def _quat_wxyz_to_rotvec(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float32)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True).clip(1e-08)
    q = np.where(q[:, :1] < 0.0, -q, q)
    xyz = q[:, 1:]
    sin_half = np.linalg.norm(xyz, axis=-1)
    angle = 2.0 * np.arctan2(sin_half, np.clip(q[:, 0], -1.0, 1.0))
    scale = np.divide(angle, sin_half, out=np.full_like(angle, 2.0), where=sin_half > 1e-07)
    return (xyz * scale[:, None]).astype(np.float32)


def _quat_wxyz_to_matrix(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float32)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True).clip(1e-08)
    w, x, y, z = (q[:, i] for i in range(4))
    return np.stack(
        (
            1 - 2 * (y * y + z * z),
            2 * (x * y - z * w),
            2 * (x * z + y * w),
            2 * (x * y + z * w),
            1 - 2 * (x * x + z * z),
            2 * (y * z - x * w),
            2 * (x * z - y * w),
            2 * (y * z + x * w),
            1 - 2 * (x * x + y * y),
        ),
        axis=-1,
    ).reshape(-1, 3, 3)


def _look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    forward = target - eye
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, np.array([0.0, 0.0, 1.0], dtype=np.float32))
    right /= np.linalg.norm(right)
    up = np.cross(right, forward)
    return np.stack((right, up, forward), axis=0)


def _render_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    camera_r: np.ndarray,
    camera_eye: np.ndarray,
    width: int,
    height: int,
) -> np.ndarray:
    image = np.full((height, width, 3), (235, 237, 240), dtype=np.uint8)
    for x in np.arange(-1.5, 1.51, 0.25):
        pts = np.array([[x, -1.5, 0.0], [x, 1.5, 0.0]], dtype=np.float32)
        _draw_projected_polyline(image, pts, camera_r, camera_eye, width, height, (210, 214, 220))
    for y in np.arange(-1.5, 1.51, 0.25):
        pts = np.array([[-1.5, y, 0.0], [1.5, y, 0.0]], dtype=np.float32)
        _draw_projected_polyline(image, pts, camera_r, camera_eye, width, height, (210, 214, 220))
    cam = (vertices - camera_eye) @ camera_r.T
    valid = cam[:, 2] > 0.05
    focal = 0.95 * min(width, height)
    uv = np.empty((len(vertices), 2), dtype=np.int32)
    uv[:, 0] = np.rint(width * 0.5 + focal * cam[:, 0] / np.maximum(cam[:, 2], 0.05)).astype(
        np.int32
    )
    uv[:, 1] = np.rint(height * 0.58 - focal * cam[:, 1] / np.maximum(cam[:, 2], 0.05)).astype(
        np.int32
    )
    tri_valid = valid[faces].all(axis=1)
    draw_faces = faces[tri_valid]
    tri_cam = cam[draw_faces]
    depths = tri_cam[:, :, 2].mean(axis=1)
    edge1 = tri_cam[:, 1] - tri_cam[:, 0]
    edge2 = tri_cam[:, 2] - tri_cam[:, 0]
    normals = np.cross(edge1, edge2)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True).clip(1e-08)
    light_dir = np.array([-0.25, -0.35, 0.9], dtype=np.float32)
    light_dir /= np.linalg.norm(light_dir)
    lambert = np.clip(np.abs(normals @ light_dir), 0.0, 1.0)
    order = np.argsort(depths)[::-1]
    for index in order:
        face = draw_faces[index]
        depth = depths[index]
        polygon = uv[face]
        if (
            polygon[:, 0].max() < 0
            or polygon[:, 0].min() >= width
            or polygon[:, 1].max() < 0
            or (polygon[:, 1].min() >= height)
        ):
            continue
        shade = int(np.clip(85 + 135 * lambert[index] - 8 * (depth - 3.0), 75, 225))
        cv2.fillConvexPoly(
            image, polygon, (shade, max(55, shade - 22), max(40, shade - 48)), lineType=cv2.LINE_AA
        )
    return image


def _draw_projected_polyline(image, points, camera_r, camera_eye, width, height, color) -> None:
    cam = (points - camera_eye) @ camera_r.T
    if np.any(cam[:, 2] <= 0.05):
        return
    focal = 0.95 * min(width, height)
    uv = np.column_stack(
        (width * 0.5 + focal * cam[:, 0] / cam[:, 2], height * 0.58 - focal * cam[:, 1] / cam[:, 2])
    )
    cv2.polylines(image, [np.rint(uv).astype(np.int32)], False, color, 1, cv2.LINE_AA)


def smpl_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="PICO v3 NPZ recording")
    parser.add_argument("--output", type=Path, required=True, help="MP4 output path")
    parser.add_argument("--model_dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument(
        "--fps", type=float, default=25.0, help="Output FPS; source is decimated if needed"
    )
    parser.add_argument("--width", type=int, default=720)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument(
        "--face_stride",
        type=int,
        default=1,
        help="Render every Nth face; keep 1 for a closed SMPL-X surface",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    args = parser.parse_args(argv)
    data = np.load(args.input)
    required = {"smpl_pose", "body_quat_w", "fps"}
    missing = required.difference(data.files)
    if missing:
        raise SystemExit(f"missing fields: {sorted(missing)}")
    pose = np.asarray(data["smpl_pose"], dtype=np.float32)
    quat = np.asarray(data["body_quat_w"], dtype=np.float32)
    source_fps = float(np.asarray(data["fps"]).reshape(-1)[0])
    if pose.ndim != 3 or pose.shape[1:] != (21, 3) or quat.shape != (pose.shape[0], 4):
        raise SystemExit("expected smpl_pose=(T,21,3) and body_quat_w=(T,4)")
    if not args.model_dir.joinpath("SMPLX_NEUTRAL.npz").is_file():
        raise SystemExit(f"SMPLX_NEUTRAL.npz not found in {args.model_dir}")
    stride = max(1, int(round(source_fps / args.fps)))
    frame_ids = np.arange(0, pose.shape[0], stride)
    output_fps = source_fps / stride
    body_pose = pose[frame_ids].reshape(-1, 63)
    root_mats = _quat_wxyz_to_matrix(quat[frame_ids])
    smpl_yup_to_pico_zup = np.array(
        [[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float32
    )
    faces = None
    camera_eye = np.array([3.0, 3.0, 1.8], dtype=np.float32)
    camera_r = _look_at(camera_eye, np.array([0.0, 0.0, 0.85], dtype=np.float32))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(args.output, fps=output_fps, codec="libx264", quality=8)
    try:
        for start in range(0, len(frame_ids), args.batch_size):
            end = min(start + args.batch_size, len(frame_ids))
            n = end - start
            model = SMPLX(
                str(args.model_dir), gender="neutral", use_pca=False, num_betas=10, batch_size=n
            ).eval()
            with torch.no_grad():
                out = model(
                    betas=torch.zeros(n, 10),
                    global_orient=torch.zeros(n, 3),
                    body_pose=torch.from_numpy(body_pose[start:end]),
                    left_hand_pose=torch.zeros(n, 45),
                    right_hand_pose=torch.zeros(n, 45),
                    jaw_pose=torch.zeros(n, 3),
                    leye_pose=torch.zeros(n, 3),
                    reye_pose=torch.zeros(n, 3),
                )
            if faces is None:
                faces = np.asarray(model.faces, dtype=np.int32)
                if args.face_stride > 1:
                    faces = faces[:: args.face_stride]
            for local_index, vertices in enumerate(out.vertices.numpy()):
                vertices = vertices @ smpl_yup_to_pico_zup.T
                vertices = vertices @ root_mats[start + local_index].T
                vertices[:, 2] += 0.94
                writer.append_data(
                    _render_mesh(vertices, faces, camera_r, camera_eye, args.width, args.height)
                )
            print(f"[render] {end}/{len(frame_ids)}", flush=True)
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        import sys

        sys.stdout.flush()
        sys.stderr.flush()
        writer.close()
    print(f"[render] wrote {args.output} ({len(frame_ids)} frames @ {output_fps:g} fps)")


def isaac_main(argv=None):
    import argparse
    import os
    import pathlib
    import sys
    import time
    from isaaclab.app import AppLauncher

    def _append_local_isaac_asset_root_kit_args(args_cli):
        local_asset_root = pathlib.Path(
            os.environ.get(
                "UNITREE_ISAAC_ASSET_ROOT",
                "/opt/ci/ws0001/ws_build_0001/isaac_assets_local/Assets/Isaac/5.1",
            )
        )
        if not local_asset_root.exists():
            return
        root = str(local_asset_root)
        local_asset_root_args = [
            f"--/persistent/isaac/asset_root/default={root}",
            f"--/persistent/isaac/asset_root/cloud={root}",
            f"--/persistent/isaac/asset_root/nvidia={root}",
        ]
        args_cli.kit_args = " ".join([args_cli.kit_args or "", *local_asset_root_args]).strip()

    parser = argparse.ArgumentParser(description="Replay motion_lib clips on the full G1 robot.")
    parser.add_argument(
        "--task",
        type=str,
        default="Unitree-G1-29dof-Perceptive-Sonic-Paper_baseline1",
        help="Gym task id (uses replay_env_cfg_entry_point).",
    )
    parser.add_argument("--num_envs", type=int, default=1, help="Number of parallel envs.")
    parser.add_argument(
        "--motion_id",
        type=int,
        default=None,
        help="Motion index in the loaded motion_lib (default: keep reset sample).",
    )
    parser.add_argument(
        "--motion_key",
        type=str,
        default=None,
        help="Substring match against motion_lib keys; first hit wins (overrides --motion_id).",
    )
    parser.add_argument("--start_step", type=int, default=0, help="Start frame within the clip.")
    parser.add_argument("--speed", type=float, default=1.0, help="Playback speed multiplier.")
    parser.add_argument("--loop", action="store_true", default=True, help="Loop when a clip ends.")
    parser.add_argument("--no_loop", action="store_false", dest="loop", help="Stop after one clip.")
    parser.add_argument(
        "--list_motions",
        action="store_true",
        default=False,
        help="Print loaded motion keys (first 50) and exit after env init.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default=50.0,
        help="Target display FPS (motion_lib target is typically 50).",
    )
    parser.add_argument(
        "--snap_z",
        action="store_true",
        default=True,
        help="Seat root Z on env terrain using motion foot clearance (default on).",
    )
    parser.add_argument(
        "--keep_motion_z",
        action="store_false",
        dest="snap_z",
        help="Keep absolute motion world-Z (may float on mismatched terrains).",
    )
    parser.add_argument(
        "--disable_fabric",
        action="store_true",
        default=False,
        help="Disable fabric (slower, but USD stage updates are visible).",
    )
    AppLauncher.add_app_launcher_args(parser)
    args_cli = parser.parse_args(argv)
    _append_local_isaac_asset_root_kit_args(args_cli)
    app_launcher = AppLauncher(args_cli)
    simulation_app = app_launcher.app
    import torch
    import isaaclab_tasks
    from isaaclab.envs import ManagerBasedRLEnv
    import unitree_rl_lab.tasks
    from unitree_rl_lab.utils.parser_cfg import parse_env_cfg

    def _resolve_motion_id(cmd, motion_id: int | None, motion_key: str | None) -> int | None:
        if motion_key is None:
            return motion_id
        keys = list(getattr(cmd.motion_lib, "curr_motion_keys", []))
        hits = [i for i, k in enumerate(keys) if motion_key in str(k)]
        if not hits:
            preview = ", ".join((str(k) for k in keys[:20]))
            hint = " Tip: export PERCEPTIVE_SONIC_MOTION_LIBS to the smoke/cache dir (or your GRAIL stair pkl root), then re-run with --list_motions."
            raise ValueError(
                f"No motion_key containing {motion_key!r}. Loaded {len(keys)} motions; first keys: [{preview}].{hint}"
            )
        print(f"[replay] motion_key={motion_key!r} -> motion_id={hits[0]} ({keys[hits[0]]})")
        return hits[0]

    def _assign_motion(cmd, motion_id: int | None, start_step: int = 0):
        """Pin all envs to one clip and start frame (no reset randomization)."""
        if motion_id is not None:
            cmd.motion_ids[:] = int(motion_id)
        cmd.motion_start_time_steps[:] = 0
        cmd.time_steps[:] = int(start_step)
        cmd.motion_num_steps = cmd.motion_lib.get_motion_num_steps(cmd.motion_ids)
        if hasattr(cmd, "future_motion_ids") and hasattr(cmd, "num_future_frames"):
            cmd.future_motion_ids = cmd.motion_ids.repeat_interleave(cmd.num_future_frames)
        if hasattr(cmd, "smpl_future_motion_ids") and hasattr(cmd, "smpl_num_future_frames"):
            cmd.smpl_future_motion_ids = cmd.motion_ids.repeat_interleave(
                cmd.smpl_num_future_frames
            )

    def _map_joints_to_robot(cmd, joint_pos: torch.Tensor, joint_vel: torch.Tensor):
        if not getattr(cmd, "has_dof_mismatch", False):
            return (joint_pos, joint_vel)
        full_pos = torch.zeros(
            cmd.num_envs, cmd.robot.num_joints, device=cmd.device, dtype=joint_pos.dtype
        )
        full_vel = torch.zeros_like(full_pos)
        full_pos[:, cmd.body_joint_indices] = joint_pos
        full_vel[:, cmd.body_joint_indices] = joint_vel
        if hasattr(cmd, "extra_joint_indices") and hasattr(cmd, "extra_default_positions"):
            full_pos[:, cmd.extra_joint_indices] = cmd.extra_default_positions
            if hasattr(cmd, "extra_default_velocities"):
                full_vel[:, cmd.extra_joint_indices] = cmd.extra_default_velocities
        return (full_pos, full_vel)

    def apply_motion_frame(env: ManagerBasedRLEnv, cmd, snap_z: bool = True) -> None:
        """Write current motion_lib frame onto the full robot (kinematic)."""
        root_pos = cmd.body_pos_w[:, 0]
        root_quat = cmd.body_quat_w[:, 0]
        root_lin_vel = cmd.body_lin_vel_w[:, 0]
        root_ang_vel = cmd.body_ang_vel_w[:, 0]
        joint_pos, joint_vel = _map_joints_to_robot(cmd, cmd.joint_pos, cmd.joint_vel)
        cmd.robot.write_joint_state_to_sim(joint_pos, joint_vel)
        cmd.robot.write_root_state_to_sim(
            torch.cat([root_pos, root_quat, root_lin_vel, root_ang_vel], dim=-1)
        )
        if snap_z:
            from unitree_rl_lab.tasks.perceptive_sonic.mdp.tracking_z import (
                snap_command_root_z_to_terrain,
            )

            snap_command_root_z_to_terrain(cmd, torch.arange(cmd.num_envs, device=cmd.device))
        env.scene.write_data_to_sim()
        env.sim.forward()

    def advance_time(cmd, speed: float, loop: bool) -> bool:
        """Advance motion cursors. Returns False when playback should stop."""
        step = max(1, int(round(speed)))
        cmd.time_steps += step
        absolute = cmd.motion_start_time_steps + cmd.time_steps
        totals = cmd.motion_lib.get_time_step_total(cmd.motion_ids)
        done = absolute >= totals
        if not done.any():
            return True
        if loop:
            cmd.time_steps[done] = 0
            return True
        return False

    def main():
        env_cfg = parse_env_cfg(
            args_cli.task,
            device=args_cli.device,
            num_envs=args_cli.num_envs,
            use_fabric=not args_cli.disable_fabric,
            entry_point_key="record_env_cfg_entry_point",
        )
        env_cfg.commands.motion.debug_vis = False
        env_cfg.commands.motion.debug_vis_body = False
        env = ManagerBasedRLEnv(cfg=env_cfg)
        cmd = env.command_manager.get_term("motion")
        cmd.set_is_evaluating(True)
        env.reset()
        if args_cli.list_motions:
            keys = list(getattr(cmd.motion_lib, "curr_motion_keys", []))
            print(f"[replay] {len(keys)} motions loaded")
            for i, key in enumerate(keys[:50]):
                n = int(
                    cmd.motion_lib.get_motion_num_steps(torch.tensor([i], device=cmd.device))[0]
                )
                print(f"  [{i:4d}] steps={n:5d}  {key}")
            if len(keys) > 50:
                print(f"  ... ({len(keys) - 50} more)")
            env.close()
            return
        motion_id = _resolve_motion_id(cmd, args_cli.motion_id, args_cli.motion_key)
        _assign_motion(cmd, motion_id, start_step=args_cli.start_step)
        apply_motion_frame(env, cmd, snap_z=args_cli.snap_z)
        mid = int(cmd.motion_ids[0].item())
        key = cmd.motion_lib.curr_motion_keys[mid]
        n_steps = int(cmd.motion_num_steps[0].item())
        print(
            f"[replay] motion_id={mid} key={key!r} frames={n_steps} speed={args_cli.speed}x loop={args_cli.loop} snap_z={args_cli.snap_z} (full robot, no key-body markers)"
        )
        frame_dt = 1.0 / max(args_cli.fps, 0.001)
        last_t = time.time()
        while simulation_app.is_running():
            apply_motion_frame(env, cmd, snap_z=args_cli.snap_z)
            try:
                env.sim.render()
            except Exception as exc:
                print(f"[replay] render warning: {exc}")
            if not advance_time(cmd, args_cli.speed, args_cli.loop):
                print("[replay] clip finished (--no_loop)")
                break
            if not getattr(args_cli, "headless", False):
                now = time.time()
                sleep_s = frame_dt / max(args_cli.speed, 0.001) - (now - last_t)
                if sleep_s > 0:
                    time.sleep(sleep_s)
                last_t = time.time()
        env.close()

    try:
        main()
    except BaseException:
        import traceback

        traceback.print_exc()
        raise
    finally:
        import sys

        sys.stdout.flush()
        sys.stderr.flush()
        simulation_app.close()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Render G1 reference contacts or human SMPL mesh videos.", add_help=False
    )
    parser.add_argument("command", choices=("contacts", "smpl", "isaac"))
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    args, remaining = parser.parse_known_args(argv)
    handlers = {"contacts": contacts_main, "smpl": smpl_main, "isaac": isaac_main}
    return int(handlers[args.command](remaining) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
