#!/usr/bin/env python3
"""Convert AMASS, MotionDecode, PICO or ScaleBFM motions to the SONIC interface."""

from __future__ import annotations
from pathlib import Path
import sys

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
import argparse
import json
import re
import sys
from pathlib import Path
import joblib
import numpy as np
import torch
from scipy.spatial.transform import Rotation as R, Slerp
from smplx import SMPLX
from tqdm import tqdm
import os
import xml.etree.ElementTree as ET
from concurrent.futures import ProcessPoolExecutor, as_completed
from scipy.spatial.transform import Rotation

_YUP_TO_ZUP = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=np.float64)
_IDENTITY = np.eye(3, dtype=np.float64)
_CALIB_RE = re.compile("(calibrat|_cal\\b|male1 cal|female1 subj)", re.IGNORECASE)
G1_MUJOCO_ORDER = [
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
]
_G1_DEFAULT_JOINT_POS = {
    "left_hip_pitch_joint": -0.312,
    "right_hip_pitch_joint": -0.312,
    "left_knee_joint": 0.669,
    "right_knee_joint": 0.669,
    "left_ankle_pitch_joint": -0.363,
    "right_ankle_pitch_joint": -0.363,
    "left_elbow_joint": 0.6,
    "right_elbow_joint": 0.6,
    "left_shoulder_roll_joint": 0.2,
    "left_shoulder_pitch_joint": 0.2,
    "right_shoulder_roll_joint": -0.2,
    "right_shoulder_pitch_joint": 0.2,
}
_G1_MUJOCO_JOINT_AXES = np.asarray(
    [
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0],
        [0.0, 1.0, 0.0],
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0],
    ],
    dtype=np.float32,
)


def g1_default_dof_mujoco(num_frames: int) -> np.ndarray:
    """Broadcast gear_sonic default standing pose in MuJoCo DOF order ``(T, 29)``."""
    row = np.zeros(len(G1_MUJOCO_ORDER), dtype=np.float32)
    for i, name in enumerate(G1_MUJOCO_ORDER):
        row[i] = float(_G1_DEFAULT_JOINT_POS.get(name, 0.0))
    return np.broadcast_to(row, (int(num_frames), row.shape[0])).copy()


def g1_default_pose_aa_body(num_frames: int) -> np.ndarray:
    """Body ``pose_aa[:, 1:30]`` for default standing: ``dof * hinge_axis`` (MuJoCo)."""
    dof = g1_default_dof_mujoco(num_frames)
    return (dof[..., None] * _G1_MUJOCO_JOINT_AXES[None, :, :]).astype(np.float32)


def _sanitize_key(rel: Path) -> str:
    stem = rel.as_posix()
    if stem.endswith("_poses.npz"):
        stem = stem[: -len("_poses.npz")]
    elif stem.endswith(".npz"):
        stem = stem[: -len(".npz")]
    stem = stem.replace("/", "__")
    stem = re.sub("[^A-Za-z0-9._+-]+", "_", stem)
    stem = re.sub("_+", "_", stem).strip("_")
    return stem


def _retargeted_robot_entry(
    retargeted_path: Path, smpl_joints: np.ndarray, target_fps: float
) -> dict:
    """Convert ScaleBFM kinematic output to the GEAR-SONIC robot PKL contract."""
    data = joblib.load(retargeted_path)
    required = {"root_pos", "root_rot", "dof_pos", "fps"}
    missing = required.difference(data)
    if missing:
        raise ValueError(f"{retargeted_path}: missing ScaleBFM fields {sorted(missing)}")
    fps = float(data["fps"])
    root = np.asarray(data["root_pos"], dtype=np.float32).copy()
    quat = np.asarray(data["root_rot"], dtype=np.float32).copy()
    dof = np.asarray(data["dof_pos"], dtype=np.float32).copy()
    if quat.shape != (len(root), 4) or dof.shape != (len(root), len(G1_MUJOCO_ORDER)):
        raise ValueError(f"{retargeted_path}: expected root_rot (T,4), dof_pos (T,29)")
    norms = np.linalg.norm(quat, axis=-1, keepdims=True)
    if np.any(norms < 1e-06):
        raise ValueError(f"{retargeted_path}: zero root quaternion")
    quat /= norms
    root = _resample_linear(root, fps, target_fps, endpoint="motion_lib")
    quat = _resample_quat_xyzw(quat, fps, target_fps, endpoint="motion_lib")
    dof = _resample_linear(dof, fps, target_fps, endpoint="motion_lib")
    if root.shape != (len(smpl_joints), 3):
        raise ValueError(
            f"{retargeted_path}: paired frame mismatch after {fps:.6g}→{target_fps:.6g} Hz resample (g1={root.shape}, smpl={(len(smpl_joints), 3)})"
        )
    root[:, :2] -= root[0, :2]
    pose_aa = np.zeros((len(root), 30, 3), dtype=np.float32)
    pose_aa[:, 0] = R.from_quat(quat).as_rotvec().astype(np.float32)
    pose_aa[:, 1:] = dof[:, :, None] * _G1_MUJOCO_JOINT_AXES[None, :, :]
    return {
        "root_trans_offset": root,
        "root_rot": quat,
        "dof": dof,
        "pose_aa": pose_aa,
        "smpl_joints": smpl_joints.astype(np.float32),
        "fps": int(round(target_fps)),
    }


def _rotvec_apply_world(rotvec: np.ndarray, r_world: np.ndarray) -> np.ndarray:
    """Left-multiply axis-angle by a world rotation matrix."""
    r = R.from_rotvec(rotvec.reshape(-1, 3))
    r_z = R.from_matrix(r_world) * r
    return r_z.as_rotvec().reshape(rotvec.shape).astype(np.float32)


def _points_apply_world(x: np.ndarray, r_world: np.ndarray) -> np.ndarray:
    return (x.reshape(-1, 3) @ r_world.T).reshape(x.shape).astype(np.float32)


def upright_yaw_root_from_smpl_joints(smpl_joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Upright G1 carrier root (rotvec + **wxyz** quat) with yaw from SMPL hips.

    SONIC robot motion_lib FK uses ``pose_aa[:, 0]`` as the root. Copying SMPL
    ``global_orient`` here leaves the G1 (dof=0) spawn near-horizontal → instant
    ``bad_orientation``. Keep human signal in the separate smpl/ entry; only the
    robot carrier root must be upright.

    Expects **world-frame** ``smpl_joints`` (not pelvis-relative) so hip direction
    is meaningful. Quaternion follows gear_sonic convention (**wxyz**), see
    https://nvlabs.github.io/GR00T-WholeBodyControl/references/conventions.html
    """
    joints = np.asarray(smpl_joints, dtype=np.float64)
    if joints.ndim != 3 or joints.shape[1] < 3:
        raise ValueError(f"expected smpl_joints (T, >=3, 3), got {joints.shape}")
    hip = joints[:, 2] - joints[:, 1]
    up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    forward = np.cross(np.broadcast_to(up, hip.shape), hip)
    forward[:, 2] = 0.0
    norms = np.linalg.norm(forward, axis=-1, keepdims=True)
    fallback = np.zeros_like(forward)
    fallback[:, 0] = 1.0
    forward = np.where(norms > 1e-05, forward / np.maximum(norms, 1e-12), fallback)
    yaw = np.arctan2(forward[:, 1], forward[:, 0])
    rot = R.from_euler("z", yaw)
    quat_xyzw = rot.as_quat().astype(np.float32)
    quat_wxyz = quat_xyzw[:, [3, 0, 1, 2]]
    return (rot.as_rotvec().astype(np.float32), quat_wxyz)


def pelvis_relative_smpl_joints(smpl_joints: np.ndarray) -> np.ndarray:
    """Subtract pelvis so ``smpl_joints_multi_future_local`` sees body-scale coords.

    Official obs is ``quat_apply(q_inv, joints)`` without subtracting root (see
    gear_sonic ``smpl_joints_multi_future_local``). Absolute world joints with
    travelable root XY (AMASS ACCAD) inflate encoder inputs → walk fails while
    near-origin Stand still works. Store pelvis-relative joints to match the
    scale SONIC was trained on.
    """
    j = np.asarray(smpl_joints, dtype=np.float32)
    return j - j[:, :1, :]


def _resample_times(
    num_frames: int, src_fps: float, dst_fps: float, *, endpoint: str = "inclusive"
) -> tuple[np.ndarray, np.ndarray]:
    """Return source/output clocks.

    ``endpoint="inclusive"`` keeps the clip end time with linspace (historical
    ACCAD/smoke path).  ``endpoint="motion_lib"`` matches
    ``gear_sonic...torch_humanoid_batch.interploate_pose``:
    ``arange(0, duration, 1/target_fps)`` (exclusive end).  Paired v9 SMPL
    sidecars must use the latter so lengths equal the runtime G1 upsample.
    """
    if num_frames < 2 or abs(src_fps - dst_fps) < 1e-06:
        times = np.arange(num_frames, dtype=np.float64) / float(src_fps)
        return (times, times)
    src_times = np.arange(num_frames, dtype=np.float64) / float(src_fps)
    if endpoint == "motion_lib":
        duration = float(src_times[-1])
        out_times = np.arange(0.0, duration, 1.0 / float(dst_fps), dtype=np.float64)
    elif endpoint == "inclusive":
        out_frames = int(round((num_frames - 1) * float(dst_fps) / float(src_fps))) + 1
        out_times = np.linspace(0.0, src_times[-1], out_frames, dtype=np.float64)
    else:
        raise ValueError(f"unknown resample endpoint={endpoint!r}")
    return (src_times, out_times)


def _resample_linear(
    arr: np.ndarray, src_fps: float, dst_fps: float, *, endpoint: str = "inclusive"
) -> np.ndarray:
    """Time-resample a T×... signal (translation, joints, or DoFs)."""
    arr = np.asarray(arr, dtype=np.float32)
    src_times, out_times = _resample_times(len(arr), src_fps, dst_fps, endpoint=endpoint)
    if len(src_times) == len(out_times):
        return arr
    flat = arr.reshape(len(arr), -1)
    out = np.stack(
        [np.interp(out_times, src_times, flat[:, i]) for i in range(flat.shape[1])], axis=1
    )
    return out.reshape((len(out_times),) + arr.shape[1:]).astype(np.float32)


def _resample_rotvec(
    rotvec: np.ndarray, src_fps: float, dst_fps: float, *, endpoint: str = "inclusive"
) -> np.ndarray:
    """Time-resample T×J×3 axis-angle rotations with per-joint SLERP."""
    rotvec = np.asarray(rotvec, dtype=np.float32)
    src_times, out_times = _resample_times(len(rotvec), src_fps, dst_fps, endpoint=endpoint)
    if len(src_times) == len(out_times):
        return rotvec
    joints = rotvec.reshape(len(rotvec), -1, 3)
    out = np.empty((len(out_times), joints.shape[1], 3), dtype=np.float32)
    for j in range(joints.shape[1]):
        out[:, j] = Slerp(src_times, R.from_rotvec(joints[:, j]))(out_times).as_rotvec()
    return out.reshape((len(out_times),) + rotvec.shape[1:]).astype(np.float32)


def _resample_quat_xyzw(
    quat: np.ndarray, src_fps: float, dst_fps: float, *, endpoint: str = "inclusive"
) -> np.ndarray:
    quat = np.asarray(quat, dtype=np.float32)
    src_times, out_times = _resample_times(len(quat), src_fps, dst_fps, endpoint=endpoint)
    if len(src_times) == len(out_times):
        return quat
    return Slerp(src_times, R.from_quat(quat))(out_times).as_quat().astype(np.float32)


def _resample_to_num_frames(
    arr: np.ndarray, num_frames: int, *, rotations: bool = False
) -> np.ndarray:
    """Match ScaleBFM's ``linspace(0, T-1, N)`` resampling exactly.

    In paired mode ScaleBFM first turns AMASS (usually 120 Hz) into its native
    retarget grid (usually 30 Hz).  We apply the identical grid to SMPL before
    both entries are brought to SONIC's 50 Hz runtime grid.
    """
    arr = np.asarray(arr, dtype=np.float32)
    if len(arr) == int(num_frames):
        return arr
    source_t = np.arange(len(arr), dtype=np.float64)
    target_t = np.linspace(0.0, len(arr) - 1, int(num_frames), dtype=np.float64)
    if rotations:
        joints = arr.reshape(len(arr), -1, 3)
        out = np.empty((len(target_t), joints.shape[1], 3), dtype=np.float32)
        for j in range(joints.shape[1]):
            out[:, j] = Slerp(source_t, R.from_rotvec(joints[:, j]))(target_t).as_rotvec()
        return out.reshape((len(target_t),) + arr.shape[1:]).astype(np.float32)
    flat = arr.reshape(len(arr), -1)
    out = np.stack(
        [np.interp(target_t, source_t, flat[:, i]) for i in range(flat.shape[1])], axis=1
    )
    return out.reshape((len(target_t),) + arr.shape[1:]).astype(np.float32)


def _smplx_fk_chunked(
    smplx_model_path: Path,
    poses: np.ndarray,
    trans: np.ndarray,
    betas: np.ndarray,
    device: torch.device,
    chunk: int = 256,
) -> tuple[np.ndarray, np.ndarray]:
    """Return AMASS pose plus the exact 24-joint SONIC SMPL skeleton.

    ``SMPLX(...).joints[:, :24]`` is *not* SONIC's 24-joint contract: after the
    common 22-body chain SMPL-X emits face joints, while SONIC appends left/right
    thumb tips.  That corrupts the final two coordinates of every 24×3 human
    encoder input.  Use SONIC's own FK, which returns its trained-on ordering
    ``[0..21 body, 22 left_thumb_tip, 23 right_thumb_tip]``.
    """
    t = poses.shape[0]
    root = poses[:, :3].astype(np.float32)
    body = poses[:, 3:66].astype(np.float32)
    pose_aa = np.zeros((t, 72), dtype=np.float32)
    pose_aa[:, :3] = root
    pose_aa[:, 3:66] = body
    import gear_sonic
    from gear_sonic.trl.utils.torch_transform import compute_human_joints

    human_info = Path(gear_sonic.__file__).resolve().parent / "data/human/human_joints_info.pkl"
    if not human_info.is_file():
        raise FileNotFoundError(f"SONIC human FK metadata missing: {human_info}")
    joints_out = np.zeros((t, 24, 3), dtype=np.float32)
    for start in range(0, t, chunk):
        end = min(start + chunk, t)
        with torch.no_grad():
            joints = compute_human_joints(
                body_pose=torch.from_numpy(body[start:end]).float().to(device),
                global_orient=torch.from_numpy(root[start:end]).float().to(device),
                human_joints_info_path=str(human_info),
                use_thumb_joints=True,
            )
            joints_out[start:end] = joints.detach().cpu().numpy().astype(np.float32)
    joints_out += trans[:, None, :].astype(np.float32)
    return (pose_aa, joints_out)


def convert_one(
    npz_path: Path,
    key: str,
    smplx_model_path: Path,
    device: torch.device,
    target_fps: float,
    min_frames: int,
    world_rot: np.ndarray,
    retargeted_path: Path | None = None,
) -> tuple[dict, dict] | None:
    data = np.load(npz_path, allow_pickle=True)
    poses = np.asarray(data["poses"])
    trans = np.asarray(data["trans"])
    betas = np.asarray(data["betas"])
    gender_raw = np.asarray(data["gender"])
    gender = str(gender_raw.item() if getattr(gender_raw, "shape", ()) == () else gender_raw)
    fps_key = "mocap_framerate" if "mocap_framerate" in data else "mocap_frame_rate"
    src_fps = float(np.asarray(data[fps_key]).item())
    if poses.ndim != 2 or poses.shape[1] < 66:
        print(f"[skip] bad poses shape {poses.shape}: {npz_path}", file=sys.stderr)
        return None
    pose_aa_src, joints_src = _smplx_fk_chunked(smplx_model_path, poses, trans, betas, device)
    trans_src = trans.astype(np.float32)
    paired_native_fps = src_fps
    if retargeted_path is not None:
        retarget_meta = joblib.load(retargeted_path)
        if "root_pos" not in retarget_meta or "fps" not in retarget_meta:
            raise ValueError(f"{retargeted_path}: missing root_pos/fps for paired timebase")
        paired_frames = len(np.asarray(retarget_meta["root_pos"]))
        paired_native_fps = float(retarget_meta["fps"])
        pose_aa_src = _resample_to_num_frames(
            pose_aa_src.reshape(-1, 24, 3), paired_frames, rotations=True
        ).reshape(-1, 72)
        joints_src = _resample_to_num_frames(joints_src, paired_frames)
        trans_src = _resample_to_num_frames(trans_src, paired_frames)
    endpoint = "motion_lib" if retargeted_path is not None else "inclusive"
    pose_aa_src = _resample_rotvec(
        pose_aa_src.reshape(-1, 24, 3), paired_native_fps, target_fps, endpoint=endpoint
    ).reshape(-1, 72)
    joints_src = _resample_linear(joints_src, paired_native_fps, target_fps, endpoint=endpoint)
    trans_src = _resample_linear(trans_src, paired_native_fps, target_fps, endpoint=endpoint)
    if pose_aa_src.shape[0] < min_frames:
        print(f"[skip] too short ({pose_aa_src.shape[0]}<{min_frames}): {key}", file=sys.stderr)
        return None
    pose_aa = pose_aa_src.copy()
    if not np.allclose(world_rot, _IDENTITY):
        pose_aa[:, :3] = _rotvec_apply_world(pose_aa_src[:, :3], world_rot)
    transl = _points_apply_world(trans_src, world_rot)
    smpl_joints = _points_apply_world(joints_src, world_rot)
    t = pose_aa.shape[0]
    root_rotvec, root_rot_wxyz = upright_yaw_root_from_smpl_joints(smpl_joints)
    smpl_joints_rel = pelvis_relative_smpl_joints(smpl_joints)
    robot_pose_aa = np.zeros((t, 30, 3), dtype=np.float32)
    robot_pose_aa[:, 0, :] = root_rotvec
    robot_pose_aa[:, 1:30, :] = g1_default_pose_aa_body(t)
    robot_entry = {
        "root_trans_offset": transl.astype(np.float32),
        "root_rot": root_rot_wxyz,
        "dof": g1_default_dof_mujoco(t),
        "pose_aa": robot_pose_aa,
        "smpl_joints": smpl_joints_rel,
        "fps": int(target_fps),
    }
    if retargeted_path is not None:
        robot_entry = _retargeted_robot_entry(retargeted_path, smpl_joints_rel, target_fps)
    smpl_entry = {
        "pose_aa": pose_aa.astype(np.float32),
        "smpl_joints": smpl_joints_rel,
        "transl": transl.astype(np.float32),
        "fps": int(target_fps),
        "gender": gender,
        "betas": np.asarray(betas, dtype=np.float32).reshape(-1)[:16],
        "source_fps": src_fps,
        "source_npz": str(npz_path),
    }
    return ({key: smpl_entry}, {key: robot_entry})


def amass_main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--input", type=Path, required=True, help="AMASS root (contains dataset folders)"
    )
    parser.add_argument("--output", type=Path, required=True, help="Output motion_lib root")
    parser.add_argument(
        "--file_list",
        type=Path,
        help="Optional newline-delimited relative AMASS NPZ paths; enables disjoint parallel shards.",
    )
    parser.add_argument(
        "--smplx_model_path",
        type=Path,
        default=Path(
            "/opt/ci/ws0001/ws_build_0001/GRAIL/imports/GEM-SMPL/inputs/checkpoints/body_models/smplx"
        ),
        help="Directory containing SMPLX_*.npz (SMPL pkl on this machine is NumPy2-broken)",
    )
    parser.add_argument("--fps", type=float, default=50.0)
    parser.add_argument("--min_frames", type=int, default=16)
    parser.add_argument(
        "--y_up",
        action="store_true",
        help="Apply Y-up→Z-up world transform (ACCAD dump here is already Z-up; leave off)",
    )
    parser.add_argument("--skip_calibration", action="store_true", default=True)
    parser.add_argument(
        "--keep_calibration", action="store_true", help="Do not skip *Cal* sequences"
    )
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument(
        "--retargeted_root",
        type=Path,
        help="ScaleBFM output root preserving --input relative paths; enables real G1 PKLs instead of carriers",
    )
    args = parser.parse_args(argv)
    if args.keep_calibration:
        args.skip_calibration = False
    world_rot = _YUP_TO_ZUP if args.y_up else _IDENTITY
    if args.file_list is not None:
        rels = [line.strip() for line in args.file_list.read_text().splitlines() if line.strip()]
        npz_files = [args.input / rel for rel in rels]
        invalid = [path for path in npz_files if not path.is_file()]
        if invalid:
            raise FileNotFoundError(f"{args.file_list}: missing input(s), first={invalid[0]}")
        if any((path.suffix != ".npz" for path in npz_files)):
            raise ValueError(f"{args.file_list}: paths must be .npz")
    else:
        npz_files = sorted({*args.input.rglob("*_poses.npz"), *args.input.rglob("*_stageii.npz")})
    if not npz_files:
        print(f"No AMASS *_poses.npz or *_stageii.npz under {args.input}", file=sys.stderr)
        return 1
    device = torch.device(args.device)
    smpl_dir = args.output / "smpl"
    robot_dir = args.output / "robot"
    smpl_dir.mkdir(parents=True, exist_ok=True)
    robot_dir.mkdir(parents=True, exist_ok=True)
    keys: list[str] = []
    skipped = 0
    errors: list[str] = []
    for npz_path in tqdm(npz_files, desc="AMASS→SONIC"):
        rel = npz_path.relative_to(args.input)
        key = _sanitize_key(rel)
        if args.skip_calibration and _CALIB_RE.search(key):
            skipped += 1
            continue
        try:
            out = convert_one(
                npz_path,
                key,
                args.smplx_model_path,
                device,
                args.fps,
                args.min_frames,
                world_rot,
                args.retargeted_root / npz_path.relative_to(args.input).with_suffix(".pkl")
                if args.retargeted_root is not None
                else None,
            )
        except Exception as exc:
            skipped += 1
            errors.append(f"{npz_path}: {exc}")
            print(f"[skip] {errors[-1]}", file=sys.stderr)
            continue
        if out is None:
            skipped += 1
            continue
        smpl_pack, robot_pack = out
        joblib.dump(next(iter(smpl_pack.values())), smpl_dir / f"{key}.pkl")
        joblib.dump(robot_pack, robot_dir / f"{key}.pkl")
        keys.append(key)
    keys_path = args.output / "motion_keys.txt"
    keys_path.write_text("\n".join(keys) + ("\n" if keys else ""))
    manifest = {
        "dataset": "AMASS_paired" if args.retargeted_root else "AMASS",
        "n_motions": len(keys),
        "n_skipped": skipped,
        "n_errors": len(errors),
        "target_fps": args.fps,
        "smpl_dir": str(smpl_dir),
        "robot_dir": str(robot_dir),
        "coordinate": "z_up_yup_transform" if args.y_up else "z_up_passthrough",
        "robot_note": f"ScaleBFM paired G1 source: {args.retargeted_root}"
        if args.retargeted_root
        else "carrier only: root = upright yaw from SMPL hips, dof=0 (no G1 retarget)",
        "encoder_hint": "smpl",
    }
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    if errors:
        (args.output / "errors.txt").write_text("\n".join(errors) + "\n")
    print(json.dumps(manifest, indent=2))
    return 0 if keys else 2


DOF_NAMES = (
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)
DOF_AXIS = np.asarray(
    [
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ],
    dtype=np.float32,
)
ROOT_COLUMNS = (
    "root_pos_x(m)",
    "root_pos_y(m)",
    "root_pos_z(m)",
    "root_rot_w",
    "root_rot_x",
    "root_rot_y",
    "root_rot_z",
)
DOF_COLUMNS = tuple((f"dof_{name}(rad)" for name in DOF_NAMES))
EXPECTED_COLUMNS = ROOT_COLUMNS + DOF_COLUMNS


def validate_mjcf(mjcf_path: Path) -> None:
    """Fail if this converter's DOF semantics differ from the target G1 MJCF."""
    root = ET.parse(mjcf_path).getroot()
    motors = [node.attrib["joint"] for node in root.findall(".//actuator/motor")]
    if tuple(motors) != DOF_NAMES:
        mismatch = next(
            (
                (
                    i,
                    DOF_NAMES[i] if i < len(DOF_NAMES) else None,
                    motors[i] if i < len(motors) else None,
                )
                for i in range(max(len(DOF_NAMES), len(motors)))
                if i >= len(DOF_NAMES) or i >= len(motors) or DOF_NAMES[i] != motors[i]
            )
        )
        raise ValueError(
            f"MJCF actuator order does not match MotionDecode at index {mismatch[0]}: converter={mismatch[1]!r}, mjcf={mismatch[2]!r}"
        )
    joints = {
        node.attrib["name"]: node for node in root.findall(".//joint") if "name" in node.attrib
    }
    for index, (name, expected_axis) in enumerate(zip(DOF_NAMES, DOF_AXIS, strict=True)):
        if name not in joints:
            raise ValueError(f"MJCF is missing actuator joint {name!r}")
        actual_axis = np.fromstring(joints[name].attrib.get("axis", "0 0 1"), sep=" ")
        if actual_axis.shape != (3,) or not np.allclose(actual_axis, expected_axis):
            raise ValueError(
                f"MJCF axis mismatch at DOF {index} ({name}): converter={expected_axis.tolist()}, mjcf={actual_axis.tolist()}"
            )
    print(f"MJCF audit passed: 29 actuator names/order/axes match {mjcf_path}")


def _motion_key(csv_path: Path, input_root: Path) -> str:
    """Build a globally unique key because MotionLib indexes files by basename."""
    relative = csv_path.relative_to(input_root).with_suffix("")
    return re.sub("[^A-Za-z0-9_.-]+", "_", "__".join(relative.parts))


def _convert_one(
    csv_path_s: str,
    input_root_s: str,
    output_root_s: str,
    source_fps: int,
    target_fps: int,
    rebase_xy: bool,
) -> tuple[str, int, str | None]:
    csv_path = Path(csv_path_s)
    input_root = Path(input_root_s)
    output_root = Path(output_root_s)
    key = _motion_key(csv_path, input_root)
    output_path = output_root / f"{key}.pkl"
    if output_path.is_file():
        return (key, 0, None)
    try:
        with csv_path.open("r", encoding="utf-8-sig") as stream:
            columns = tuple(stream.readline().strip().split(","))
        if columns != EXPECTED_COLUMNS:
            missing = sorted(set(EXPECTED_COLUMNS) - set(columns))
            extra = sorted(set(columns) - set(EXPECTED_COLUMNS))
            raise ValueError(f"unexpected columns; missing={missing}, extra={extra}")
        values = np.loadtxt(csv_path, delimiter=",", skiprows=1, dtype=np.float32)
        values = np.atleast_2d(values)
        if values.shape[1] != len(EXPECTED_COLUMNS) or values.shape[0] < 2:
            raise ValueError(f"invalid data shape {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError("contains NaN or Inf")
        stride = source_fps // target_fps
        values = values[::stride]
        root_trans = values[:, :3].copy()
        if rebase_xy:
            root_trans[:, :2] -= root_trans[0, :2]
        root_quat_wxyz = values[:, 3:7].copy()
        norms = np.linalg.norm(root_quat_wxyz, axis=1, keepdims=True)
        if np.any(norms < 1e-06):
            raise ValueError("contains a zero root quaternion")
        root_quat_wxyz /= norms
        root_quat_xyzw = root_quat_wxyz[:, [1, 2, 3, 0]]
        dof = values[:, 7:].copy()
        pose_aa = np.zeros((len(values), 30, 3), dtype=np.float32)
        pose_aa[:, 0] = Rotation.from_quat(root_quat_xyzw).as_rotvec().astype(np.float32)
        pose_aa[:, 1:] = DOF_AXIS[None] * dof[:, :, None]
        entry = {
            "root_trans_offset": root_trans.astype(np.float32),
            "pose_aa": pose_aa,
            "dof": dof.astype(np.float32),
            "root_rot": root_quat_xyzw.astype(np.float32),
            "smpl_joints": np.zeros((len(values), 24, 3), dtype=np.float32),
            "fps": target_fps,
        }
        output_root.mkdir(parents=True, exist_ok=True)
        temporary = output_path.with_suffix(f".pkl.tmp.{os.getpid()}")
        joblib.dump({key: entry}, temporary, compress=True)
        temporary.replace(output_path)
        return (key, len(values), None)
    except Exception as exc:
        return (key, 0, f"{csv_path}: {exc}")


def _parse_motiondecode_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="MotionDecode samples directory")
    parser.add_argument(
        "--output", type=Path, required=True, help="Output robot motion_lib directory"
    )
    parser.add_argument("--source-fps", type=int, default=120)
    parser.add_argument("--target-fps", type=int, default=30)
    parser.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    parser.add_argument(
        "--mjcf",
        type=Path,
        help="Optional g1_29dof_rev_1_0.xml; strictly audit actuator order and axes",
    )
    parser.add_argument(
        "--keep-absolute-xy",
        action="store_true",
        help="Do not subtract each clip's initial XY position (not recommended for Isaac env origins)",
    )
    return parser.parse_args(argv)


def motiondecode_main(argv=None) -> None:
    args = _parse_motiondecode_args(argv)
    input_root = args.input.expanduser().resolve()
    output_root = args.output.expanduser().resolve()
    if not input_root.is_dir():
        raise FileNotFoundError(input_root)
    if args.source_fps <= 0 or args.target_fps <= 0:
        raise ValueError("FPS values must be positive")
    if args.source_fps % args.target_fps:
        raise ValueError("source FPS must be an integer multiple of target FPS")
    if args.mjcf is not None:
        validate_mjcf(args.mjcf.expanduser().resolve())
    csv_files = sorted(input_root.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No CSV files below {input_root}")
    print(f"Converting {len(csv_files)} CSVs: {args.source_fps} Hz -> {args.target_fps} Hz")
    converted = skipped = failed = frames = 0
    errors: list[str] = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        futures = [
            executor.submit(
                _convert_one,
                str(path),
                str(input_root),
                str(output_root),
                args.source_fps,
                args.target_fps,
                not args.keep_absolute_xy,
            )
            for path in csv_files
        ]
        for future in as_completed(futures):
            _key, count, error = future.result()
            if error:
                failed += 1
                errors.append(error)
            elif count:
                converted += 1
                frames += count
            else:
                skipped += 1
    print(
        f"Done: converted={converted}, skipped={skipped}, failed={failed}, output_frames={frames}, output={output_root}"
    )
    if errors:
        print("\n".join((f"ERROR: {error}" for error in errors[:20])))
        raise SystemExit(1)


G1_ISAACLAB_TO_MUJOCO_DOF = (
    0,
    3,
    6,
    9,
    13,
    17,
    1,
    4,
    7,
    10,
    14,
    18,
    2,
    5,
    8,
    11,
    15,
    19,
    21,
    23,
    25,
    27,
    12,
    16,
    20,
    22,
    24,
    26,
    28,
)
_SMPL_BASE_WXYZ = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)


def _quat_mul_wxyz(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Hamilton product for broadcastable wxyz quaternions."""
    aw, ax, ay, az = (left[..., i] for i in range(4))
    bw, bx, by, bz = (right[..., i] for i in range(4))
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def _quat_wxyz_to_rotvec(quat: np.ndarray) -> np.ndarray:
    q = np.asarray(quat, dtype=np.float32)
    q = q / np.linalg.norm(q, axis=-1, keepdims=True).clip(1e-08)
    q = np.where(q[..., :1] < 0.0, -q, q)
    xyz = q[..., 1:]
    sin_half = np.linalg.norm(xyz, axis=-1)
    angle = 2.0 * np.arctan2(sin_half, np.clip(q[..., 0], -1.0, 1.0))
    scale = np.divide(angle, sin_half, out=np.full_like(angle, 2.0), where=sin_half > 1e-07)
    return (xyz * scale[..., None]).astype(np.float32)


def _quat_apply_wxyz(quat: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Rotate ``(..., 3)`` points by per-frame wxyz quaternions."""
    q_xyz = quat[:, None, 1:]
    t = 2.0 * np.cross(q_xyz, points)
    return (points + quat[:, None, :1] * t + np.cross(q_xyz, t)).astype(np.float32)


def _pico_root_quat_wxyz(body_quat_w: np.ndarray) -> np.ndarray:
    """Validate PICO's already-Z-up, base-rotation-removed root quaternion."""
    q = np.asarray(body_quat_w, dtype=np.float32)
    return (q / np.linalg.norm(q, axis=-1, keepdims=True).clip(1e-08)).astype(np.float32)


def _upright_yaw_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
    """Carrier-only upright yaw. Human pitch/roll stay in the SMPL entry."""
    w, x, y, z = (quat_wxyz[:, i] for i in range(4))
    yaw = np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return np.stack(
        (np.cos(yaw * 0.5), np.zeros_like(yaw), np.zeros_like(yaw), np.sin(yaw * 0.5)), axis=-1
    ).astype(np.float32)


def pico_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="PICO v3 NPZ")
    parser.add_argument("--output", type=Path, required=True, help="Output motion-library root")
    parser.add_argument("--key", type=str, default=None, help="Motion key (default: NPZ stem)")
    args = parser.parse_args(argv)
    src = args.input.resolve()
    raw = np.load(src)
    required = {"smpl_joints", "smpl_pose", "joint_pos", "body_quat_w", "fps"}
    missing = sorted(required.difference(raw.files))
    if missing:
        raise SystemExit(f"{src} misses required PICO v3 fields: {missing}")
    joints = np.asarray(raw["smpl_joints"], dtype=np.float32)
    pose21 = np.asarray(raw["smpl_pose"], dtype=np.float32)
    q_wxyz = np.asarray(raw["body_quat_w"], dtype=np.float32)
    q_isaac = np.asarray(raw["joint_pos"], dtype=np.float32)
    fps = float(np.asarray(raw["fps"]).reshape(-1)[0])
    n = int(joints.shape[0])
    if (
        joints.shape != (n, 24, 3)
        or pose21.shape != (n, 21, 3)
        or q_wxyz.shape != (n, 4)
        or (q_isaac.shape != (n, 29))
    ):
        raise SystemExit(
            "expected smpl_joints=(T,24,3), smpl_pose=(T,21,3), body_quat_w=(T,4), joint_pos=(T,29)"
        )
    root_quat = _pico_root_quat_wxyz(q_wxyz)
    smpl_joints = _quat_apply_wxyz(root_quat, joints)
    pose_aa = np.zeros((n, 72), dtype=np.float32)
    pose_aa[:, :3] = _quat_wxyz_to_rotvec(_quat_mul_wxyz(root_quat, _SMPL_BASE_WXYZ))
    pose_aa[:, 3:66] = pose21.reshape(n, 63)
    carrier_dof = g1_default_dof_mujoco(n)
    pico_mj = q_isaac[:, list(G1_ISAACLAB_TO_MUJOCO_DOF)]
    wrist_mj_indices = [
        i for i, isaac_index in enumerate(G1_ISAACLAB_TO_MUJOCO_DOF) if isaac_index >= 23
    ]
    carrier_dof[:, wrist_mj_indices] = pico_mj[:, wrist_mj_indices]
    carrier_pose = np.zeros((n, 30, 3), dtype=np.float32)
    carrier_pose[:, 1:30] = g1_default_pose_aa_body(n)
    carrier_pose[:, 0] = _quat_wxyz_to_rotvec(_upright_yaw_wxyz(root_quat))
    key = args.key or src.stem
    out = args.output.resolve()
    (out / "smpl").mkdir(parents=True, exist_ok=True)
    (out / "robot").mkdir(parents=True, exist_ok=True)
    smpl_entry = {
        "pose_aa": pose_aa,
        "smpl_joints": smpl_joints,
        "transl": np.zeros((n, 3), dtype=np.float32),
        "fps": fps,
        "gender": "neutral",
        "betas": np.zeros(16, dtype=np.float32),
        "source_fps": fps,
        "source_npz": str(src),
    }
    robot_entry = {
        "root_trans_offset": np.zeros((n, 3), dtype=np.float32),
        "root_rot": _upright_yaw_wxyz(root_quat),
        "dof": carrier_dof,
        "pose_aa": carrier_pose,
        "smpl_joints": smpl_joints,
        "fps": fps,
    }
    joblib.dump(smpl_entry, out / "smpl" / f"{key}.pkl")
    joblib.dump({key: robot_entry}, out / "robot" / f"{key}.pkl")
    (out / "motion_keys.txt").write_text(f"{key}\n")
    manifest = {
        "dataset": "PICO_SMPL_v3",
        "key": key,
        "n_frames": n,
        "fps": fps,
        "duration_s": n / fps,
        "source": str(src),
        "encoder_hint": "smpl",
        "robot_note": "upright standing carrier; PICO wrist channels retained",
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


G1_MUJOCO_JOINT_AXES = np.asarray(
    [
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, 0, 1],
        [0, 1, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
        [0, 1, 0],
        [1, 0, 0],
        [1, 0, 0],
        [0, 1, 0],
        [1, 0, 0],
        [0, 1, 0],
        [0, 0, 1],
    ],
    dtype=np.float32,
)


def _key_for_relative_path(relative: Path) -> str:
    """Return a stable namespace-safe flat catalog key."""
    stem = relative.with_suffix("").as_posix().replace("/", "__")
    stem = re.sub("[^A-Za-z0-9._+-]+", "_", stem)
    return "amass_scalebfm__" + re.sub("_+", "_", stem).strip("_")


def _atomic_dump(value: object, path: Path) -> None:
    temporary = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    joblib.dump(value, temporary)
    temporary.replace(path)


def _package_one(item: tuple[str, str, str, bool]) -> dict:
    source_s, relative_s, output_s, resume = item
    source = Path(source_s)
    output = Path(output_s)
    key = _key_for_relative_path(Path(relative_s))
    try:
        if output.is_file() and resume:
            loaded = joblib.load(output)
            if isinstance(loaded, dict) and key in loaded:
                return {
                    "key": key,
                    "source": str(source),
                    "output": str(output),
                    "status": "existing",
                }
        raw = joblib.load(source)
        required = {"root_pos", "root_rot", "dof_pos", "fps"}
        missing = sorted(required.difference(raw)) if isinstance(raw, dict) else sorted(required)
        if missing:
            raise ValueError(f"missing fields {missing}")
        root = np.asarray(raw["root_pos"], dtype=np.float32).copy()
        quat = np.asarray(raw["root_rot"], dtype=np.float32).copy()
        dof = np.asarray(raw["dof_pos"], dtype=np.float32).copy()
        if (
            root.ndim != 2
            or root.shape[1] != 3
            or quat.shape != (len(root), 4)
            or (dof.shape != (len(root), 29))
        ):
            raise ValueError(f"invalid shapes root={root.shape} quat={quat.shape} dof={dof.shape}")
        if len(root) < 2:
            raise ValueError("fewer than two frames")
        norms = np.linalg.norm(quat, axis=1, keepdims=True)
        if np.any(norms < 1e-06):
            raise ValueError("zero root quaternion")
        quat /= norms
        if (
            not np.isfinite(root).all()
            or not np.isfinite(quat).all()
            or (not np.isfinite(dof).all())
        ):
            raise ValueError("non-finite trajectory field")
        pose_aa = np.empty((len(root), 30, 3), dtype=np.float32)
        pose_aa[:, 0] = Rotation.from_quat(quat).as_rotvec().astype(np.float32)
        pose_aa[:, 1:] = dof[:, :, None] * G1_MUJOCO_JOINT_AXES[None]
        payload = {
            "root_trans_offset": root,
            "root_rot": quat,
            "dof": dof,
            "pose_aa": pose_aa,
            "smpl_joints": np.zeros((len(root), 24, 3), dtype=np.float32),
            "fps": float(raw["fps"]),
            "source": "amass_scalebfm",
            "source_path": relative_s,
        }
        output.parent.mkdir(parents=True, exist_ok=True)
        _atomic_dump({key: payload}, output)
        return {
            "key": key,
            "source": str(source),
            "output": str(output),
            "status": "generated",
            "frames": int(len(root)),
            "fps": float(raw["fps"]),
        }
    except Exception as exc:
        return {
            "key": key,
            "source": str(source),
            "output": str(output),
            "status": "error",
            "error": f"{type(exc).__name__}: {exc}",
        }


def scalebfm_main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="nested ScaleBFM pkl root")
    parser.add_argument(
        "--output", type=Path, required=True, help="flat packaged MotionLib catalog"
    )
    parser.add_argument("--workers", type=int, default=min(32, os.cpu_count() or 1))
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args(argv)
    source_root = args.input.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if output.exists() and (not args.resume):
        raise FileExistsError(f"{output} exists; use --resume to continue")
    files = sorted(source_root.rglob("*.pkl"))
    if not files:
        raise RuntimeError(f"no .pkl files below {source_root}")
    output.mkdir(parents=True, exist_ok=True)
    work = [
        (
            str(path),
            path.relative_to(source_root).as_posix(),
            str(output / f"{_key_for_relative_path(path.relative_to(source_root))}.pkl"),
            args.resume,
        )
        for path in files
    ]
    print(
        f"[package-scalebfm] selected={len(work)} workers={args.workers} output={output}",
        flush=True,
    )
    records = []
    with ProcessPoolExecutor(max_workers=max(1, args.workers)) as executor:
        for index, record in enumerate(executor.map(_package_one, work, chunksize=16), 1):
            records.append(record)
            if index % 200 == 0 or index == len(work):
                errors = sum((item["status"] == "error" for item in records))
                print(f"[package-scalebfm] {index}/{len(work)} errors={errors}", flush=True)
    records.sort(key=lambda item: item["key"])
    errors = [record for record in records if record["status"] == "error"]
    (output / "motion_keys.txt").write_text(
        "\n".join((record["key"] for record in records if record["status"] != "error")) + "\n",
        encoding="utf-8",
    )
    (output / "packaging_manifest.json").write_text(
        json.dumps(
            {
                "source": "amass_scalebfm",
                "input": str(source_root),
                "n_input": len(files),
                "n_packaged": len(records) - len(errors),
                "n_errors": len(errors),
                "records": records,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    if errors:
        raise RuntimeError(
            f"packaging failed for {len(errors)} clips; see {output / 'packaging_manifest.json'}"
        )


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        description="Convert AMASS, MotionDecode, PICO or ScaleBFM motions to the SONIC interface.",
        add_help=False,
    )
    parser.add_argument("command", choices=("amass", "motiondecode", "pico", "scalebfm"))
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return 0
    args, remaining = parser.parse_known_args(argv)
    handlers = {
        "amass": amass_main,
        "motiondecode": motiondecode_main,
        "pico": pico_main,
        "scalebfm": scalebfm_main,
    }
    return int(handlers[args.command](remaining) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
