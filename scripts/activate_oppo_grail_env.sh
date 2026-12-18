#!/usr/bin/env bash
# Source this after: conda activate sonic
#   source /path/to/oppo_grail/scripts/activate_oppo_grail_env.sh
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [[ -z "${GEAR_SONIC_ROOT:-}" ]]; then
  if [[ -d "${REPO_ROOT}/.local/dependencies/GEAR_SONIC/gear_sonic" ]]; then
    export GEAR_SONIC_ROOT="${REPO_ROOT}/.local/dependencies/GEAR_SONIC"
  elif [[ -d "${HOME}/ws_build_0001/GRAIL/imports/SONIC/gear_sonic" ]]; then
    export GEAR_SONIC_ROOT="${HOME}/ws_build_0001/GRAIL/imports/SONIC"
  else
    export GEAR_SONIC_ROOT="${HOME}/humanoid/GRAIL/imports/SONIC"
  fi
fi

# Prefer this repo's packages over site-packages (Isaac Lab may ship another rsl_rl).
export PYTHONPATH="${REPO_ROOT}/source/unitree_rl_lab:${REPO_ROOT}/rsl_rl:${REPO_ROOT}/.vendor:${PYTHONPATH:-}"

if [[ -d "${GEAR_SONIC_ROOT}/gear_sonic" ]]; then
  export PYTHONPATH="${PYTHONPATH}:${GEAR_SONIC_ROOT}"
fi
if [[ -d "${REPO_ROOT}/.local/dependencies/InstinctLab/source/instinctlab" ]]; then
  export PYTHONPATH="${PYTHONPATH}:${REPO_ROOT}/.local/dependencies/InstinctLab/source/instinctlab"
fi

# The restored Python overlay is for environments without the project dependencies.
if [[ "${PERCEPTIVE_SONIC_USE_LOCAL_PYTHON:-1}" == 1 && -d "${REPO_ROOT}/.local/python" ]]; then
  export PYTHONPATH="${PYTHONPATH}:${REPO_ROOT}/.local/python"
fi

if [[ -d "${REPO_ROOT}/.local/dependencies/GEAR_SONIC" ]]; then
  export PERCEPTIVE_SONIC_URDF_CACHE_DIR="${PERCEPTIVE_SONIC_URDF_CACHE_DIR:-${REPO_ROOT}/.cache/isaaclab_urdf}"
fi

# Official ATM ckpt search order (first hit wins).
if [[ -z "${PERCEPTIVE_SONIC_CHECKPOINT:-}" ]]; then
  _sonic_version="${PERCEPTIVE_SONIC_CKPT_VERSION:-sonic_release}"
  for _cand in \
    "${GEAR_SONIC_ROOT}/models/gear_sonic_official/${_sonic_version}/last.pt" \
    "${REPO_ROOT}/.cache/models/gear_sonic_official/${_sonic_version}/last.pt" \
    "${HOME}/humanoid/GRAIL/imports/SONIC/models/gear_sonic_official/${_sonic_version}/last.pt"
  do
    if [[ -f "${_cand}" ]]; then
      export PERCEPTIVE_SONIC_CHECKPOINT="${_cand}"
      break
    fi
  done
  unset _cand _sonic_version
fi

# Use the restored v9 training split when available.
if [[ -z "${PERCEPTIVE_SONIC_MOTION_LIBS:-}" ]]; then
  if [[ -d "${REPO_ROOT}/.local/motion_library_v9/train" ]]; then
    export PERCEPTIVE_SONIC_MOTION_LIBS="${REPO_ROOT}/.local/motion_library_v9/train"
  elif [[ -d "${REPO_ROOT}/.cache/perceptive_sonic_motion_lib_smoke" ]]; then
    export PERCEPTIVE_SONIC_MOTION_LIBS="${REPO_ROOT}/.cache/perceptive_sonic_motion_lib_smoke"
  elif [[ -d "${REPO_ROOT}/.cache/perceptive_sonic_motion_lib_loco" ]]; then
    export PERCEPTIVE_SONIC_MOTION_LIBS="${REPO_ROOT}/.cache/perceptive_sonic_motion_lib_loco"
  fi
fi

# Compat symlink target expected by some docs (~/humanoid/...).
# Do not create automatically; print hint only.

echo "[oppo_grail] REPO_ROOT=${REPO_ROOT}"
echo "[oppo_grail] GEAR_SONIC_ROOT=${GEAR_SONIC_ROOT}"
echo "[oppo_grail] PYTHONPATH prefix = source/unitree_rl_lab + rsl_rl + .vendor"
echo "[oppo_grail] PERCEPTIVE_SONIC_MOTION_LIBS=${PERCEPTIVE_SONIC_MOTION_LIBS:-<unset>}"
echo "[oppo_grail] PERCEPTIVE_SONIC_CHECKPOINT=${PERCEPTIVE_SONIC_CHECKPOINT:-<unset>}"
