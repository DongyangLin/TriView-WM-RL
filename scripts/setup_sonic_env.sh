#!/usr/bin/env bash
# Run in an interactive terminal (outside Cursor agent sandbox):
#   conda activate sonic
#   bash scripts/setup_sonic_env.sh
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

if [[ "${CONDA_DEFAULT_ENV:-}" != "sonic" ]]; then
  echo "[ERROR] Please: conda activate sonic"
  exit 1
fi

# Prefer explicit env, then ws_build_0001 layout, then docs default ~/humanoid/...
if [[ -z "${GEAR_SONIC_ROOT:-}" ]]; then
  if [[ -d "${HOME}/ws_build_0001/GRAIL/imports/SONIC/gear_sonic" ]]; then
    GEAR_SONIC_ROOT="${HOME}/ws_build_0001/GRAIL/imports/SONIC"
  else
    GEAR_SONIC_ROOT="${HOME}/humanoid/GRAIL/imports/SONIC"
  fi
fi
export GEAR_SONIC_ROOT

echo "==> [1/4] Editable install: unitree_rl_lab + rsl_rl[sonic]"
pip install --no-build-isolation -e source/unitree_rl_lab
pip install --no-build-isolation -e "rsl_rl[sonic]"
pip install vector-quantize-pytorch trl || true

echo "==> [2/4] Verify gear_sonic + this-repo packages"
python - <<'PY'
import gear_sonic, unitree_rl_lab, rsl_rl, vector_quantize_pytorch
print("gear_sonic:", gear_sonic.__file__)
print("unitree_rl_lab:", unitree_rl_lab.__file__)
print("rsl_rl:", list(rsl_rl.__path__))
assert "oppo_grail" in str(unitree_rl_lab.__file__), unitree_rl_lab.__file__
assert "oppo_grail" in "".join(rsl_rl.__path__), rsl_rl.__path__
print("OK editable installs point to oppo_grail")
PY

echo "==> [3/4] Official sonic_release checkpoint"
CKPT_DIR="${GEAR_SONIC_ROOT}/models/gear_sonic_official"
ALT_CKPT_DIR="${REPO_ROOT}/.cache/models/gear_sonic_official"
mkdir -p "${CKPT_DIR}" "${ALT_CKPT_DIR}"
CKPT_FILE="${CKPT_DIR}/sonic_release/last.pt"
ALT_CKPT_FILE="${ALT_CKPT_DIR}/sonic_release/last.pt"

if [[ -f "${CKPT_FILE}" || -f "${ALT_CKPT_FILE}" ]]; then
  echo "  found: $(ls -1 "${CKPT_FILE}" "${ALT_CKPT_FILE}" 2>/dev/null | head -1)"
else
  echo "  Missing sonic_release/last.pt"
  echo "  Note: this host's proxy often returns 403 for huggingface.co."
  echo "  Options:"
  echo "    A) On a machine with HF access:"
  echo "         hf auth login"
  echo "         python ${GEAR_SONIC_ROOT}/download_from_hf.py --training --no-smpl --output-dir ${CKPT_DIR}"
  echo "       then copy sonic_release/ here."
  echo "    B) Place last.pt manually at either:"
  echo "         ${CKPT_FILE}"
  echo "         ${ALT_CKPT_FILE}"
  echo "    Source: https://huggingface.co/nvidia/GEAR-SONIC  (file: sonic_release/last.pt)"
  if command -v hf >/dev/null && hf auth whoami >/dev/null 2>&1; then
    echo "  HF login detected — attempting download..."
    python "${GEAR_SONIC_ROOT}/download_from_hf.py" --training --no-smpl --output-dir "${CKPT_DIR}" || true
  fi
fi

echo "==> [4/4] Motion datasets"
echo "  Code defaults expect:"
echo "    ~/humanoid/SONIC_DataSet/motion_lib_bones_seed/robot_filtered"
echo "    ~/humanoid/GRAIL_Dataset/data/{curb,slope,stair_p1,stair_p2}/robot"
echo
echo "  Compat on this machine (paths live under ws_build_0001):"
echo "    mkdir -p ~/humanoid"
echo "    ln -sfn ~/ws_build_0001/SONIC_DataSet ~/humanoid/SONIC_DataSet"
echo "    ln -sfn ~/ws_build_0001/GRAIL_Dataset ~/humanoid/GRAIL_Dataset"
echo
echo "  Flat loco (gated): bones-studio/seed — see docs/perceptive_sonic_rollout_doc.md §3.3"
echo "  After any robot .pkl is available:"
echo "    mkdir -p .cache/perceptive_sonic_motion_lib_smoke"
echo "    ln -sf /path/to/clip.pkl .cache/perceptive_sonic_motion_lib_smoke/clip.pkl"
echo "    export PERCEPTIVE_SONIC_MOTION_LIBS=\$PWD/.cache/perceptive_sonic_motion_lib_smoke"
echo
echo "Done. Temporary no-pip fallback: source scripts/activate_oppo_grail_env.sh"
