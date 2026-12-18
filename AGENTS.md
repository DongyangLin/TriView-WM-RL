# Repository instructions

## Training launch conventions

- Do not create or maintain shell wrapper scripts (`.sh`) for training jobs. Existing evaluation launchers are unaffected.
- Launch training from a multi-line `python scripts/rsl_rl/train.py` command, normally inside a named detached `tmux` session.
- Keep training output visible in tmux and saved to a file: use `set -o pipefail` and `python -u scripts/rsl_rl/train.py ... 2>&1 | tee <console_log>`. Do not redirect all output away from the terminal. Preserve the training exit status when running post-training summaries.
- Prefer the latest matching command block in `docs/perceptive_sonic_teacher_train_log.md`; update the GPU, task, run name, checkpoint, and resume flags deliberately.
- Activate the `sonic` Conda environment and set `CUDA_VISIBLE_DEVICES` plus the intended `PERCEPTIVE_SONIC_MOTION_LIBS` explicitly in the launched session.
- Do not pass `--max_restarts`; the current training entry point does not support it.
- After launch, verify the tmux session, process/GPU allocation, and initial training output (normally iteration 0), then return. Do not idle-wait for training to finish unless the user explicitly asks for monitoring.
- **RSI spawn contract (frozen):** `commands.motion.rebase_rsi_xy_to_env_origin=True` by default. Frame-0 (or mid-clip) RSI rebases XY onto the subterrain origin and mesh-snaps Z there; do not disable for training. TCRS `spawn_xy = origins − rsi_xy_anchor`.
- **Clip start / episode (2026-09-22):** train `commands.motion.sample_start_with_episode_horizon=True` — long clips `t0∼U(0,T−20s)` then play 20 s; short clips still `[0,T]` then `motion_time_out`. `episode_length_s=20.0`; `tcrs_max_horizon=1000`. Eval/Record keep horizon sampling **False** (schedule-pinned starts). `start_from_first_frame=True` remains the short-clip / horizon-off fallback.
- Use the repository skill `oppo-grail-perceptive-sonic` for detailed implementation, evaluation, diagnosis, and experiment-log conventions.
