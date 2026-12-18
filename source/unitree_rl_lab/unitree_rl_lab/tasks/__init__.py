"""Register Perceptive SONIC experiments and the compatible blind base policy."""

import importlib
import os

scope = os.environ.get("UNITREE_RL_TASK_SCOPE", "all")
if scope not in {"all", "perceptive_sonic"}:
    raise ValueError(f"Unsupported UNITREE_RL_TASK_SCOPE: {scope!r}")
importlib.import_module(f"{__name__}.perceptive_sonic")
if scope == "all":
    importlib.import_module(f"{__name__}.locomotion")
