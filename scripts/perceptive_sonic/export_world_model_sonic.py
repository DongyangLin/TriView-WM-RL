# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
# See LICENCE for the full license text.

"""Export official frozen SONIC tensors using the EXISTING export loader.

This is model-format conversion only. No Student/Teacher residual weights or
optimizer metadata enter the frozen base; output is weights_only-loadable.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from export_perceptive_onnx import _load_sonic_release_state

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, default=Path.home()/"humanoid/GRAIL/imports/SONIC/models/gear_sonic_official/sonic_release/last.pt")
parser.add_argument("--output", type=Path, default=ROOT/".cache/world_model_training/sonic_release_g1.pt")
args = parser.parse_args()
state = _load_sonic_release_state(args.checkpoint)
selected = {}
for key, value in state.items():
    if not torch.is_tensor(value):
        continue
    for prefix in ("encoders.g1.", "decoders.g1_dyn.", "tokenizer."):
        if prefix in key:
            name = key[key.index(prefix):]
            if name in selected:
                raise ValueError(f"Ambiguous official weight: {name}")
            selected[name] = value.detach().cpu()
if not any(key.startswith("encoders.g1.") for key in selected) or not any(key.startswith("decoders.g1_dyn.") for key in selected):
    raise ValueError("Official checkpoint has no g1 encoder / dynamic decoder")
args.output.parent.mkdir(parents=True, exist_ok=True)
torch.save(selected, args.output)
provenance = {"source": str(args.checkpoint), "source_sha256": hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              "tensor_count": len(selected), "version": "sonic_release", "loader": "export_perceptive_onnx._load_sonic_release_state"}
args.output.with_suffix(".json").write_text(json.dumps(provenance, indent=2)+"\n")
print(json.dumps({"output": str(args.output), **provenance}, indent=2))
