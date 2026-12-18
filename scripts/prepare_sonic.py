"""Extract the G1 encoder, dynamic decoder and tokenizer from the official SONIC release."""

import argparse
import hashlib
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]


class _TrainingMetadata:
    """Ignore trainer metadata without importing TRL, Accelerate or Transformers."""

    def __init__(self, *args, **kwargs):
        pass


def _empty_queue(*args):
    # PyTorch's restricted loader only accepts lists for the APPENDS opcode.
    return []


def extract(checkpoint):
    ignored = [
        (_TrainingMetadata, name)
        for name in torch.serialization.get_unsafe_globals_in_checkpoint(checkpoint)
        if name.startswith(("trl.", "accelerate.", "transformers."))
    ]
    with torch.serialization.safe_globals([*ignored, (_empty_queue, "collections.deque")]):
        release = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    weights = {}
    for key, tensor in release["policy_state_dict"].items():
        if not torch.is_tensor(tensor):
            continue
        for prefix in ("encoders.g1.", "decoders.g1_dyn.", "tokenizer."):
            if prefix in key:
                name = key[key.index(prefix) :]
                if name in weights:
                    raise ValueError(f"Duplicate G1 tensor {name}")
                weights[name] = tensor.detach()
                break
    for prefix in ("encoders.g1.", "decoders.g1_dyn."):
        if not any(key.startswith(prefix) for key in weights):
            raise ValueError(f"Missing SONIC weights for {prefix}")
    return weights


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=ROOT / ".local/dependencies/GEAR_SONIC/models/gear_sonic_official/sonic_release/last.pt",
    )
    parser.add_argument("--output", type=Path, default=ROOT / ".cache/sonic_release_g1.pt")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Refusing to overwrite {args.output}. Existing checkpoints verify this file's SHA-256.")
    weights = extract(args.checkpoint)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(weights, args.output)
    print(
        f"{args.output} ({len(weights)} tensors) SHA-256 {hashlib.sha256(args.output.read_bytes()).hexdigest()}"
    )
