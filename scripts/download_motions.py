# Copyright (c) 2026 OPPO.
# SPDX-License-Identifier: Apache-2.0
"""Download G1 motions and matching foot-contact events for TriView."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory


REPO = "kkZhuang/Perceptive-SONIC-Motions"
REVISION = "d519281e6b7bdd918f7df3d30d9f2e2e084c6e3b"
DEFAULT_ROOT = Path(__file__).resolve().parents[1] / ".local/motion_library_v9"
COUNTS = {"train": 18562, "test": 7889}
SHA256 = {
    "train": "9fcec53e4e134a324d3043b273a4b1617a0ce3dec62ee4e9013530dfaadce670",
    "test": "1523565ce779996e06cf148e278c2ac0b8740821ee0e930fa97d353e08ca59d8",
}


def check_split(folder: Path) -> None:
    """Reject partial extractions without deserializing motion pickles."""
    manifest = folder / "reference_contact_events_manifest_v1.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Missing {manifest}. Use --output to choose an empty location.")
    records = json.loads(manifest.read_bytes())["records"]
    motions = {p.stem for p in folder.glob("*.pkl")}
    events = {p.stem for p in (folder / "reference_contact_events_v1").glob("*.npz")}
    if len(records) != COUNTS[folder.name] or records.keys() != motions or motions != events:
        raise ValueError(f"Incomplete or mismatched motions and contacts in {folder}")


def install(split: str, root: Path) -> None:
    target = root / split
    if target.exists() or target.is_symlink():
        check_split(target)
        print(f"Keeping existing {target} (skipped)")
        return

    from huggingface_hub import hf_hub_download

    archive = hf_hub_download(
        repo_id=REPO,
        repo_type="dataset",
        filename=f"motion_library_v9/{split}.tar.gz",
        revision=REVISION,
        token=True,
    )
    with open(archive, "rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256[split]:
            raise ValueError(f"SHA-256 mismatch for {split}. Check your Hugging Face cache.")

    # Extract next to the destination so an interruption never leaves a partial split.
    root.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=root) as tmp:
        with tarfile.open(archive, "r:gz") as tar:
            tar.extractall(tmp, filter="data")
        check_split(Path(tmp) / split)
        keys = Path(tmp) / f"{split}_motion_keys.txt"
        if not (root / keys.name).exists():
            keys.rename(root / keys.name)
        (Path(tmp) / split).rename(target)
    print(f"Installed {target}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("train", "test", "both"), default="both")
    parser.add_argument("--output", type=Path, default=DEFAULT_ROOT, help="Parent of train/ and test/")
    args = parser.parse_args()
    splits = ("train", "test") if args.split == "both" else (args.split,)
    for split in splits:
        install(split, args.output.expanduser())
