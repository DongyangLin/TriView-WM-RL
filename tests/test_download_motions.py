"""Exercise motion installation offline with one synthetic clip per split."""

import hashlib
from io import BytesIO
import sys
import tarfile
from types import SimpleNamespace

import pytest

from scripts import download_motions as motions


def fake_download(tmp_path, monkeypatch, *, missing_contact=False):
    for split in ("train", "test"):
        path = tmp_path / f"{split}.tar.gz"
        files = {
            f"{split}/reference_contact_events_manifest_v1.json": b'{"records": {"walk": {}}}',
            f"{split}/walk.pkl": split.encode(),
            f"{split}_motion_keys.txt": b"walk\n",
        }
        if not missing_contact:
            files[f"{split}/reference_contact_events_v1/walk.npz"] = b"events"
        with tarfile.open(path, "w:gz") as tar:
            for name, data in files.items():
                entry = tarfile.TarInfo(name)
                entry.size = len(data)
                tar.addfile(entry, BytesIO(data))
        monkeypatch.setitem(motions.COUNTS, split, 1)
        monkeypatch.setitem(motions.SHA256, split, hashlib.sha256(path.read_bytes()).hexdigest())

    def download(*, filename, repo_id, repo_type, revision, token):
        assert repo_id == motions.REPO and repo_type == "dataset"
        assert revision == motions.REVISION and token is True
        return tmp_path / filename.split("/")[-1]

    monkeypatch.setitem(sys.modules, "huggingface_hub", SimpleNamespace(hf_hub_download=download))


def test_split_isolation_and_existing_files(tmp_path, monkeypatch):
    fake_download(tmp_path, monkeypatch)
    root = tmp_path / "library"
    for split in ("train", "test"):
        motions.install(split, root)
    assert (root / "train/walk.pkl").read_bytes() == b"train"
    assert (root / "test/walk.pkl").read_bytes() == b"test"
    (root / "train/walk.pkl").write_bytes(b"local")
    motions.install("train", root)
    assert (root / "train/walk.pkl").read_bytes() == b"local"


def test_bad_archive_never_publishes_partial_library(tmp_path, monkeypatch):
    fake_download(tmp_path, monkeypatch, missing_contact=True)
    root = tmp_path / "library"
    with pytest.raises(ValueError, match="mismatched"):
        motions.install("test", root)
    assert not (root / "test").exists()
    (tmp_path / "test.tar.gz").write_bytes(b"bad archive")
    with pytest.raises(ValueError, match="SHA-256"):
        motions.install("test", root)
    assert not (root / "test").exists()
