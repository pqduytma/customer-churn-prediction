"""Tests for scripts/download_data.py (audit finding L6): verified or nothing, and no leftovers."""
from __future__ import annotations

import hashlib
import importlib.util
import io
import urllib.request

import pytest

from src.config import PROJECT_ROOT


@pytest.fixture(scope="module")
def download_module():
    spec = importlib.util.spec_from_file_location("download_data", PROJECT_ROOT / "scripts" / "download_data.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def serve(monkeypatch, payload: bytes | None):
    """Make urlopen return ``payload``, or fail half-way when it is None."""
    class Response(io.BytesIO):
        def read(self, size=-1):
            if payload is None:
                raise ConnectionResetError("connection dropped")
            return super().read(size)

    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: Response(payload or b""))


def test_verified_download_is_moved_into_place(download_module, monkeypatch, tmp_path):
    payload = b"customerID,Churn\n1,No\n"
    serve(monkeypatch, payload)
    target = tmp_path / "raw" / "data.csv"
    digest = download_module.download("https://example.test/data.csv", target, hashlib.sha256(payload).hexdigest())
    assert target.read_bytes() == payload and digest == hashlib.sha256(payload).hexdigest()
    assert [p.name for p in target.parent.iterdir()] == ["data.csv"]


def test_checksum_mismatch_writes_nothing(download_module, monkeypatch, tmp_path):
    serve(monkeypatch, b"tampered")
    target = tmp_path / "data.csv"
    with pytest.raises(RuntimeError, match="Checksum mismatch"):
        download_module.download("https://example.test/data.csv", target, "0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_failed_download_leaves_no_partial_file(download_module, monkeypatch, tmp_path):
    serve(monkeypatch, None)
    with pytest.raises(ConnectionResetError):
        download_module.download("https://example.test/data.csv", tmp_path / "data.csv", "0" * 64)
    assert list(tmp_path.iterdir()) == []


def test_an_expected_hash_is_required(download_module, tmp_path):
    with pytest.raises(ValueError, match="expected SHA-256 is required"):
        download_module.download("https://example.test/data.csv", tmp_path / "data.csv", "")
