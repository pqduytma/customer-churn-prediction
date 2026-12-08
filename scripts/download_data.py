"""Download the IBM Telco Customer Churn CSV into data/raw/ and verify its checksum.

Usage:
    python scripts/download_data.py           # skip if the verified file is already there
    python scripts/download_data.py --force   # download again

The expected SHA-256 lives in ``churn.config.RAW_DATA_SHA256``. A file whose hash
differs is rejected and not written, so every run of the project starts from
the same bytes.
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import tempfile
import urllib.request
from pathlib import Path

from churn.config import RAW_DATA_PATH, RAW_DATA_SHA256, RAW_DATA_URL

TIMEOUT_SECONDS = 60


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 16), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(url: str, destination: Path, expected_sha256: str) -> str:
    """Download to a temporary file, check the hash, then move it into place."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
        with urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310 (fixed https URL)
            for chunk in iter(lambda: response.read(1 << 16), b""):
                tmp.write(chunk)
    actual = sha256_of(tmp_path)
    if expected_sha256 and actual != expected_sha256:
        tmp_path.unlink()
        raise RuntimeError(
            f"Checksum mismatch for {url}: expected {expected_sha256}, got {actual}. "
            "The upstream file changed; nothing was written."
        )
    tmp_path.replace(destination)
    return actual


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--force", action="store_true", help="download even if the file exists")
    args = parser.parse_args(argv)

    if RAW_DATA_PATH.exists() and not args.force:
        actual = sha256_of(RAW_DATA_PATH)
        if RAW_DATA_SHA256 and actual != RAW_DATA_SHA256:
            print(f"{RAW_DATA_PATH} exists but its SHA-256 is {actual}, expected "
                  f"{RAW_DATA_SHA256}. Re-run with --force.", file=sys.stderr)
            return 1
        print(f"Already present and verified: {RAW_DATA_PATH} (sha256 {actual})")
        return 0

    actual = download(RAW_DATA_URL, RAW_DATA_PATH, RAW_DATA_SHA256)
    print(f"Downloaded {RAW_DATA_PATH} ({RAW_DATA_PATH.stat().st_size} bytes, sha256 {actual})")
    if not RAW_DATA_SHA256:
        print("No expected checksum configured yet: set RAW_DATA_SHA256 in "
              "src/churn/config.py to the value above.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
