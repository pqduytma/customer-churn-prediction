"""Download the IBM Telco Customer Churn CSV and verify its SHA-256.

Usage:
    python scripts/download_data.py           # skip if the verified file is already there
    python scripts/download_data.py --force   # download again

URL, destination and expected hash come from configs/config.yaml. A file whose
hash differs is rejected and not written, so every run starts from the same bytes.
"""
from __future__ import annotations

import argparse
import sys
import tempfile
import urllib.request
from pathlib import Path

from src.config import get_config
from src.data.load_data import file_sha256

TIMEOUT_SECONDS = 60


def download(url: str, destination: Path, expected_sha256: str) -> str:
    """Download to a temporary file, check the hash, then move it into place."""
    if not expected_sha256:
        raise ValueError("an expected SHA-256 is required: a download is never accepted unverified")
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, delete=False, suffix=".part") as tmp:
        tmp_path = Path(tmp.name)
    try:
        with tmp_path.open("wb") as out, \
                urllib.request.urlopen(url, timeout=TIMEOUT_SECONDS) as response:  # noqa: S310 (https URL from config)
            for chunk in iter(lambda: response.read(1 << 16), b""):
                out.write(chunk)
    except BaseException:
        tmp_path.unlink(missing_ok=True)   # a failed download leaves no .part file behind
        raise
    actual = file_sha256(tmp_path)
    if actual != expected_sha256:
        tmp_path.unlink()
        raise RuntimeError(
            f"Checksum mismatch for {url}: expected {expected_sha256}, got {actual}. "
            "The upstream file changed; nothing was written."
        )
    tmp_path.replace(destination)
    return actual


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download the Telco churn dataset.")
    parser.add_argument("--force", action="store_true", help="download even if the file exists")
    args = parser.parse_args(argv)
    config = get_config()
    destination = config.raw_data_path

    if destination.exists() and not args.force:
        actual = file_sha256(destination)
        if actual != config.data_sha256:
            print(f"{destination} exists but its SHA-256 is {actual}, expected "
                  f"{config.data_sha256}. Re-run with --force.", file=sys.stderr)
            return 1
        print(f"Already present and verified: {destination} (sha256 {actual})")
        return 0

    actual = download(config.data_source_url, destination, config.data_sha256)
    print(f"Downloaded {destination} ({destination.stat().st_size} bytes, sha256 {actual})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
