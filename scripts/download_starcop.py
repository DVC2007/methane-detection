"""Resumable chunked HTTP Range downloader for Zenodo STARCOP_test.zip.

Unlike single-stream curl --retry (which restarts from the initial -C offset on
connection drops), this script downloads in 16 MB HTTP Range chunks and flushes
each chunk to disk, preserving 100% of downloaded bytes across retries.
"""

from __future__ import annotations

import argparse
import sys
import time
import zipfile
from pathlib import Path

import requests

DEFAULT_URL = "https://zenodo.org/records/7863343/files/STARCOP_test.zip"
CHUNK_BYTES = 16 * 1024 * 1024  # 16 MB per Range request
READ_BLOCK = 256 * 1024


def download_resumable(url: str, dest: Path, max_retries: int = 100) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    session = requests.Session()
    session.headers.update({"User-Agent": "methane-detection-research-downloader/1.0"})

    # Query total size via HEAD (or 1-byte Range GET)
    resp = session.get(url, headers={"Range": "bytes=0-0"}, timeout=30, stream=True)
    resp.raise_for_status()
    content_range = resp.headers.get("Content-Range", "")
    resp.close()
    if "/" not in content_range:
        raise RuntimeError(f"Server did not return Content-Range header: {content_range!r}")
    total_size = int(content_range.split("/")[-1])

    downloaded = dest.stat().st_size if dest.exists() else 0
    print(
        f"Target: {dest.name} | Total: {total_size / (1024**2):.1f} MB | "
        f"Resuming from: {downloaded / (1024**2):.1f} MB",
        flush=True,
    )

    t_start = time.monotonic()
    bytes_this_session = 0
    retries = 0

    while downloaded < total_size:
        end_byte = min(downloaded + CHUNK_BYTES - 1, total_size - 1)
        expected = end_byte - downloaded + 1
        try:
            with session.get(
                url,
                headers={"Range": f"bytes={downloaded}-{end_byte}"},
                timeout=(20, 45),
                stream=True,
            ) as r:
                if r.status_code not in (200, 206):
                    raise RuntimeError(f"HTTP {r.status_code}")
                buf = bytearray()
                for block in r.iter_content(chunk_size=READ_BLOCK):
                    if block:
                        buf.extend(block)
                if len(buf) != expected:
                    raise RuntimeError(
                        f"Incomplete range chunk: got {len(buf)} bytes, expected {expected}"
                    )
            with dest.open("ab") as f:
                f.write(buf)
                f.flush()
            downloaded += len(buf)
            bytes_this_session += len(buf)
            retries = 0

            elapsed = max(time.monotonic() - t_start, 0.1)
            speed_mbs = (bytes_this_session / (1024**2)) / elapsed
            rem_mb = (total_size - downloaded) / (1024**2)
            eta_min = (rem_mb / speed_mbs / 60.0) if speed_mbs > 0.01 else 999.0
            pct = 100.0 * downloaded / total_size
            print(
                f"  [{pct:5.1f}%] {downloaded / (1024**2):6.1f} / {total_size / (1024**2):.1f} MB "
                f"| {speed_mbs:.2f} MB/s | ETA {eta_min:.1f} min",
                flush=True,
            )
        except Exception as exc:
            retries += 1
            if retries > max_retries:
                raise RuntimeError(f"Exceeded {max_retries} retries: {exc}") from exc
            wait = min(30, 3 * retries)
            print(
                f"  Retry {retries}/{max_retries} at {downloaded / (1024**2):.1f} MB "
                f"after error ({exc}); sleeping {wait}s...",
                flush=True,
            )
            time.sleep(wait)

    if dest.stat().st_size != total_size:
        raise RuntimeError(
            f"Final size mismatch: {dest.stat().st_size} != {total_size}"
        )
    if not zipfile.is_zipfile(dest):
        raise RuntimeError(f"Downloaded file is not a valid zip archive: {dest}")

    print(f"Download complete and verified valid zip: {dest}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Resumable Zenodo STARCOP downloader.")
    parser.add_argument("--url", type=str, default=DEFAULT_URL)
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/raw/STARCOP/STARCOP_test.zip"),
    )
    args = parser.parse_args()
    download_resumable(args.url, args.out)


if __name__ == "__main__":
    main()
