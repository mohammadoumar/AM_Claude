# src/argmining/data/download.py
"""
AAEC download helper.

The AAEC dataset is available at:
  https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/2422

To use this script, either:
  1. Set the AAEC_URL environment variable to a direct zip download link, OR
  2. Download the zip manually and place it at data/raw/AAEC.zip
"""
import os
import zipfile
from pathlib import Path

import requests

from argmining.utils.logging import get_logger

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent  # src/argmining/data/ → project root
RAW_DIR = _PROJECT_ROOT / "data" / "raw"


def download_file(url: str, dest: Path) -> None:
    """Stream-download a file from url to dest."""
    logger.info(f"Downloading {url} → {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, stream=True, timeout=120)
    response.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    logger.info("Download complete.")


def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    """Extract a zip archive to dest_dir while skipping macOS metadata."""
    logger.info(f"Extracting {zip_path} → {dest_dir}")
    dest_dir.mkdir(parents=True, exist_ok=True)

    with zipfile.ZipFile(zip_path) as zf:
        for member in zf.infolist():
            name = member.filename

            # Skip macOS metadata
            if name.startswith("__MACOSX/") or name.startswith("._"):
                continue

            zf.extract(member, dest_dir)

    logger.info("Extraction complete.")


def download_aaec(url: str = "", force: bool = False) -> Path:
    """
    Download and extract AAEC dataset. Returns path to extracted directory.

    Args:
        url: Direct download URL for the AAEC zip. Falls back to AAEC_URL env var.
        force: Re-download even if already extracted.
    """
    url = url or os.environ.get("AAEC_URL", "")
    zip_path = RAW_DIR / "AAEC.zip"
    extract_dir = RAW_DIR / "AAEC"

    if extract_dir.exists() and not force:
        logger.info(f"AAEC already extracted at {extract_dir}. Use --force to re-download.")
        return extract_dir

    if not zip_path.exists():
        if not url:
            raise ValueError(
                "No download URL provided. Either:\n"
                "  1. Set AAEC_URL environment variable to a direct download link, or\n"
                "  2. Download manually from:\n"
                "     https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/2422\n"
                "     and place at data/raw/AAEC.zip"
            )
        download_file(url, zip_path)

    extract_zip(zip_path, extract_dir)
    return extract_dir
