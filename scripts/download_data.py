#!/usr/bin/env python
"""Download AAEC dataset."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from argmining.data.download import download_aaec
from argmining.utils.logging import get_logger

logger = get_logger("download_data")


def main():
    parser = argparse.ArgumentParser(
        description="Download AAEC dataset",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "If no URL is provided, place the zip manually at data/raw/AAEC.zip\n"
            "or set the AAEC_URL environment variable."
        ),
    )
    parser.add_argument("--url", default="", help="Direct download URL for AAEC zip")
    parser.add_argument("--force", action="store_true", help="Re-download even if already exists")
    args = parser.parse_args()

    try:
        path = download_aaec(url=args.url, force=args.force)
        logger.info(f"AAEC dataset ready at: {path}")
    except ValueError as e:
        logger.error(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
