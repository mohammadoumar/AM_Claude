#!/usr/bin/env python
"""
Download AAEC, parse all essays, apply the standard 322/80 train/test split,
and save processed essays and split files to data/processed/aaec/.

Usage:
    uv run python scripts/prepare_data.py [--url URL] [--force]
"""
import json
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from argmining.data.download import download_aaec
from argmining.data.parse_aaec import parse_essay_pair
from argmining.utils.logging import get_logger

logger = get_logger("prepare_data")

_PROJECT_ROOT = Path(__file__).parent.parent
PROCESSED_DIR = _PROJECT_ROOT / "data" / "processed" / "aaec"
ESSAYS_DIR = PROCESSED_DIR / "essays"


def main():
    parser = argparse.ArgumentParser(description="Prepare AAEC dataset for training")
    parser.add_argument("--url", default="", help="Direct download URL for AAEC zip")
    parser.add_argument("--force", action="store_true", help="Re-download even if already exists")
    args = parser.parse_args()

    # 1. Download / locate raw data
    raw_dir = download_aaec(url=args.url, force=args.force)

    # 2. Find all .ann files (essays are .txt + .ann pairs)
    ann_files = sorted(raw_dir.rglob("*.ann"))
    if not ann_files:
        logger.error(f"No .ann files found under {raw_dir}. Check the zip structure.")
        sys.exit(1)
    logger.info(f"Found {len(ann_files)} .ann files")

    # 3. Parse all essays and save as JSON
    ESSAYS_DIR.mkdir(parents=True, exist_ok=True)
    essay_ids = []
    skipped = 0

    for ann_file in ann_files:
        txt_file = ann_file.with_suffix(".txt")
        if not txt_file.exists():
            logger.warning(f"No .txt for {ann_file.name}, skipping")
            skipped += 1
            continue
        essay_id = ann_file.stem
        essay = parse_essay_pair(txt_file, ann_file, essay_id)
        out_path = ESSAYS_DIR / f"{essay_id}.json"
        out_path.write_text(json.dumps(essay, indent=2))
        essay_ids.append(essay_id)

    essay_ids.sort()
    logger.info(f"Parsed {len(essay_ids)} essays ({skipped} skipped)")

    if len(essay_ids) < 80:
        logger.error(f"Too few essays ({len(essay_ids)}) to apply 322/80 split. Check data.")
        sys.exit(1)

    # 4. Standard AAEC split: last 80 essays (alphabetical) = test
    #    This matches Stab & Gurevych 2017 (402 essays: 322 train, 80 test)
    train_ids = essay_ids[:-80]
    test_ids = essay_ids[-80:]

    (PROCESSED_DIR / "train.txt").write_text("\n".join(train_ids))
    (PROCESSED_DIR / "test.txt").write_text("\n".join(test_ids))

    logger.info(f"Split: {len(train_ids)} train / {len(test_ids)} test")
    logger.info(f"Data ready at {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
