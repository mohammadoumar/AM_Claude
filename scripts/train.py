#!/usr/bin/env python
"""Fine-tune LLaMA-3-8B on AAEC dataset."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from argmining.utils.config import load_config
from argmining.utils.logging import get_logger
from argmining.data.parse_aaec import load_split
from argmining.data.dataset import build_hf_dataset
from argmining.training.train import run_training, load_tokenizer

logger = get_logger("train")

_PROJECT_ROOT = Path(__file__).parent.parent


def main():
    parser = argparse.ArgumentParser(description="Fine-tune LLM on AAEC")
    parser.add_argument("--config", required=True, type=Path, help="Path to YAML config")
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger.info(f"Loaded config: {args.config}")

    data_dir = _PROJECT_ROOT / "data" / "processed" / "aaec"
    essays_dir = data_dir / "essays"
    train_file = data_dir / "train.txt"
    test_file = data_dir / "test.txt"

    for split_file in (train_file, test_file):
        if not split_file.exists():
            raise FileNotFoundError(
                f"Split file not found: {split_file}\n"
                "Run: uv run python scripts/prepare_data.py"
            )

    debug = cfg.get("debug", False)
    debug_n = cfg.get("debug_n_samples", 10) if debug else 0

    # Load the tokenizer before building datasets so the chat template is applied
    # consistently to every example, matching the instruction-tuned model's format.
    logger.info(f"Loading tokenizer for {cfg['model']}...")
    tokenizer = load_tokenizer(cfg)

    logger.info("Loading train essays...")
    train_essays = load_split(essays_dir, train_file)
    logger.info(f"Loaded {len(train_essays)} train essays")

    logger.info("Loading test essays...")
    test_essays = load_split(essays_dir, test_file)
    logger.info(f"Loaded {len(test_essays)} test essays")

    train_ds = build_hf_dataset(train_essays, debug_n=debug_n, tokenizer=tokenizer)
    eval_ds = build_hf_dataset(test_essays[:20], tokenizer=tokenizer)

    logger.info(f"Train dataset size: {len(train_ds)}, Eval dataset size: {len(eval_ds)}")

    run_training(cfg, train_ds, eval_ds)


if __name__ == "__main__":
    main()
