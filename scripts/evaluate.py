#!/usr/bin/env python
"""Run inference + evaluation on AAEC test set."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from argmining.utils.config import load_config
from argmining.utils.logging import get_logger
from argmining.data.parse_aaec import load_split
from argmining.evaluation.predict import run_inference
from argmining.evaluation.postprocess import (
    parse_model_output,
    align_acc,
    build_ari_labels,
    build_arc_labels,
    build_aric_labels,
)
from argmining.evaluation.metrics import (
    compute_acc_f1,
    compute_ari_f1,
    compute_arc_f1,
    compute_aric_f1,
    format_results_table,
)

logger = get_logger("evaluate")


def aggregate_labels(predictions: list[dict]) -> dict:
    """Aggregate per-essay labels into corpus-level lists for metric computation."""
    acc_grounds, acc_preds = [], []
    ari_grounds, ari_preds = [], []
    arc_grounds, arc_preds = [], []
    aric_grounds, aric_preds = [], []

    for pred in predictions:
        n = pred["n_args"]
        types, relations = parse_model_output(pred["generated"], n_args=n)

        # ACC
        aligned = align_acc(list(types), pred["ground_types"])
        acc_grounds.extend(pred["ground_types"])
        acc_preds.extend(aligned)

        g_rels = pred["ground_relations"]

        # ARI
        g_ari, p_ari = build_ari_labels(g_rels, relations, n)
        ari_grounds.extend(g_ari)
        ari_preds.extend(p_ari)

        # ARC
        g_arc, p_arc = build_arc_labels(g_rels, relations)
        arc_grounds.extend(g_arc)
        arc_preds.extend(p_arc)

        # ARIC
        g_aric, p_aric = build_aric_labels(g_rels, relations, n)
        aric_grounds.extend(g_aric)
        aric_preds.extend(p_aric)

    return {
        "acc": (acc_grounds, acc_preds),
        "ari": (ari_grounds, ari_preds),
        "arc": (arc_grounds, arc_preds),
        "aric": (aric_grounds, aric_preds),
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate fine-tuned model on AAEC test set")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument(
        "--model-path", type=str, default=None,
        help="Path to fine-tuned model dir. Defaults to config output_dir."
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    # model_path = args.model_path or cfg["output_dir"] # XXX
    # Resolve which model to evaluate
    if cfg.get("use_base_model_for_eval", True):
        # Use base model defined in config
        model_path = cfg["model"]
        logger.info(f"Evaluating base model from config: {model_path}")

    else:
        # Default: fine-tuned model saved in output_dir
        model_path = cfg["output_dir"]
        logger.info(f"Evaluating fine-tuned model from output_dir: {model_path}")

    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    _project_root = Path(__file__).parent.parent
    data_dir = _project_root / "data" / "processed" / "aaec"
    essays_dir = data_dir / "essays"
    test_file = data_dir / "test.txt"

    if not test_file.exists():
        raise FileNotFoundError(
            f"Test split not found: {test_file}\n"
            "Run: uv run python scripts/prepare_data.py"
        )

    test_essays = load_split(essays_dir, test_file)

    if cfg.get("debug"):
        n = cfg.get("debug_n_samples", 5)
        test_essays = test_essays[:n]
        logger.info(f"Debug mode: using {n} test essays")

    logger.info(f"Running inference on {len(test_essays)} essays...")
    predictions = run_inference(test_essays, model_path, cfg)

    # Save raw predictions
    pred_path = output_dir / "predictions.json"
    pred_path.write_text(json.dumps(predictions, indent=2))
    logger.info(f"Saved predictions to {pred_path}")

    # Compute metrics
    label_pairs = aggregate_labels(predictions)
    results = {
        "acc": compute_acc_f1(*label_pairs["acc"]),
        "ari": compute_ari_f1(*label_pairs["ari"]),
        "arc": compute_arc_f1(*label_pairs["arc"]),
        "aric": compute_aric_f1(*label_pairs["aric"]),
    }

    table = format_results_table(results)
    print(table)

    results_path = output_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2))
    logger.info(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()
