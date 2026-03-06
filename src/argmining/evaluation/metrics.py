from sklearn.metrics import f1_score


def _macro_f1(grounds: list[str], preds: list[str], labels: list[str]) -> dict:
    """Compute per-class and macro-averaged F1, returned as percentages (0-100)."""
    scores_per_class = f1_score(
        grounds, preds, labels=labels, average=None, zero_division=0
    )
    macro = f1_score(
        grounds, preds, labels=labels, average="macro", zero_division=0
    )
    result = {f"f1_{l}": round(float(s) * 100, 1) for l, s in zip(labels, scores_per_class)}
    result["f1_macro"] = round(float(macro) * 100, 1)
    return result


def compute_acc_f1(grounds: list[str], preds: list[str]) -> dict:
    """ACC: macro-F1 over MajorClaim(M), Claim(C), Premise(P)."""
    return _macro_f1(grounds, preds, labels=["M", "C", "P"])


def compute_ari_f1(grounds: list[str], preds: list[str]) -> dict:
    """ARI: macro-F1 over Non-related(NR) and Related(R)."""
    return _macro_f1(grounds, preds, labels=["NR", "R"])


def compute_arc_f1(grounds: list[str], preds: list[str]) -> dict:
    """ARC: macro-F1 over Attack(A) and Support(S)."""
    return _macro_f1(grounds, preds, labels=["A", "S"])


def compute_aric_f1(grounds: list[str], preds: list[str]) -> dict:
    """ARIC: macro-F1 over Non-related(NR), Attack(A), Support(S)."""
    return _macro_f1(grounds, preds, labels=["NR", "A", "S"])


def format_results_table(results: dict) -> str:
    """Format results dict as a human-readable table string."""
    lines = ["=" * 70]
    lines.append(f"{'Task':<10} {'Class scores':<48} {'Macro-F1':>10}")
    lines.append("-" * 70)
    for task, scores in results.items():
        macro = scores.get("f1_macro", "-")
        classes = {k: v for k, v in scores.items() if k != "f1_macro"}
        class_str = "  ".join(f"{k}={v}" for k, v in classes.items())
        lines.append(f"{task.upper():<10} {class_str:<48} {macro:>10}")
    lines.append("=" * 70)
    return "\n".join(lines)
