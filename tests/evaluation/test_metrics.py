import pytest
from argmining.evaluation.metrics import (
    compute_acc_f1,
    compute_ari_f1,
    compute_arc_f1,
    compute_aric_f1,
    format_results_table,
)


def test_compute_acc_f1_perfect():
    grounds = ["M", "C", "P", "M", "C"]
    preds = ["M", "C", "P", "M", "C"]
    scores = compute_acc_f1(grounds, preds)
    assert scores["f1_macro"] == 100.0
    assert scores["f1_M"] == 100.0
    assert scores["f1_C"] == 100.0
    assert scores["f1_P"] == 100.0


def test_compute_acc_f1_all_wrong():
    grounds = ["M", "M", "M"]
    preds = ["C", "P", "C"]
    scores = compute_acc_f1(grounds, preds)
    assert scores["f1_macro"] == 0.0


def test_compute_acc_f1_keys():
    scores = compute_acc_f1(["M", "C", "P"], ["M", "C", "P"])
    assert "f1_M" in scores
    assert "f1_C" in scores
    assert "f1_P" in scores
    assert "f1_macro" in scores


def test_compute_ari_f1_keys():
    g = ["R", "NR", "NR", "R"]
    p = ["R", "NR", "R", "NR"]
    scores = compute_ari_f1(g, p)
    assert "f1_R" in scores
    assert "f1_NR" in scores
    assert "f1_macro" in scores


def test_compute_arc_f1_keys():
    g = ["S", "A", "S"]
    p = ["S", "S", "A"]
    scores = compute_arc_f1(g, p)
    assert "f1_S" in scores
    assert "f1_A" in scores
    assert "f1_macro" in scores


def test_compute_aric_f1_keys():
    g = ["NR", "S", "A", "NR"]
    p = ["NR", "S", "NR", "A"]
    scores = compute_aric_f1(g, p)
    assert "f1_NR" in scores
    assert "f1_S" in scores
    assert "f1_A" in scores
    assert "f1_macro" in scores


def test_scores_are_percentages():
    """Scores should be 0-100, not 0-1."""
    scores = compute_acc_f1(["M", "C", "P"], ["M", "C", "P"])
    assert scores["f1_macro"] == pytest.approx(100.0)
    assert all(0 <= v <= 100 for v in scores.values())


def test_format_results_table():
    results = {
        "acc": {"f1_macro": 90.7, "f1_M": 96.4, "f1_C": 82.1, "f1_P": 93.8},
        "ari": {"f1_macro": 84.9, "f1_R": 72.0, "f1_NR": 97.9},
        "arc": {"f1_macro": 50.3, "f1_S": 79.7, "f1_A": 21.0},
        "aric": {"f1_macro": 72.3, "f1_NR": 97.9, "f1_S": 69.3, "f1_A": 49.8},
    }
    table = format_results_table(results)
    assert "ACC" in table
    assert "90.7" in table
    assert "ARI" in table
    assert "ARIC" in table
