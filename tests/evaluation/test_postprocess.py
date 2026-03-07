from argmining.evaluation.postprocess import (
    parse_model_output,
    align_acc,
    build_ari_labels,
    build_arc_labels,
    build_aric_labels,
)


# --- parse_model_output ---

def test_parse_valid_output():
    output = (
        '{"argument_types": ["M", "C", "P"]}\n'
        '{"argument_relations": [[1, 2, "S"], [3, 2, "S"]]}'
    )
    types, relations = parse_model_output(output, n_args=3)
    assert types == ["M", "C", "P"]
    assert relations == [(1, 2, "S"), (3, 2, "S")]


def test_parse_output_handles_malformed_json():
    output = "GARBAGE"
    types, relations = parse_model_output(output, n_args=3)
    assert len(types) == 3  # padded with dummy
    assert relations == []


def test_parse_output_accepts_relation_types_key():
    """Parser must accept 'relation_types' as a synonym for 'argument_relations'.

    The paper's Appendix Prompt 1 uses 'relation_types' in the full training
    example, so models may output either key.
    """
    output = (
        '{"argument_types": ["M", "C", "P"]}\n'
        '{"relation_types": [[1, 2, "S"], [3, 2, "S"]]}'
    )
    types, relations = parse_model_output(output, n_args=3)
    assert types == ["M", "C", "P"]
    assert relations == [(1, 2, "S"), (3, 2, "S")]


# --- align_acc ---

def test_align_acc_truncates_extra_preds():
    grounds = ["M", "C", "P"]
    preds = ["M", "C", "P", "P", "C"]  # too long
    aligned = align_acc(list(preds), grounds)
    assert aligned == ["M", "C", "P"]


def test_align_acc_pads_short_preds():
    grounds = ["M", "C", "P"]
    preds = ["M"]  # too short
    original_preds = list(preds)
    aligned = align_acc(list(preds), grounds)
    assert len(aligned) == 3
    assert aligned[0] == "M"
    # padded elements must be wrong (not equal to ground)
    assert aligned[1] != "C"
    assert aligned[2] != "P"
    # original must not be mutated
    assert preds == original_preds


def test_align_acc_raises_on_unknown_label():
    import pytest
    grounds = ["M", "UNKNOWN"]
    preds = ["M"]
    with pytest.raises(ValueError, match="UNKNOWN"):
        align_acc(preds, grounds)


# --- build_ari_labels ---

def test_build_ari_labels_all_nr():
    g_labels, p_labels = build_ari_labels([], [], n_args=2)
    assert all(l == "NR" for l in g_labels)
    assert all(l == "NR" for l in p_labels)


def test_build_ari_labels_correct():
    ground_relations = [(1, 2, "S"), (3, 2, "S")]
    pred_relations = [(1, 2, "S")]  # missed (3,2)
    n_args = 3
    g_labels, p_labels = build_ari_labels(ground_relations, pred_relations, n_args)
    assert len(g_labels) == len(p_labels)
    # 3 args → 6 ordered pairs
    assert len(g_labels) == 6
    # ground has 2 related pairs → 2 "R" labels
    assert g_labels.count("R") == 2
    # pred has 1 related pair → 1 "R" label
    assert p_labels.count("R") == 1


# --- build_arc_labels ---

def test_build_arc_labels_found():
    ground = [(1, 2, "S"), (3, 1, "A")]
    pred = [(1, 2, "S"), (3, 1, "S")]  # (3,1) wrong type
    g, p = build_arc_labels(ground, pred)
    assert g == ["S", "A"]
    assert p == ["S", "S"]


def test_build_arc_labels_missing_pred():
    ground = [(1, 2, "S")]
    pred = []  # model missed it
    g, p = build_arc_labels(ground, pred)
    assert g == ["S"]
    assert p == ["A"]  # opposite of S


def test_build_arc_labels_attack_missing():
    ground = [(1, 2, "A")]
    pred = []
    g, p = build_arc_labels(ground, pred)
    assert g == ["A"]
    assert p == ["S"]  # opposite of A


# --- build_aric_labels ---

def test_build_aric_labels_basic():
    ground_relations = [(1, 2, "S")]
    pred_relations = [(1, 2, "A")]  # wrong type
    n_args = 3
    g, p = build_aric_labels(ground_relations, pred_relations, n_args)
    assert len(g) == len(p)
    # 3 args → 6 ordered pairs
    assert len(g) == 6


def test_build_aric_labels_correct_labels():
    ground_relations = [(1, 2, "S"), (3, 1, "A")]
    pred_relations = [(1, 2, "S")]  # missed (3,1)
    n_args = 3
    g, p = build_aric_labels(ground_relations, pred_relations, n_args)
    # Ground pair (1,2) = "S", pred (1,2) = "S"
    # Ground pair (3,1) = "A", pred (3,1) = "NR"
    # Verify at least one "S" in ground and one "NR" for missed pred
    assert "S" in g
    assert "A" in g
    assert "NR" in p  # missed pair
