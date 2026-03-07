"""
Post-processing logic matching the paper exactly.
All four metrics: ACC, ARI, ARC, ARIC.
"""
import json
import re
from typing import Any

OPPOSITE = {"S": "A", "A": "S"}
ACC_WRONG = {"M": "C", "C": "P", "P": "C"}  # for padding wrong labels


def parse_model_output(
    output: str, n_args: int
) -> tuple[list[str], list[tuple]]:
    """
    Parse model-generated text into argument types and relation triplets.
    Returns (types, relations) with graceful fallback on parse errors.
    """
    types: list[str] = []
    relations: list[tuple] = []

    for line in output.strip().split("\n"):
        line = line.strip()
        if not line:
            continue
        # Try parsing the line directly, then try extracting a JSON substring
        obj = None
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            m = re.search(r'\{.*\}', line)
            if m:
                try:
                    obj = json.loads(m.group())
                except json.JSONDecodeError:
                    pass
        if obj is None:
            continue
        if "argument_types" in obj:
            types = obj["argument_types"]
        elif "argument_relations" in obj:
            relations = [tuple(r) for r in obj["argument_relations"]]
        elif "relation_types" in obj:
            # The paper's Appendix Prompt 1 uses "relation_types" as the output
            # key in the full training example, despite the instruction specifying
            # "argument_relations".  Accept both so that models fine-tuned with
            # either convention are evaluated correctly.
            relations = [tuple(r) for r in obj["relation_types"]]

    # Fallback: if types empty, fill with dummy wrong labels
    if not types:
        types = ["P"] * n_args

    return types, relations


def align_acc(preds: list[str], grounds: list[str]) -> list[str]:
    """
    Align predicted type list to ground truth length.
    Returns a new list — does not mutate inputs.
    Truncates if longer; pads with wrong labels if shorter.
    """
    result = list(preds)  # work on a copy
    if len(result) > len(grounds):
        return result[: len(grounds)]
    while len(result) < len(grounds):
        correct = grounds[len(result)]
        wrong = ACC_WRONG.get(correct)
        if wrong is None:
            raise ValueError(f"Unknown ground truth label '{correct}' — expected one of {list(ACC_WRONG)}")
        result.append(wrong)
    return result


def _enumerate_pairs(n_args: int) -> list[tuple[int, int]]:
    """All ordered pairs (i, j) with i != j, 1-indexed."""
    return [
        (i, j)
        for i in range(1, n_args + 1)
        for j in range(1, n_args + 1)
        if i != j
    ]


def build_ari_labels(
    ground_relations: list[tuple],
    pred_relations: list[tuple],
    n_args: int,
) -> tuple[list[str], list[str]]:
    """Build ARI ground/pred label lists over all ordered pairs."""
    ground_pairs = {(r[0], r[1]) for r in ground_relations}
    pred_pairs = {(r[0], r[1]) for r in pred_relations}
    all_pairs = _enumerate_pairs(n_args)
    g_labels = ["R" if p in ground_pairs else "NR" for p in all_pairs]
    p_labels = ["R" if p in pred_pairs else "NR" for p in all_pairs]
    return g_labels, p_labels


def build_arc_labels(
    ground_relations: list[tuple],
    pred_relations: list[tuple],
) -> tuple[list[str], list[str]]:
    """
    Build ARC labels anchored to ground truth related pairs.
    For each (i,j,X) in ground: use predicted type if found, else opposite(X).
    """
    pred_map = {(r[0], r[1]): r[2] for r in pred_relations}
    g_labels = []
    p_labels = []
    for rel in ground_relations:
        tgt, src, gtype = rel[0], rel[1], rel[2]
        g_labels.append(gtype)
        ptype = pred_map.get((tgt, src), OPPOSITE.get(gtype, gtype))
        p_labels.append(ptype)
    return g_labels, p_labels


def build_aric_labels(
    ground_relations: list[tuple],
    pred_relations: list[tuple],
    n_args: int,
) -> tuple[list[str], list[str]]:
    """Build ARIC labels (NR/S/A) over all ordered pairs."""
    ground_map = {(r[0], r[1]): r[2] for r in ground_relations}
    pred_map = {(r[0], r[1]): r[2] for r in pred_relations}
    all_pairs = _enumerate_pairs(n_args)
    g_labels = [ground_map.get(p, "NR") for p in all_pairs]
    p_labels = [pred_map.get(p, "NR") for p in all_pairs]
    return g_labels, p_labels
