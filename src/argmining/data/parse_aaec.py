import json
from pathlib import Path
from typing import Any

from argmining.utils.logging import get_logger

logger = get_logger(__name__)

RELATION_TYPE_MAP = {
    "supports": "Support",
    "attacks": "Attack",
}


def parse_ann_file(ann_path: Path) -> tuple[list[dict], list[dict]]:
    """Parse a .ann file into (components, relations)."""
    components = []
    relations = []

    # Try UTF-8 first, fallback to latin-1
    try:
        text = ann_path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        text = ann_path.read_text(encoding="latin-1")

    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue

        if line.startswith("T"):
            parts = line.split("\t")

            if len(parts) < 2:
                continue  # skip malformed lines

            ann_id = parts[0]

            type_span = parts[1].split()
            if len(type_span) == 0:
                continue

            comp_type = type_span[0]
            try:
                start = int(type_span[1])
            except (IndexError, ValueError):
                continue

            text = parts[2] if len(parts) > 2 else ""

            components.append({
                "id": ann_id,
                "type": comp_type,
                "text": text,
                "start": start,
            })

        elif line.startswith("R"):
            parts = line.split("\t")

            if len(parts) < 2:
                continue

            rel_parts = parts[1].split()
            if len(rel_parts) < 3:
                continue

            rel_type = RELATION_TYPE_MAP.get(rel_parts[0], rel_parts[0])
            src = rel_parts[1].replace("Arg1:", "")
            tgt = rel_parts[2].replace("Arg2:", "")

            relations.append({
                "source": src,
                "target": tgt,
                "type": rel_type,
            })

    return components, relations


def parse_essay_pair(
    txt_path: Path, ann_path: Path, essay_id: str
) -> dict[str, Any]:
    """Parse a (txt, ann) pair into a structured essay dict."""
    txt_path, ann_path = Path(txt_path), Path(ann_path)
    # text = txt_path.read_text().strip() # encoding issues
    try:
        text = txt_path.read_text(encoding="utf-8").strip()
    except UnicodeDecodeError:
        text = txt_path.read_text(encoding="latin-1").strip()

    lines = text.split("\n")
    title = lines[0].strip() if lines else ""

    components, raw_relations = parse_ann_file(ann_path)
    components = sorted(components, key=lambda c: c["start"]) # sort AC's by their position in the essay

    # Build T-id → 1-based integer index map
    id_map = {comp["id"]: i + 1 for i, comp in enumerate(components)}

    # arguments = [
    #     {"id": id_map[comp["id"]], "text": comp["text"], "type": comp["type"]}
    #     for comp in components
    # ]
    arguments = [
        {
            "id": id_map[comp["id"]],
            "text": comp["text"],
            "type": comp["type"],
        }
        for comp in components
    ]

    relations = [
        {
            "source": id_map[rel["source"]],
            "target": id_map[rel["target"]],
            "type": rel["type"],
        }
        for rel in raw_relations
        if rel["source"] in id_map and rel["target"] in id_map
    ]

    return {
        "essay_id": essay_id,
        "title": title,
        "text": text,
        "arguments": arguments,
        "relations": relations,
    }


def load_split(data_dir: Path, split_file: Path) -> list[dict]:
    """Load essays listed in a split file (one essay_id per line).

    Looks for pre-processed JSON files first (essay_id.json),
    then falls back to raw .txt/.ann pairs.
    """
    data_dir = Path(data_dir)
    essay_ids = [l.strip() for l in split_file.read_text().splitlines() if l.strip()]
    essays = []
    for essay_id in essay_ids:
        json_path = data_dir / f"{essay_id}.json"
        ann_path = data_dir / f"{essay_id}.ann"
        txt_path = data_dir / f"{essay_id}.txt"

        if json_path.exists():
            with open(json_path) as f:
                essays.append(json.load(f))
        elif ann_path.exists() and txt_path.exists():
            essays.append(parse_essay_pair(txt_path, ann_path, essay_id))
        else:
            logger.warning(
                f"Skipping essay '{essay_id}': no .json or .txt/.ann pair found in {data_dir}"
            )
    return essays
