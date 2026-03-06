# src/argmining/data/dataset.py
import json
from typing import Any

TYPE_SHORT = {"MajorClaim": "M", "Claim": "C", "Premise": "P"}
REL_SHORT = {"Support": "S", "Attack": "A"}

INSTRUCTION = """\
### You are an expert in Argument Mining tasked with analyzing argumentative structures in essays.

INPUT:
You will receive:
- An essay title.
- The complete essay text.
- An enumerated list of identified arguments extracted from the essay.

TASK 1: Argument Classification
- Classify each argument into one of: "MajorClaim"(M), "Claim"(C) or "Premise"(P).
- MajorClaim (M): The main stance the author wants to prove. Usually in intro/conclusion.
- Claim (C): A statement that directly supports or attacks the major claim.
- Premise (P): A reason or evidence that supports or attacks a claim or another premise.
- Return a JSON: {"argument_types": [type, type, ...]}

TASK 2: Argument Relations Identification and Classification
- Identify relationships between arguments (Support or Attack).
- IMPORTANT: Only arguments in the same paragraph can be related (intra-paragraph).
- Return a JSON: {"argument_relations": [(target_index, source_index, relation_type), ...]}
- Indices are 1-based, referring to the provided arguments list.

Example:

### Output:
{"argument_types": ["M", "M", "C", "P", "P", "P", "C", "P", "P", "P", "C"]}
{"argument_relations": [[4, 3, "S"], [5, 3, "A"], [6, 3, "S"], [10, 11, "S"], [9, 11, "A"], [8, 7, "S"]]}
"""


def format_prompt(essay: dict[str, Any]) -> str:
    """Format the instruction + input portion of the prompt."""
    args_list = "\n".join(
        f"{arg['id']}. {arg['text']}" for arg in essay["arguments"]
    )
    return (
        f"{INSTRUCTION}\n"
        f"### Essay title: {essay['title']}\n\n"
        f"### Essay text:\n{essay['text']}\n\n"
        f"### List of arguments in the essay:\n{args_list}\n\n"
        f"### Output:\n"
    )


def format_output(essay: dict[str, Any]) -> str:
    """Format the structured JSON output for training."""
    types = [TYPE_SHORT.get(arg["type"], arg["type"]) for arg in essay["arguments"]]
    relations = [
        [rel["target"], rel["source"], REL_SHORT.get(rel["type"], rel["type"])]
        for rel in essay["relations"]
    ]
    types_str = json.dumps({"argument_types": types})
    relations_str = json.dumps({"argument_relations": relations})
    return f"{types_str}\n{relations_str}"


def build_training_example(essay: dict[str, Any]) -> dict[str, str]:
    """Build a single training example: prompt + output concatenated."""
    prompt = format_prompt(essay)
    output = format_output(essay)
    return {"text": prompt + output}


def build_hf_dataset(essays: list[dict], debug_n: int = 0):
    """Build a HuggingFace Dataset from a list of essay dicts."""
    from datasets import Dataset
    examples = [build_training_example(e) for e in essays]
    if debug_n > 0:
        examples = examples[:debug_n]
    return Dataset.from_list(examples)
