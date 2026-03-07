# src/argmining/data/dataset.py
import json
from typing import Any

TYPE_SHORT = {"MajorClaim": "M", "Claim": "C", "Premise": "P"}
REL_SHORT = {"Support": "S", "Attack": "A"}

# Instruction matches the paper's Appendix Prompt 1 structure exactly:
# - No full essay embedded in the instruction; only a compact output-only demo.
# - Cross-paragraph claim → major-claim relations are explicitly permitted.
INSTRUCTION = """\
### You are an expert in Argument Mining tasked with analyzing argumentative structures in essays.

INPUT:
You will receive:
- An essay title.
- The complete essay text.
- An enumerated list of identified arguments extracted from the essay.

TASK 1: Argument Classification
- Classify each argument in the essay into one of the following categories: "MajorClaim"(M), "Claim"(C) or "Premise"(P).
- MajorClaim (M): The main stance or position that the author wants to prove in the essay. Usually appears in the introduction and/or conclusion.
- Claim (C): A statement that directly supports or attacks the major claim. Claims are controversial assertions that require further evidence.
- Premise (P): A reason or evidence that directly supports or attacks a claim or another premise.
- You must return a list of argument types in following JSON format: {"argument_types": [argument_types (str), argument_types (str), ..., argument_types (str)]}

TASK 2: Argument Relations Identification and Classification
- Identify relationships between arguments by determining which arguments support or attack other arguments.
- For each related argument pair, classify the relationship as either: "Support"(S) or "Attack"(A).
- IMPORTANT: Premises can only relate to arguments within the same paragraph. Claims can also relate to MajorClaims across paragraphs.
- You must return a list of triplets in the following JSON format: {"argument_relations": [(target_index (int), source_index (int), relation_type (str)), (target_index (int), source_index (int), relation_type (str)), ...]}
- Note: Indices are 1-based, referring to the position in the provided arguments list.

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


def build_training_example(essay: dict[str, Any], tokenizer=None) -> dict[str, str]:
    """Build a single training example.

    If a tokenizer is provided the prompt+output are wrapped in the model's
    chat template (user → assistant turns), which matches how instruction-tuned
    models like LLaMA-3-Instruct were originally trained.  Without a tokenizer
    the raw concatenation is used (backward-compatible, useful for tests).
    """
    prompt = format_prompt(essay)
    output = format_output(essay)
    if tokenizer is not None and hasattr(tokenizer, "apply_chat_template"):
        messages = [
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": output},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False)
    else:
        text = prompt + output
    return {"text": text}


def build_hf_dataset(essays: list[dict], debug_n: int = 0, tokenizer=None):
    """Build a HuggingFace Dataset from a list of essay dicts.

    Pass ``tokenizer`` to apply the model's chat template to each example.
    """
    from datasets import Dataset
    examples = [build_training_example(e, tokenizer) for e in essays]
    if debug_n > 0:
        examples = examples[:debug_n]
    return Dataset.from_list(examples)
