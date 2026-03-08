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
- Classify each argument in the essay into one of the following categories: "MajorClaim" (M), "Claim" (C) or "Premise" (P).
- MajorClaim (M): The main stance or position that the author wants to prove in the essay. Usually appears in the introduction and/or conclusion.
- Claim (C): A statement that directly supports or attacks the major claim. Claims are controversial assertions that require further evidence.
- Premise (P): A reason or evidence that directly supports or attacks a claim or another premise.
- You must return a list of argument types in following JSON format: {"argument_types": [argument_types (str), argument_types (str), ..., argument_types (str)]}

TASK 2: Argument Relations Identification and Classification
- Identify relationships between arguments by determining which arguments support or attack other arguments.
- For each related argument pair, classify the relationship as either: "Support" (S) or "Attack" (A).
- IMPORTANT: Premises can only relate to arguments within the same paragraph. Claims can also relate to MajorClaims across paragraphs.
- You must return a list of triplets in the following JSON format: {"argument_relations": [(target_index (int), source_index (int), relation_type (str)), (target_index (int), source_index (int), relation_type (str)), ...]}
- Note: Indices are 1-based, referring to the position in the provided arguments list.

Example:

### Essay title: 
Should students be taught to compete or to cooperate?

### Essay text:
Should students be taught to compete or to cooperate?

It is always said that competition can effectively promote the development of economy. In order to survive in the competition, companies continue to improve their products and service, and as a result, the whole society prospers. However, when we discuss the issue of competition or cooperation, what we are concerned about is not the whole society, but the development of an individual's whole life. From this point of view, I firmly believe that we should attach more importance to cooperation during primary education.
First of all, through cooperation, children can learn about interpersonal skills which are significant in the future life of all students. What we acquired from team work is not only how to achieve the same goal with others but more importantly, how to get along with others. During the process of cooperation, children can learn about how to listen to opinions of others, how to communicate with others, how to think comprehensively, and even how to compromise with other team members when conflicts occurred. All of these skills help them to get on well with other people and will benefit them for the whole life.
On the other hand, the significance of competition is that how to become more excellence to gain the victory. Hence it is always said that competition makes the society more effective. However, when we consider about the question that how to win the game, we always find that we need the cooperation. The greater our goal is, the more competition we need. Take Olympic games which is a form of competition for instance, it is hard to imagine how an athlete could win the game without the training of his or her coach, and the help of other professional staffs such as the people who take care of his diet, and those who are in charge of the medical care. The winner is the athlete but the success belongs to the whole team. Therefore without the cooperation, there would be no victory of competition.
Consequently, no matter from the view of individual development or the relationship between competition and cooperation we can receive the same conclusion that a more cooperative attitudes towards life is more profitable in one's success.

### List of arguments in the essay:
1. we should attach more importance to cooperation during primary education
2. through cooperation, children can learn about interpersonal skills which are significant in the future life of all students
3. What we acquired from team work is not only how to achieve the same goal with others but more importantly, how to get along with others
4. During the process of cooperation, children can learn about how to listen to opinions of others, how to communicate with others, how to think comprehensively, and even how to compromise with other team members when conflicts occurred
5. All of these skills help them to get on well with other people and will benefit them for the whole life
6. the significance of competition is that how to become more excellence to gain the victory
7. competition makes the society more effective
8. when we consider about the question that how to win the game, we always find that we need the cooperation
9. Take Olympic games which is a form of competition for instance, it is hard to imagine how an athlete could win the game without the training of his or her coach, and the help of other professional staffs such as the people who take care of his diet, and those who are in charge of the medical care
10. without the cooperation, there would be no victory of competition
11. a more cooperative attitudes towards life is more profitable in one's success

### Output:
{"argument_types": ["M", "C", "P", "P", "P", "P", "C", "P", "P", "C", "M"]}
{"argument_relations": [[2, 3, "S"], [2, 4, "S"], [2, 5, "S"], [10, 9, "S"], [10, 8, "S"], [7, 6, "S"]]}

Here is the essay title, essay text and the list of arguments. Please provide the output in the specified JSON format without any additional commentary or explanation.
"""


def format_prompt(essay: dict[str, Any]) -> str:
    """Format the instruction + input portion of the prompt."""
    args_list = "\n".join(
        f"{arg['id']}. {arg['text']}" for arg in essay["arguments"]
    )
    return (
        f"{INSTRUCTION}\n"
        f"### Essay title:\n{essay['title']}\n\n"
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
        
        if hasattr(tokenizer, "chat_template") and tokenizer.chat_template is not None:
            text = tokenizer.apply_chat_template(messages, tokenize=False)
        else:
            # Fallback for non-chat models like tiny-gpt2
            text = ""
            for m in messages:
                text += f"{m['role'].upper()}: {m['content']}\n"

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

# if __name__ == "__main__": # uncomment for quick local test prompt formatting
    
#     import json
#     from pathlib import Path

#     essay_path = Path(__file__).parent.parent.parent.parent / "data" / "processed" / "aaec" / "essays" / "essay001.json"
#     essay = json.loads(essay_path.read_text())
#     example = build_training_example(essay)
#     print(example["text"])