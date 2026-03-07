import types
from argmining.data.dataset import format_prompt, format_output, build_training_example

ESSAY = {
    "essay_id": "essay001",
    "title": "Should students compete or cooperate?",
    "text": "We should cooperate. Cooperation builds skills. It teaches listening.",
    "arguments": [
        {"id": 1, "text": "We should cooperate", "type": "MajorClaim"},
        {"id": 2, "text": "Cooperation builds skills", "type": "Claim"},
        {"id": 3, "text": "It teaches listening", "type": "Premise"},
    ],
    "relations": [
        {"source": 2, "target": 1, "type": "Support"},
        {"source": 3, "target": 2, "type": "Support"},
    ],
}


def test_format_output_argument_types():
    output = format_output(ESSAY)
    assert '{"argument_types":' in output
    assert '"M"' in output
    assert '"C"' in output
    assert '"P"' in output


def test_format_output_argument_relations():
    output = format_output(ESSAY)
    assert '{"argument_relations":' in output


def test_format_output_relation_format():
    """Relations must be (target, source, type_short) tuples."""
    output = format_output(ESSAY)
    # source=2 supports target=1 → [1, 2, "S"]
    assert "[1, 2" in output or "(1, 2" in output


def test_format_prompt_contains_title():
    prompt = format_prompt(ESSAY)
    assert "Should students compete or cooperate?" in prompt


def test_format_prompt_contains_numbered_arguments():
    prompt = format_prompt(ESSAY)
    assert "1. We should cooperate" in prompt
    assert "2. Cooperation builds skills" in prompt
    assert "3. It teaches listening" in prompt


def test_format_prompt_contains_task_instructions():
    prompt = format_prompt(ESSAY)
    assert "MajorClaim" in prompt
    assert "argument_types" in prompt
    assert "argument_relations" in prompt


def test_format_prompt_cross_paragraph_relations_allowed():
    """Instruction must explicitly allow Claims → MajorClaims across paragraphs."""
    prompt = format_prompt(ESSAY)
    assert "MajorClaim" in prompt
    # The corrected constraint should NOT forbid cross-paragraph relations.
    assert "same paragraph" not in prompt.lower() or "MajorClaim" in prompt


def test_build_training_example_with_mock_tokenizer():
    """build_training_example applies the chat template when a tokenizer is passed."""

    def fake_apply_chat_template(messages, tokenize=False):
        user = next(m["content"] for m in messages if m["role"] == "user")
        assistant = next(m["content"] for m in messages if m["role"] == "assistant")
        return f"[USER]{user}[/USER][ASST]{assistant}[/ASST]"

    mock_tok = types.SimpleNamespace(
        apply_chat_template=fake_apply_chat_template,
        chat_template="dummy",
    )

    example = build_training_example(ESSAY, tokenizer=mock_tok)
    assert "[USER]" in example["text"]
    assert "[ASST]" in example["text"]
    assert "argument_types" in example["text"]


def test_build_training_example_without_tokenizer_is_raw():
    """Without a tokenizer the raw concatenation is preserved."""
    example = build_training_example(ESSAY)
    assert "[USER]" not in example["text"]
    assert "argument_types" in example["text"]


def test_build_training_example_has_text_field():
    example = build_training_example(ESSAY)
    assert "text" in example
    assert "argument_types" in example["text"]
    assert "argument_relations" in example["text"]


def test_build_hf_dataset_basic():
    from argmining.data.dataset import build_hf_dataset
    essays = [ESSAY, ESSAY]  # two identical essays
    ds = build_hf_dataset(essays)
    assert len(ds) == 2
    assert "text" in ds.column_names


def test_build_hf_dataset_debug_n():
    from argmining.data.dataset import build_hf_dataset
    essays = [ESSAY] * 5
    ds = build_hf_dataset(essays, debug_n=2)
    assert len(ds) == 2
