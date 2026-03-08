# src/argmining/evaluation/predict.py
"""Run inference on test set and save predictions."""
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from argmining.data.dataset import format_prompt
from argmining.utils.device import get_device, use_quantization
from argmining.utils.logging import get_logger

logger = get_logger(__name__)


def load_model_for_inference(model_path: str):
    """Load fine-tuned model for inference."""
    device = get_device()
    logger.info(f"Loading model from {model_path} on {device}")

    quant_config = None
    if use_quantization():
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant_config,
        device_map="auto" if device == "cuda" else None,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        trust_remote_code=True,
    )

    # Move model to correct device (needed for CPU/MPS)
    if device != "cuda":
        model.to(device)

    model.eval()

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    return model, tokenizer, device


def generate_for_essay(
    model, tokenizer, essay: dict, device: str, max_new_tokens: int = 512
) -> str:
    """Generate model output for a single essay.

    Applies the model's chat template (user turn) so that instruction-tuned
    models like LLaMA-3-Instruct receive input in the format they were trained
    on.  Falls back to raw text when the tokenizer has no chat template.
    """
    prompt = format_prompt(essay)

    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template is not None:
        messages = [{"role": "user", "content": prompt}]
        # add_generation_prompt=True appends the assistant header so the model
        # knows to start generating its response immediately.
        formatted = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        formatted = prompt

    inputs = tokenizer(
        formatted, return_tensors="pt", truncation=True, max_length=2048
    )
    if device == "cuda":
        inputs = {k: v.cuda() for k, v in inputs.items()}
    elif device == "mps":
        inputs = {k: v.to("mps") for k, v in inputs.items()}

    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Decode only the newly generated tokens (strip the prompt)
    generated = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def run_inference(essays: list[dict], model_path: str, cfg: dict) -> list[dict]:
    """Run inference on all essays, return list of prediction dicts."""
    model, tokenizer, device = load_model_for_inference(model_path)
    max_new_tokens = cfg.get("max_new_tokens", 512)

    TYPE_SHORT = {"MajorClaim": "M", "Claim": "C", "Premise": "P"}

    predictions = []
    for i, essay in enumerate(essays):
        logger.info(f"Generating {i + 1}/{len(essays)}: {essay['essay_id']}")
        generated = generate_for_essay(model, tokenizer, essay, device, max_new_tokens)

        # Convert ground truth to short codes for metrics
        ground_types_short = [TYPE_SHORT.get(a["type"], a["type"]) for a in essay["arguments"]]
        ground_relations = [
            (r["target"], r["source"], r["type"][0])  # Support->S, Attack->A
            for r in essay["relations"]
        ]

        predictions.append({
            "essay_id": essay["essay_id"],
            "n_args": len(essay["arguments"]),
            "ground_types": ground_types_short,
            "ground_relations": ground_relations,
            "generated": generated,
        })

    return predictions
