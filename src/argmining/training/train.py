# src/argmining/training/train.py
"""QLoRA fine-tuning via PEFT + TRL SFTTrainer."""
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig
from trl import SFTTrainer, SFTConfig

from argmining.utils.device import get_device, use_quantization
from argmining.utils.logging import get_logger

logger = get_logger(__name__)


def load_model_and_tokenizer(cfg: dict):
    """Load model with 4-bit quantization on CUDA, full precision on MPS/CPU."""
    model_id = cfg["model"]
    device = get_device()
    logger.info(f"Loading model {model_id} on {device}")

    quant_config = None
    if use_quantization():
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        quantization_config=quant_config,
        device_map="auto" if device == "cuda" else None,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        trust_remote_code=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    return model, tokenizer


def get_lora_config(cfg: dict) -> LoraConfig:
    """Build LoRA config from experiment config."""
    return LoraConfig(
        r=cfg.get("lora_r", 16),
        lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )


def get_training_args(cfg: dict) -> SFTConfig:
    """Build SFTConfig (TrainingArguments subclass) from experiment config."""
    output_dir = cfg.get("output_dir", "outputs/experiment")
    return SFTConfig(
        output_dir=output_dir,
        num_train_epochs=cfg.get("num_train_epochs", 5),
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 2),
        gradient_accumulation_steps=cfg.get("gradient_accumulation_steps", 4),
        learning_rate=float(cfg.get("learning_rate", 5e-5)),
        lr_scheduler_type=cfg.get("lr_scheduler_type", "cosine"),
        warmup_ratio=cfg.get("warmup_ratio", 0.1),
        max_grad_norm=cfg.get("max_grad_norm", 1.0),
        fp16=cfg.get("fp16", False) and use_quantization(),
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        max_seq_length=2048,
        dataset_text_field="text",
    )


def run_training(cfg: dict, train_dataset, eval_dataset=None):
    """Run QLoRA fine-tuning."""
    model, tokenizer = load_model_and_tokenizer(cfg)
    lora_cfg = get_lora_config(cfg)
    training_args = get_training_args(cfg)

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=lora_cfg,
        tokenizer=tokenizer,
    )

    logger.info("Starting training...")
    trainer.train()
    logger.info(f"Saving model to {training_args.output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(training_args.output_dir)
