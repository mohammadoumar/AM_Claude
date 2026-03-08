# src/argmining/training/train.py
"""QLoRA fine-tuning via PEFT + TRL SFTTrainer."""
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

from argmining.utils.device import get_device, use_quantization
from argmining.utils.logging import get_logger

logger = get_logger(__name__)

# LoRA+ is available in peft >= 0.10.0.  Imported lazily so the rest of the
# module works even if an older version is installed (falls back to standard).
try:
    from peft.optimizers import create_loraplus_optimizer
    _LORAPLUS_AVAILABLE = True
except ImportError:
    _LORAPLUS_AVAILABLE = False


def load_tokenizer(cfg: dict):
    """Load only the tokenizer (no model weights).

    Useful for formatting datasets before the model is loaded.
    """
    model_id = cfg["model"]
    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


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

    tokenizer = load_tokenizer(cfg)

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
        fp16=use_quantization(),
        logging_steps=10,
        save_strategy="epoch",
        report_to="none",
        # max_seq_length=2048, # XXX not supported by SFTConfig
        dataset_text_field="text",
    )


def _build_loraplus_optimizer(model, cfg: dict):
    """Return a LoRA+ optimizer, or None if the ratio is ≤ 1 or unavailable.

    LoRA+ (Hayou et al., 2024) uses a higher learning rate for the LoRA B
    matrices than for A matrices (ratio = η_B / η_A).  The paper sets
    loraplus_lr_ratio = 16.0 via LLaMA-Factory; we replicate this here using
    peft.optimizers.create_loraplus_optimizer (peft >= 0.10.0).

    The model passed in must already be a PeftModel (i.e. PEFT has been applied
    before this call).
    """
    ratio = cfg.get("loraplus_lr_ratio", 1.0)
    if ratio <= 1.0:
        return None

    if not _LORAPLUS_AVAILABLE:
        logger.warning(
            f"loraplus_lr_ratio={ratio} is set but "
            "'peft.optimizers.create_loraplus_optimizer' is not available "
            "(requires peft >= 0.10.0).  Falling back to standard AdamW. "
            "Install a newer peft version to enable LoRA+."
        )
        return None

    lr = float(cfg.get("learning_rate", 5e-5))

    # Use 8-bit AdamW when training with 4-bit quantisation (matches paper).
    optimizer_cls = torch.optim.AdamW
    if use_quantization():
        try:
            import bitsandbytes as bnb
            optimizer_cls = bnb.optim.AdamW8bit
        except ImportError:
            logger.warning("bitsandbytes not found; using torch.optim.AdamW for LoRA+.")

    optimizer = create_loraplus_optimizer(
        model,
        optimizer_cls=optimizer_cls,
        lr=lr,
        loraplus_lr_ratio=ratio,
    )
    logger.info(f"Using LoRA+ optimizer (lr={lr}, loraplus_lr_ratio={ratio})")
    return optimizer


def run_training(cfg: dict, train_dataset, eval_dataset=None):
    """Run QLoRA fine-tuning, with LoRA+ if loraplus_lr_ratio > 1."""
    model, tokenizer = load_model_and_tokenizer(cfg)
    lora_cfg = get_lora_config(cfg)
    training_args = get_training_args(cfg)

    # LoRA+ requires the PeftModel to exist before the optimizer is built.
    # We therefore apply PEFT manually when loraplus_lr_ratio > 1 and pass
    # peft_config=None to SFTTrainer so it does not re-wrap the model.
    loraplus_ratio = cfg.get("loraplus_lr_ratio", 1.0)
    peft_config_for_trainer = lora_cfg
    optimizers = (None, None)

    if loraplus_ratio > 1.0:
        model = get_peft_model(model, lora_cfg)
        peft_config_for_trainer = None  # already wrapped
        optimizer = _build_loraplus_optimizer(model, cfg)
        if optimizer is not None:
            optimizers = (optimizer, None)

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        peft_config=peft_config_for_trainer,
        # tokenizer=tokenizer, # XXX not supported by current SFTTrainer
        processing_class=tokenizer, # XXX hack to pass tokenizer for data processing
        optimizers=optimizers,
    )

    logger.info("Starting training...")
    trainer.train()
    logger.info(f"Saving model to {training_args.output_dir}")
    trainer.save_model()
    tokenizer.save_pretrained(training_args.output_dir)
