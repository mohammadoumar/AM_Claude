# ArgMining Reproduction — Design Document

**Date**: 2026-03-06
**Goal**: Reproduce Table 2 (AAEC essay level) results for LLaMA-3-8B from the paper *"Unified Argument Mining Pipeline as Text Generation with LLMs"*

---

## 1. Scope

- **Model**: `meta-llama/Meta-Llama-3-8B-Instruct`
- **Dataset**: AAEC (Argument Annotated Essay Corpus), essay level only
- **Target metrics** (macro-F1):
  - ACC: 90.7 | ARI: 84.9 | ARC: 50.3 | ARIC: 72.3

---

## 2. Architecture

**Approach B — Modular research repo with YAML configs**

Stack:
- Python package manager: `uv`
- Training: HuggingFace `transformers` + `peft` (QLoRA) + `trl` (SFTTrainer)
- Quantization: BitsAndBytes 4-bit on CUDA, full precision on MPS/CPU
- Config: YAML per experiment
- Device: auto-detect CUDA → MPS → CPU

---

## 3. Directory Structure

```
ArgMining/
├── pyproject.toml
├── README.md
├── .gitignore
├── configs/
│   ├── base.yaml
│   └── experiments/
│       ├── llama3-8b-aaec-essay.yaml
│       └── llama3-8b-aaec-debug.yaml
├── data/
│   ├── raw/                        # gitignored
│   └── processed/                  # gitignored
├── src/
│   └── argmining/
│       ├── data/
│       │   ├── download.py         # fetch AAEC zip from TU Darmstadt
│       │   ├── parse_aaec.py       # parse .ann/.txt → structured dicts
│       │   └── dataset.py          # HuggingFace Dataset + prompt formatter
│       ├── training/
│       │   ├── train.py            # QLoRA fine-tuning via SFTTrainer
│       │   └── collator.py         # causal LM data collator
│       ├── evaluation/
│       │   ├── predict.py          # inference: generate for test set
│       │   ├── postprocess.py      # parse JSON outputs, align preds/grounds
│       │   └── metrics.py          # compute ACC/ARI/ARC/ARIC macro-F1
│       └── utils/
│           ├── config.py           # load + validate YAML config
│           ├── device.py           # CUDA → MPS → CPU detection
│           └── logging.py          # logging setup
├── scripts/
│   ├── download_data.py
│   ├── train.py
│   └── evaluate.py
├── slurm/
│   ├── train_llama3_8b.slurm
│   └── evaluate.slurm
├── outputs/                        # gitignored
└── docs/
    └── plans/
```

---

## 4. Data Pipeline

**Source**: AAEC dataset from TU Darmstadt
**Format**: `.txt` (essay text) + `.ann` (annotations)
- `T` lines: argument spans + type (MajorClaim, Claim, Premise)
- `R` lines: relations (Support, Attack)

**Split**: 322 train / 80 test (standard Stab & Gurevych 2017 split). 10% of train held out as dev.

**Parsed structure per essay**:
```python
{
  "essay_id": "essay001",
  "title": "...",
  "text": "...",
  "arguments": [{"id": 1, "text": "...", "type": "MajorClaim"}, ...],
  "relations": [{"source": 2, "target": 1, "type": "Support"}, ...]
}
```

**Prompt format** (2-step, essay level, from paper Appendix):
- `instruction`: system role + ACC task definition + ARIC task definition + example output
- `input`: essay title + essay text + numbered argument list
- `output`: two JSON lines:
  - `{"argument_types": ["M", "C", "P", ...]}`
  - `{"argument_relations": [(target_idx, source_idx, "S"/"A"), ...]}`

During training: full prompt+output is provided (output tokens trained, prompt tokens masked).
During inference: prompt only, model generates output.

---

## 5. Training Pipeline

**Model loading**:
- CUDA: `BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16)`
- MPS/CPU: full precision (debug only)

**LoRA config**:
```yaml
lora_target: all        # all linear layers
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
loraplus_lr_ratio: 16.0
```

**Experiment config** (`llama3-8b-aaec-essay.yaml`):
```yaml
model: meta-llama/Meta-Llama-3-8B-Instruct
dataset: aaec
level: essay
num_train_epochs: 5
per_device_train_batch_size: 2
gradient_accumulation_steps: 4
learning_rate: 5e-5
lr_scheduler_type: cosine
warmup_ratio: 0.1
max_grad_norm: 1.0
loraplus_lr_ratio: 16.0
fp16: true
```

**Debug config** (`llama3-8b-aaec-debug.yaml`): 10 samples, 1 epoch, no quantization.

---

## 6. Evaluation Pipeline

**Inference**: greedy decoding (`do_sample=False`) on test set, outputs saved to `outputs/<exp>/predictions.json`.

**Post-processing** (exact paper method):
- **ACC**: align pred/ground list lengths (truncate or pad with wrong labels), compute macro-F1 per class (C, M, P)
- **ARI**: enumerate all AC pairs, label R/NR from predicted triplets, compute macro-F1 (NR, R)
- **ARC**: for each ground pair (i,j,X), find predicted type; if missing, use opposite class. Compute macro-F1 (A, S)
- **ARIC**: enumerate all AC pairs, label NR/S/A from predictions, compute 3-class macro-F1

**Metrics**: `sklearn.metrics.f1_score(average='macro')`. Results saved to `outputs/<exp>/results.json`.

---

## 7. SLURM (JeanZay)

- Partition: `gpu_p5` (H100 80GB)
- 1 node, 1 GPU
- Load modules: `python`, `cuda`
- Activate uv venv, run `scripts/train.py --config configs/experiments/llama3-8b-aaec-essay.yaml`

---

## 8. Decisions Log

| Decision | Choice | Reason |
|----------|--------|--------|
| Training framework | HuggingFace + PEFT + TRL | Transparent, extensible, no black-box |
| Quantization | BitsAndBytes 4-bit | Standard HF stack, works on CUDA, graceful fallback |
| Config system | YAML per experiment | Reproducible, versionable, no Hydra overhead |
| AAEC level | Essay only | Simpler output schema, better numbers, cleaner baseline |
| Local device | CUDA → MPS → CPU | MacBook Pro support + JeanZay H100 |
| Data download | Auto-download script | Fully self-contained repo |
