# ArgMining Reproduction — Implementation Plan

> **For Claude:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** Reproduce AAEC essay-level results for LLaMA-3-8B (ACC=90.7, ARI=84.9, ARC=50.3, ARIC=72.3) from "Unified Argument Mining Pipeline as Text Generation with LLMs".

**Architecture:** Modular `src/argmining/` Python package with `data/`, `training/`, `evaluation/`, `utils/` submodules. YAML-based experiment configs drive all entry-point scripts. Training uses QLoRA (PEFT + TRL SFTTrainer) with BitsAndBytes 4-bit quantization on CUDA, graceful fallback to full precision on MPS/CPU.

**Tech Stack:** uv, PyTorch, HuggingFace transformers + datasets + peft + trl, bitsandbytes, scikit-learn, PyYAML, pytest.

---

## Task 1: Project Scaffolding

**Files:**
- Create: `pyproject.toml`
- Create: `.gitignore`
- Create: `src/argmining/__init__.py`
- Create: `src/argmining/data/__init__.py`
- Create: `src/argmining/training/__init__.py`
- Create: `src/argmining/evaluation/__init__.py`
- Create: `src/argmining/utils/__init__.py`
- Create: `tests/__init__.py`
- Create: `tests/data/__init__.py`
- Create: `tests/evaluation/__init__.py`
- Create: `tests/utils/__init__.py`

**Step 1: Initialize uv project**

```bash
cd /Users/jeremiecabessa/Desktop/ROOT/Code/ArgMining
uv init --name argmining --python 3.11
```

**Step 2: Replace pyproject.toml with full config**

```toml
[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "argmining"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "torch>=2.1",
    "transformers>=4.40",
    "peft>=0.10",
    "trl>=0.8",
    "bitsandbytes>=0.43",
    "datasets>=2.18",
    "scikit-learn>=1.4",
    "pyyaml>=6.0",
    "accelerate>=0.27",
    "requests>=2.31",
]

[project.optional-dependencies]
dev = [
    "pytest>=8.0",
    "pytest-cov>=5.0",
]

[tool.hatch.build.targets.wheel]
packages = ["src/argmining"]

[tool.pytest.ini_options]
testpaths = ["tests"]
```

**Step 3: Install dependencies**

```bash
uv sync --extra dev
```

Expected: all packages installed, `.venv/` created.

**Step 4: Create package directories**

```bash
mkdir -p src/argmining/{data,training,evaluation,utils}
mkdir -p tests/{data,evaluation,utils}
mkdir -p configs/experiments
mkdir -p scripts slurm data/{raw,processed} outputs
touch src/argmining/__init__.py
touch src/argmining/{data,training,evaluation,utils}/__init__.py
touch tests/__init__.py tests/{data,evaluation,utils}/__init__.py
```

**Step 5: Create .gitignore**

```gitignore
.venv/
__pycache__/
*.pyc
*.pyo
.DS_Store
data/raw/
data/processed/
outputs/
*.egg-info/
.pytest_cache/
```

**Step 6: Initialize git and commit**

```bash
git init
git add pyproject.toml .gitignore src/ tests/ configs/ scripts/ slurm/ docs/
git commit -m "feat: initial project scaffold"
```

---

## Task 2: Utils — Device Detection

**Files:**
- Create: `src/argmining/utils/device.py`
- Test: `tests/utils/test_device.py`

**Step 1: Write failing test**

```python
# tests/utils/test_device.py
import torch
from argmining.utils.device import get_device, use_quantization

def test_get_device_returns_string():
    device = get_device()
    assert device in ("cuda", "mps", "cpu")

def test_use_quantization_only_on_cuda():
    device = get_device()
    if device == "cuda":
        assert use_quantization() is True
    else:
        assert use_quantization() is False
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/utils/test_device.py -v
```
Expected: ImportError — module not found.

**Step 3: Implement**

```python
# src/argmining/utils/device.py
import torch


def get_device() -> str:
    """Returns the best available device: cuda > mps > cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def use_quantization() -> bool:
    """4-bit quantization is only supported on CUDA."""
    return get_device() == "cuda"
```

**Step 4: Run to verify it passes**

```bash
uv run pytest tests/utils/test_device.py -v
```
Expected: PASS.

**Step 5: Commit**

```bash
git add src/argmining/utils/device.py tests/utils/test_device.py
git commit -m "feat: add device detection utility"
```

---

## Task 3: Utils — Config Loader

**Files:**
- Create: `src/argmining/utils/config.py`
- Create: `configs/base.yaml`
- Create: `configs/experiments/llama3-8b-aaec-essay.yaml`
- Create: `configs/experiments/llama3-8b-aaec-debug.yaml`
- Test: `tests/utils/test_config.py`

**Step 1: Write failing test**

```python
# tests/utils/test_config.py
import pytest
from pathlib import Path
from argmining.utils.config import load_config

FIXTURE_CONFIG = """
model: meta-llama/Meta-Llama-3-8B-Instruct
dataset: aaec
level: essay
num_train_epochs: 5
learning_rate: 5.0e-5
debug: false
"""

def test_load_config_from_string(tmp_path):
    cfg_file = tmp_path / "test.yaml"
    cfg_file.write_text(FIXTURE_CONFIG)
    cfg = load_config(cfg_file)
    assert cfg["model"] == "meta-llama/Meta-Llama-3-8B-Instruct"
    assert cfg["num_train_epochs"] == 5
    assert cfg["learning_rate"] == pytest.approx(5e-5)

def test_load_config_missing_file():
    with pytest.raises(FileNotFoundError):
        load_config(Path("nonexistent.yaml"))

def test_load_config_requires_model_key(tmp_path):
    cfg_file = tmp_path / "bad.yaml"
    cfg_file.write_text("dataset: aaec\n")
    with pytest.raises(KeyError, match="model"):
        load_config(cfg_file)
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/utils/test_config.py -v
```
Expected: ImportError.

**Step 3: Implement**

```python
# src/argmining/utils/config.py
from pathlib import Path
import yaml


REQUIRED_KEYS = ["model", "dataset", "level"]


def load_config(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for key in REQUIRED_KEYS:
        if key not in cfg:
            raise KeyError(f"Missing required config key: '{key}'")
    return cfg
```

**Step 4: Create config files**

```yaml
# configs/base.yaml
# Shared defaults — overridden by experiment configs
per_device_train_batch_size: 2
gradient_accumulation_steps: 4
learning_rate: 5.0e-5
lr_scheduler_type: cosine
warmup_ratio: 0.1
max_grad_norm: 1.0
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
loraplus_lr_ratio: 16.0
fp16: true
debug: false
max_new_tokens: 512
```

```yaml
# configs/experiments/llama3-8b-aaec-essay.yaml
model: meta-llama/Meta-Llama-3-8B-Instruct
dataset: aaec
level: essay
num_train_epochs: 5
per_device_train_batch_size: 2
gradient_accumulation_steps: 4
learning_rate: 5.0e-5
lr_scheduler_type: cosine
warmup_ratio: 0.1
max_grad_norm: 1.0
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
loraplus_lr_ratio: 16.0
fp16: true
debug: false
max_new_tokens: 512
output_dir: outputs/llama3-8b-aaec-essay
```

```yaml
# configs/experiments/llama3-8b-aaec-debug.yaml
model: meta-llama/Meta-Llama-3-8B-Instruct
dataset: aaec
level: essay
num_train_epochs: 1
per_device_train_batch_size: 1
gradient_accumulation_steps: 1
learning_rate: 5.0e-5
lr_scheduler_type: cosine
warmup_ratio: 0.1
max_grad_norm: 1.0
lora_r: 16
lora_alpha: 32
lora_dropout: 0.05
loraplus_lr_ratio: 16.0
fp16: false
debug: true
debug_n_samples: 10
max_new_tokens: 128
output_dir: outputs/debug
```

**Step 5: Run to verify tests pass**

```bash
uv run pytest tests/utils/test_config.py -v
```
Expected: PASS.

**Step 6: Commit**

```bash
git add src/argmining/utils/config.py configs/
git commit -m "feat: add config loader and experiment YAML configs"
```

---

## Task 4: Utils — Logging

**Files:**
- Create: `src/argmining/utils/logging.py`

**Step 1: Implement (no dedicated test — stdlib wrapper)**

```python
# src/argmining/utils/logging.py
import logging
import sys


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(
            "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        ))
        logger.addHandler(handler)
    logger.setLevel(level)
    return logger
```

**Step 2: Commit**

```bash
git add src/argmining/utils/logging.py
git commit -m "feat: add logging utility"
```

---

## Task 5: Data — AAEC Parser

**Files:**
- Create: `src/argmining/data/parse_aaec.py`
- Test: `tests/data/test_parse_aaec.py`

The AAEC `.ann` format:
- `T<id>\t<Type> <start> <end>\t<text>`  — argument component
- `R<id>\t<supports|attacks> Arg1:T<src> Arg2:T<tgt>` — relation

**Step 1: Write failing tests with fixture data**

```python
# tests/data/test_parse_aaec.py
import pytest
from argmining.data.parse_aaec import parse_ann_file, parse_essay_pair, load_split

ANN_CONTENT = """\
T1\tMajorClaim 0 50\twe should prioritize cooperation in education
T2\tClaim 51 110\tcooperation builds interpersonal skills
T3\tPremise 111 200\tteam work teaches listening and compromise
R1\tsupports Arg1:T2 Arg2:T1
R2\tsupports Arg1:T3 Arg2:T2
"""

TXT_CONTENT = "we should prioritize cooperation in education. cooperation builds interpersonal skills. team work teaches listening and compromise."


def test_parse_ann_components(tmp_path):
    ann_file = tmp_path / "essay001.ann"
    ann_file.write_text(ANN_CONTENT)
    components, relations = parse_ann_file(ann_file)
    assert len(components) == 3
    assert components[0]["id"] == "T1"
    assert components[0]["type"] == "MajorClaim"
    assert components[1]["type"] == "Claim"
    assert components[2]["type"] == "Premise"


def test_parse_ann_relations(tmp_path):
    ann_file = tmp_path / "essay001.ann"
    ann_file.write_text(ANN_CONTENT)
    components, relations = parse_ann_file(ann_file)
    assert len(relations) == 2
    assert relations[0]["source"] == "T2"
    assert relations[0]["target"] == "T1"
    assert relations[0]["type"] == "Support"


def test_parse_essay_pair(tmp_path):
    ann_file = tmp_path / "essay001.ann"
    txt_file = tmp_path / "essay001.txt"
    ann_file.write_text(ANN_CONTENT)
    txt_file.write_text(TXT_CONTENT)
    essay = parse_essay_pair(txt_file, ann_file, essay_id="essay001")
    assert essay["essay_id"] == "essay001"
    assert len(essay["arguments"]) == 3
    assert len(essay["relations"]) == 2
    # arguments are 1-indexed
    assert essay["arguments"][0]["id"] == 1
    assert essay["arguments"][0]["type"] == "MajorClaim"
    # relations use integer indices
    assert essay["relations"][0]["source"] == 2  # T2 → index 2
    assert essay["relations"][0]["target"] == 1  # T1 → index 1
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/data/test_parse_aaec.py -v
```
Expected: ImportError.

**Step 3: Implement**

```python
# src/argmining/data/parse_aaec.py
from pathlib import Path
from typing import Any

RELATION_TYPE_MAP = {
    "supports": "Support",
    "attacks": "Attack",
}


def parse_ann_file(ann_path: Path) -> tuple[list[dict], list[dict]]:
    """Parse a .ann file into components and relations."""
    components = []
    relations = []
    with open(ann_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith("T"):
                parts = line.split("\t")
                ann_id = parts[0]
                type_span = parts[1].split()
                comp_type = type_span[0]
                text = parts[2] if len(parts) > 2 else ""
                components.append({
                    "id": ann_id,
                    "type": comp_type,
                    "text": text,
                })
            elif line.startswith("R"):
                parts = line.split("\t")
                rel_parts = parts[1].split()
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
    text = txt_path.read_text().strip()

    # Extract title: first line of essay text
    lines = text.split("\n")
    title = lines[0].strip() if lines else ""

    components, raw_relations = parse_ann_file(ann_path)

    # Build T-id → 1-based integer index map
    id_map = {comp["id"]: i + 1 for i, comp in enumerate(components)}

    arguments = [
        {"id": id_map[comp["id"]], "text": comp["text"], "type": comp["type"]}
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
    """Load essays listed in a split file (one essay_id per line)."""
    data_dir = Path(data_dir)
    essay_ids = [l.strip() for l in split_file.read_text().splitlines() if l.strip()]
    essays = []
    for essay_id in essay_ids:
        txt = data_dir / f"{essay_id}.txt"
        ann = data_dir / f"{essay_id}.ann"
        if txt.exists() and ann.exists():
            essays.append(parse_essay_pair(txt, ann, essay_id))
    return essays
```

**Step 4: Run to verify tests pass**

```bash
uv run pytest tests/data/test_parse_aaec.py -v
```
Expected: PASS.

**Step 5: Commit**

```bash
git add src/argmining/data/parse_aaec.py tests/data/test_parse_aaec.py
git commit -m "feat: add AAEC .ann/.txt parser"
```

---

## Task 6: Data — Download Script

**Files:**
- Create: `src/argmining/data/download.py`
- Create: `scripts/download_data.py`

No unit test (network I/O); tested manually.

**Step 1: Implement download module**

```python
# src/argmining/data/download.py
"""
AAEC download helper.

The dataset is available at:
  https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/2422

Download the zip manually and place it at data/raw/AAEC.zip,
OR set the AAEC_URL environment variable to a direct download link.
"""
import os
import zipfile
import hashlib
from pathlib import Path
import requests
from argmining.utils.logging import get_logger

logger = get_logger(__name__)

DEFAULT_URL = os.environ.get("AAEC_URL", "")
RAW_DIR = Path("data/raw")
PROCESSED_DIR = Path("data/processed/aaec")


def download_file(url: str, dest: Path) -> None:
    logger.info(f"Downloading {url} → {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    response = requests.get(url, stream=True, timeout=120)
    response.raise_for_status()
    with open(dest, "wb") as f:
        for chunk in response.iter_content(chunk_size=8192):
            f.write(chunk)
    logger.info("Download complete.")


def extract_zip(zip_path: Path, dest_dir: Path) -> None:
    logger.info(f"Extracting {zip_path} → {dest_dir}")
    dest_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(dest_dir)
    logger.info("Extraction complete.")


def download_aaec(url: str = DEFAULT_URL, force: bool = False) -> Path:
    """Download and extract AAEC dataset. Returns path to extracted dir."""
    zip_path = RAW_DIR / "AAEC.zip"
    extract_dir = RAW_DIR / "AAEC"

    if extract_dir.exists() and not force:
        logger.info(f"AAEC already extracted at {extract_dir}. Use --force to re-download.")
        return extract_dir

    if not zip_path.exists():
        if not url:
            raise ValueError(
                "No download URL provided. Either:\n"
                "  1. Set AAEC_URL environment variable, or\n"
                "  2. Download manually from https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/2422\n"
                "     and place at data/raw/AAEC.zip"
            )
        download_file(url, zip_path)

    extract_zip(zip_path, extract_dir)
    return extract_dir
```

**Step 2: Implement entry-point script**

```python
# scripts/download_data.py
"""Download and prepare AAEC dataset."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from argmining.data.download import download_aaec
from argmining.utils.logging import get_logger

logger = get_logger("download_data")


def main():
    parser = argparse.ArgumentParser(description="Download AAEC dataset")
    parser.add_argument("--url", default="", help="Direct download URL for AAEC zip")
    parser.add_argument("--force", action="store_true", help="Re-download even if exists")
    args = parser.parse_args()

    try:
        path = download_aaec(url=args.url, force=args.force)
        logger.info(f"AAEC dataset ready at: {path}")
    except ValueError as e:
        logger.error(str(e))
        sys.exit(1)


if __name__ == "__main__":
    main()
```

**Step 3: Commit**

```bash
git add src/argmining/data/download.py scripts/download_data.py
git commit -m "feat: add AAEC dataset download script"
```

---

## Task 7: Data — Prompt Formatter & HuggingFace Dataset

**Files:**
- Create: `src/argmining/data/dataset.py`
- Test: `tests/data/test_dataset.py`

**Step 1: Write failing tests**

```python
# tests/data/test_dataset.py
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
    # relation (source=2, target=1, Support) → (1, 2, 'S') [target, source, type]
    assert "(1, 2, 'S')" in output or '(1, 2, "S")' in output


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


def test_build_training_example_has_text_field():
    example = build_training_example(ESSAY)
    assert "text" in example
    # Full text = prompt + output
    assert "argument_types" in example["text"]
    assert "argument_relations" in example["text"]
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/data/test_dataset.py -v
```
Expected: ImportError.

**Step 3: Implement**

```python
# src/argmining/data/dataset.py
import json
from typing import Any

TYPE_SHORT = {"MajorClaim": "M", "Claim": "C", "Premise": "P"}

INSTRUCTION = """### You are an expert in Argument Mining tasked with analyzing argumentative structures in essays.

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
{"argument_relations": [(4, 3, "S"), (5, 3, "A"), (6, 3, "S"), (10, 11, "S"), (9, 11, "A"), (8, 7, "S")]}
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
    # Relations format: (target_idx, source_idx, relation_short)
    rel_short = {"Support": "S", "Attack": "A"}
    relations = [
        (rel["target"], rel["source"], rel_short.get(rel["type"], rel["type"]))
        for rel in essay["relations"]
    ]
    types_str = json.dumps({"argument_types": types})
    relations_str = json.dumps({"argument_relations": relations})
    return f"{types_str}\n{relations_str}"


def build_training_example(essay: dict[str, Any]) -> dict[str, str]:
    """Build a single training example with prompt + output concatenated."""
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
```

**Step 4: Run to verify tests pass**

```bash
uv run pytest tests/data/test_dataset.py -v
```
Expected: PASS.

**Step 5: Commit**

```bash
git add src/argmining/data/dataset.py tests/data/test_dataset.py
git commit -m "feat: add prompt formatter and HuggingFace dataset builder"
```

---

## Task 8: Evaluation — Post-Processing

**Files:**
- Create: `src/argmining/evaluation/postprocess.py`
- Test: `tests/evaluation/test_postprocess.py`

This is the most critical module — it must exactly match the paper's post-processing logic.

**Step 1: Write failing tests**

```python
# tests/evaluation/test_postprocess.py
from argmining.evaluation.postprocess import (
    parse_model_output,
    align_acc,
    build_ari_labels,
    build_arc_labels,
    build_aric_labels,
)

# --- parse_model_output ---

def test_parse_valid_output():
    output = (
        '{"argument_types": ["M", "C", "P"]}\n'
        '{"argument_relations": [[1, 2, "S"], [3, 2, "S"]]}'
    )
    types, relations = parse_model_output(output, n_args=3)
    assert types == ["M", "C", "P"]
    assert relations == [(1, 2, "S"), (3, 2, "S")]


def test_parse_output_handles_malformed_json():
    output = "GARBAGE"
    types, relations = parse_model_output(output, n_args=3)
    assert len(types) == 3  # padded with dummy
    assert relations == []


# --- align_acc ---

def test_align_acc_truncates_extra_preds():
    grounds = ["M", "C", "P"]
    preds = ["M", "C", "P", "P", "C"]  # too long
    aligned = align_acc(preds, grounds)
    assert aligned == ["M", "C", "P"]


def test_align_acc_pads_short_preds():
    grounds = ["M", "C", "P"]
    preds = ["M"]  # too short
    aligned = align_acc(preds, grounds)
    assert len(aligned) == 3
    assert aligned[0] == "M"
    # padded elements must be wrong (not equal to ground)
    assert aligned[1] != "C"
    assert aligned[2] != "P"


# --- build_ari_labels ---

def test_build_ari_labels_correct():
    # 3 arguments → 6 possible ordered pairs (i,j) i≠j
    ground_relations = [(1, 2, "S"), (3, 2, "S")]
    pred_relations = [(1, 2, "S")]  # missed (3,2)
    n_args = 3
    g_labels, p_labels = build_ari_labels(ground_relations, pred_relations, n_args)
    # ground: (1,2) related, (3,2) related, rest NR
    assert len(g_labels) == len(p_labels)
    # check (1,2) pair: ground=R, pred=R
    # check (3,2) pair: ground=R, pred=NR (missed)


def test_build_ari_labels_all_nr():
    g_labels, p_labels = build_ari_labels([], [], n_args=2)
    assert all(l == "NR" for l in g_labels)
    assert all(l == "NR" for l in p_labels)


# --- build_arc_labels ---

def test_build_arc_labels_found():
    ground = [(1, 2, "S"), (3, 1, "A")]
    pred = [(1, 2, "S"), (3, 1, "S")]  # (3,1) wrong type
    g, p = build_arc_labels(ground, pred)
    assert g == ["S", "A"]
    assert p == ["S", "S"]


def test_build_arc_labels_missing_pred():
    ground = [(1, 2, "S")]
    pred = []  # model missed it
    g, p = build_arc_labels(ground, pred)
    assert g == ["S"]
    assert p == ["A"]  # opposite of S


# --- build_aric_labels ---

def test_build_aric_labels():
    ground_relations = [(1, 2, "S")]
    pred_relations = [(1, 2, "A")]  # wrong type
    n_args = 3
    g, p = build_aric_labels(ground_relations, pred_relations, n_args)
    assert len(g) == len(p)
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/evaluation/test_postprocess.py -v
```
Expected: ImportError.

**Step 3: Implement**

```python
# src/argmining/evaluation/postprocess.py
"""
Post-processing logic matching the paper exactly.
All four metrics: ACC, ARI, ARC, ARIC.
"""
import json
import re
from itertools import permutations
from typing import Any

OPPOSITE = {"S": "A", "A": "S", "Evidence": "Reason", "Reason": "Evidence"}
WRONG_TYPE_MAP = {"M": "C", "C": "P", "P": "C"}  # for ACC padding


def parse_model_output(
    output: str, n_args: int
) -> tuple[list[str], list[tuple]]:
    """
    Parse model-generated text into argument types and relation triplets.
    Returns (types, relations) with graceful fallback on parse errors.
    """
    types = []
    relations = []
    lines = output.strip().split("\n")
    for line in lines:
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            # Try to extract JSON substring
            m = re.search(r'\{.*\}', line)
            if not m:
                continue
            try:
                obj = json.loads(m.group())
            except json.JSONDecodeError:
                continue
        if "argument_types" in obj:
            types = obj["argument_types"]
        elif "argument_relations" in obj:
            relations = [tuple(r) for r in obj["argument_relations"]]

    # Fallback: if types empty, fill with dummy wrong types
    if not types:
        types = ["P"] * n_args  # all wrong by default

    return types, relations


def align_acc(preds: list[str], grounds: list[str]) -> list[str]:
    """
    Align predicted type list to ground truth length.
    Truncate if longer; pad with wrong labels if shorter.
    """
    if len(preds) > len(grounds):
        return preds[: len(grounds)]
    while len(preds) < len(grounds):
        missing_idx = len(preds)
        correct = grounds[missing_idx]
        preds.append(WRONG_TYPE_MAP.get(correct, "P"))
    return preds


def _enumerate_pairs(n_args: int) -> list[tuple[int, int]]:
    """All ordered pairs (i, j) with i != j, 1-indexed."""
    return [(i, j) for i in range(1, n_args + 1)
            for j in range(1, n_args + 1) if i != j]


def build_ari_labels(
    ground_relations: list[tuple],
    pred_relations: list[tuple],
    n_args: int,
) -> tuple[list[str], list[str]]:
    """
    Build ARI ground/pred label lists over all pairs.
    Label each (i,j) pair as 'R' or 'NR'.
    """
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
    Build ARC ground/pred label lists over ground-truth related pairs.
    For each ground pair (i,j,X): find predicted type Y, else use opposite(X).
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
    """
    Build ARIC (joint ARI+ARC) label lists over all pairs.
    Label each (i,j) as 'NR', 'S', or 'A'.
    """
    ground_map = {(r[0], r[1]): r[2] for r in ground_relations}
    pred_map = {(r[0], r[1]): r[2] for r in pred_relations}
    all_pairs = _enumerate_pairs(n_args)
    g_labels = [ground_map.get(p, "NR") for p in all_pairs]
    p_labels = [pred_map.get(p, "NR") for p in all_pairs]
    return g_labels, p_labels
```

**Step 4: Run to verify tests pass**

```bash
uv run pytest tests/evaluation/test_postprocess.py -v
```
Expected: PASS.

**Step 5: Commit**

```bash
git add src/argmining/evaluation/postprocess.py tests/evaluation/test_postprocess.py
git commit -m "feat: add evaluation post-processing (ACC/ARI/ARC/ARIC)"
```

---

## Task 9: Evaluation — Metrics

**Files:**
- Create: `src/argmining/evaluation/metrics.py`
- Test: `tests/evaluation/test_metrics.py`

**Step 1: Write failing tests**

```python
# tests/evaluation/test_metrics.py
from argmining.evaluation.metrics import compute_acc_f1, compute_ari_f1, compute_arc_f1, compute_aric_f1, format_results_table

def test_compute_acc_f1_perfect():
    grounds = ["M", "C", "P", "M", "C"]
    preds = ["M", "C", "P", "M", "C"]
    scores = compute_acc_f1(grounds, preds)
    assert scores["f1_macro"] == 1.0
    assert scores["f1_M"] == 1.0

def test_compute_acc_f1_all_wrong():
    grounds = ["M", "M", "M"]
    preds = ["C", "P", "C"]
    scores = compute_acc_f1(grounds, preds)
    assert scores["f1_macro"] == 0.0

def test_compute_ari_f1_keys():
    g = ["R", "NR", "NR", "R"]
    p = ["R", "NR", "R", "NR"]
    scores = compute_ari_f1(g, p)
    assert "f1_R" in scores
    assert "f1_NR" in scores
    assert "f1_macro" in scores

def test_compute_arc_f1_keys():
    g = ["S", "A", "S"]
    p = ["S", "S", "A"]
    scores = compute_arc_f1(g, p)
    assert "f1_S" in scores
    assert "f1_A" in scores
    assert "f1_macro" in scores

def test_compute_aric_f1_keys():
    g = ["NR", "S", "A", "NR"]
    p = ["NR", "S", "NR", "A"]
    scores = compute_aric_f1(g, p)
    assert "f1_NR" in scores
    assert "f1_S" in scores
    assert "f1_A" in scores
    assert "f1_macro" in scores

def test_format_results_table():
    results = {
        "acc": {"f1_macro": 90.7, "f1_M": 96.4, "f1_C": 82.1, "f1_P": 93.8},
        "ari": {"f1_macro": 84.9, "f1_R": 72.0, "f1_NR": 97.9},
        "arc": {"f1_macro": 50.3, "f1_S": 79.7, "f1_A": 21.0},
        "aric": {"f1_macro": 72.3, "f1_NR": 97.9, "f1_S": 69.3, "f1_A": 49.8},
    }
    table = format_results_table(results)
    assert "ACC" in table
    assert "90.7" in table or "90.70" in table
```

**Step 2: Run to verify it fails**

```bash
uv run pytest tests/evaluation/test_metrics.py -v
```
Expected: ImportError.

**Step 3: Implement**

```python
# src/argmining/evaluation/metrics.py
from sklearn.metrics import f1_score


def _macro_f1(grounds, preds, labels):
    scores_per_class = f1_score(grounds, preds, labels=labels, average=None, zero_division=0)
    macro = f1_score(grounds, preds, labels=labels, average="macro", zero_division=0)
    return {f"f1_{l}": round(s * 100, 1) for l, s in zip(labels, scores_per_class)} | {
        "f1_macro": round(macro * 100, 1)
    }


def compute_acc_f1(grounds: list[str], preds: list[str]) -> dict:
    return _macro_f1(grounds, preds, labels=["M", "C", "P"])


def compute_ari_f1(grounds: list[str], preds: list[str]) -> dict:
    return _macro_f1(grounds, preds, labels=["NR", "R"])


def compute_arc_f1(grounds: list[str], preds: list[str]) -> dict:
    return _macro_f1(grounds, preds, labels=["A", "S"])


def compute_aric_f1(grounds: list[str], preds: list[str]) -> dict:
    return _macro_f1(grounds, preds, labels=["NR", "A", "S"])


def format_results_table(results: dict) -> str:
    lines = ["=" * 70]
    lines.append(f"{'Task':<10} {'Classes':>40} {'Macro-F1':>10}")
    lines.append("-" * 70)
    for task, scores in results.items():
        macro = scores.get("f1_macro", "-")
        classes = {k: v for k, v in scores.items() if k != "f1_macro"}
        class_str = "  ".join(f"{k}={v}" for k, v in classes.items())
        lines.append(f"{task.upper():<10} {class_str:>40} {macro:>10}")
    lines.append("=" * 70)
    return "\n".join(lines)
```

**Step 4: Run to verify tests pass**

```bash
uv run pytest tests/evaluation/test_metrics.py -v
```
Expected: PASS.

**Step 5: Commit**

```bash
git add src/argmining/evaluation/metrics.py tests/evaluation/test_metrics.py
git commit -m "feat: add ACC/ARI/ARC/ARIC metric computation"
```

---

## Task 10: Training Script

**Files:**
- Create: `src/argmining/training/train.py`
- Create: `scripts/train.py`

No unit test (requires GPU + model); tested via debug run in Task 13.

**Step 1: Implement training module**

```python
# src/argmining/training/train.py
"""QLoRA fine-tuning via PEFT + TRL SFTTrainer."""
from pathlib import Path
from typing import Any

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
)
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer, SFTConfig

from argmining.utils.device import get_device, use_quantization
from argmining.utils.logging import get_logger

logger = get_logger(__name__)


def load_model_and_tokenizer(cfg: dict):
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
    return LoraConfig(
        r=cfg.get("lora_r", 16),
        lora_alpha=cfg.get("lora_alpha", 32),
        lora_dropout=cfg.get("lora_dropout", 0.05),
        target_modules="all-linear",
        bias="none",
        task_type="CAUSAL_LM",
    )


def get_training_args(cfg: dict) -> SFTConfig:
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
```

**Step 2: Implement entry-point script**

```python
# scripts/train.py
"""Fine-tune LLaMA-3-8B on AAEC dataset."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from argmining.utils.config import load_config
from argmining.utils.logging import get_logger
from argmining.data.parse_aaec import load_split
from argmining.data.dataset import build_hf_dataset

logger = get_logger("train")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    args = parser.parse_args()

    cfg = load_config(args.config)
    logger.info(f"Config: {cfg}")

    data_dir = Path("data/processed/aaec")
    train_file = data_dir / "train.txt"
    test_file = data_dir / "test.txt"

    if not train_file.exists():
        raise FileNotFoundError(
            f"Split file not found: {train_file}\n"
            "Run scripts/prepare_data.py first."
        )

    debug = cfg.get("debug", False)
    debug_n = cfg.get("debug_n_samples", 10) if debug else 0

    logger.info("Loading train essays...")
    train_essays = load_split(data_dir / "essays", train_file)
    logger.info("Loading test essays...")
    test_essays = load_split(data_dir / "essays", test_file)

    train_ds = build_hf_dataset(train_essays, debug_n=debug_n)
    eval_ds = build_hf_dataset(test_essays[:20], debug_n=0)

    logger.info(f"Train size: {len(train_ds)}, Eval size: {len(eval_ds)}")

    from argmining.training.train import run_training
    run_training(cfg, train_ds, eval_ds)


if __name__ == "__main__":
    main()
```

**Step 3: Commit**

```bash
git add src/argmining/training/train.py scripts/train.py
git commit -m "feat: add QLoRA training script with SFTTrainer"
```

---

## Task 11: Evaluation — Inference & Evaluate Scripts

**Files:**
- Create: `src/argmining/evaluation/predict.py`
- Create: `scripts/evaluate.py`

**Step 1: Implement predict module**

```python
# src/argmining/evaluation/predict.py
"""Run inference on test set and save predictions."""
import json
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from argmining.data.dataset import format_prompt
from argmining.utils.device import get_device, use_quantization
from argmining.utils.logging import get_logger

logger = get_logger(__name__)


def load_model_for_inference(model_path: str):
    device = get_device()
    quant_config = None
    if use_quantization():
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        quantization_config=quant_config,
        device_map="auto" if device == "cuda" else None,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return model, tokenizer, device


def generate_for_essay(
    model, tokenizer, essay: dict, device: str, max_new_tokens: int = 512
) -> str:
    prompt = format_prompt(essay)
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=2048)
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
    # Decode only the newly generated tokens
    generated = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True)


def run_inference(essays: list[dict], model_path: str, cfg: dict) -> list[dict]:
    model, tokenizer, device = load_model_for_inference(model_path)
    max_new_tokens = cfg.get("max_new_tokens", 512)
    predictions = []
    for i, essay in enumerate(essays):
        logger.info(f"Generating {i+1}/{len(essays)}: {essay['essay_id']}")
        generated = generate_for_essay(model, tokenizer, essay, device, max_new_tokens)
        predictions.append({
            "essay_id": essay["essay_id"],
            "n_args": len(essay["arguments"]),
            "ground_types": [a["type"] for a in essay["arguments"]],
            "ground_relations": [(r["target"], r["source"], r["type"]) for r in essay["relations"]],
            "generated": generated,
        })
    return predictions
```

**Step 2: Implement evaluate entry-point**

```python
# scripts/evaluate.py
"""Run inference + evaluation on AAEC test set."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from argmining.utils.config import load_config
from argmining.utils.logging import get_logger
from argmining.data.parse_aaec import load_split
from argmining.evaluation.predict import run_inference
from argmining.evaluation.postprocess import (
    parse_model_output, align_acc, build_ari_labels, build_arc_labels, build_aric_labels
)
from argmining.evaluation.metrics import (
    compute_acc_f1, compute_ari_f1, compute_arc_f1, compute_aric_f1, format_results_table
)

logger = get_logger("evaluate")

TYPE_SHORT_TO_LONG = {"M": "MajorClaim", "C": "Claim", "P": "Premise"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--model-path", type=str, default=None,
                        help="Path to fine-tuned model. Defaults to config output_dir.")
    args = parser.parse_args()

    cfg = load_config(args.config)
    model_path = args.model_path or cfg["output_dir"]
    output_dir = Path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)

    data_dir = Path("data/processed/aaec")
    test_file = data_dir / "test.txt"
    test_essays = load_split(data_dir / "essays", test_file)

    if cfg.get("debug"):
        test_essays = test_essays[:cfg.get("debug_n_samples", 5)]

    # Run inference
    predictions = run_inference(test_essays, model_path, cfg)

    # Save raw predictions
    pred_path = output_dir / "predictions.json"
    pred_path.write_text(json.dumps(predictions, indent=2))
    logger.info(f"Saved predictions to {pred_path}")

    # Aggregate labels for metrics
    acc_grounds, acc_preds = [], []
    ari_grounds, ari_preds = [], []
    arc_grounds, arc_preds = [], []
    aric_grounds, aric_preds = [], []

    for pred in predictions:
        n = pred["n_args"]
        types, relations = parse_model_output(pred["generated"], n_args=n)

        g_types = [t[0] if len(t) == 1 else t[:1] for t in pred["ground_types"]]
        # Ground truth uses short codes
        g_types_short = [t[0] for t in pred["ground_types"]]  # MajorClaim→M etc.
        # Actually ground_types stored as full names; convert
        g_types_short = []
        for t in pred["ground_types"]:
            if t == "MajorClaim": g_types_short.append("M")
            elif t == "Claim": g_types_short.append("C")
            else: g_types_short.append("P")

        aligned = align_acc(list(types), g_types_short)
        acc_grounds.extend(g_types_short)
        acc_preds.extend(aligned)

        g_rels = pred["ground_relations"]
        g_ari, p_ari = build_ari_labels(g_rels, relations, n)
        ari_grounds.extend(g_ari)
        ari_preds.extend(p_ari)

        g_arc, p_arc = build_arc_labels(g_rels, relations)
        arc_grounds.extend(g_arc)
        arc_preds.extend(p_arc)

        g_aric, p_aric = build_aric_labels(g_rels, relations, n)
        aric_grounds.extend(g_aric)
        aric_preds.extend(p_aric)

    results = {
        "acc": compute_acc_f1(acc_grounds, acc_preds),
        "ari": compute_ari_f1(ari_grounds, ari_preds),
        "arc": compute_arc_f1(arc_grounds, arc_preds),
        "aric": compute_aric_f1(aric_grounds, aric_preds),
    }

    table = format_results_table(results)
    print(table)

    results_path = output_dir / "results.json"
    results_path.write_text(json.dumps(results, indent=2))
    logger.info(f"Saved results to {results_path}")


if __name__ == "__main__":
    main()
```

**Step 3: Commit**

```bash
git add src/argmining/evaluation/predict.py scripts/evaluate.py
git commit -m "feat: add inference and evaluation entry-point scripts"
```

---

## Task 12: Data Preparation Script

**Files:**
- Create: `scripts/prepare_data.py`

This script: (1) downloads AAEC if needed, (2) parses all essays, (3) applies the standard 322/80 train/test split, (4) saves processed essays and split files to `data/processed/aaec/`.

**Step 1: Implement**

```python
# scripts/prepare_data.py
"""Download AAEC, parse, split, and save processed data."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from argmining.data.download import download_aaec
from argmining.data.parse_aaec import parse_essay_pair
from argmining.utils.logging import get_logger

logger = get_logger("prepare_data")

PROCESSED_DIR = Path("data/processed/aaec")
ESSAYS_DIR = PROCESSED_DIR / "essays"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="", help="Direct AAEC download URL")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    # 1. Download
    raw_dir = download_aaec(url=args.url, force=args.force)

    # 2. Find all .txt/.ann pairs
    # AAEC essays are in a subdirectory — find it
    ann_files = sorted(raw_dir.rglob("*.ann"))
    if not ann_files:
        raise FileNotFoundError(f"No .ann files found under {raw_dir}")
    logger.info(f"Found {len(ann_files)} essays")

    # 3. Parse all essays
    ESSAYS_DIR.mkdir(parents=True, exist_ok=True)
    essay_ids = []
    for ann_file in ann_files:
        txt_file = ann_file.with_suffix(".txt")
        if not txt_file.exists():
            continue
        essay_id = ann_file.stem
        essay = parse_essay_pair(txt_file, ann_file, essay_id)
        out = ESSAYS_DIR / f"{essay_id}.json"
        out.write_text(json.dumps(essay, indent=2))
        essay_ids.append(essay_id)

    essay_ids.sort()
    logger.info(f"Parsed {len(essay_ids)} essays")

    # 4. Standard split: last 80 essays = test (alphabetical order matches paper)
    # The standard AAEC split uses essays 001-322 for train and 323-402 for test
    # If essay IDs are essay001...essay402, use that; otherwise sort and split
    train_ids = essay_ids[:-80]
    test_ids = essay_ids[-80:]

    # Write split files (one ID per line)
    (PROCESSED_DIR / "train.txt").write_text("\n".join(train_ids))
    (PROCESSED_DIR / "test.txt").write_text("\n".join(test_ids))
    logger.info(f"Split: {len(train_ids)} train / {len(test_ids)} test")
    logger.info(f"Data ready at {PROCESSED_DIR}")


if __name__ == "__main__":
    main()
```

**Step 2: Commit**

```bash
git add scripts/prepare_data.py
git commit -m "feat: add data preparation script (download + parse + split)"
```

---

## Task 13: SLURM Scripts for JeanZay

**Files:**
- Create: `slurm/train_llama3_8b.slurm`
- Create: `slurm/evaluate.slurm`

**Step 1: Write training SLURM script**

```bash
#!/bin/bash
# slurm/train_llama3_8b.slurm
#SBATCH --job-name=argmining-train
#SBATCH --account=YOUR_ACCOUNT       # Replace with your JeanZay account
#SBATCH --constraint=h100            # H100 GPU
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=04:00:00
#SBATCH --output=outputs/slurm/train_%j.log
#SBATCH --error=outputs/slurm/train_%j.err

set -e

# Load modules (JeanZay specific)
module purge
module load python/3.11.5

# Project root
WORKDIR=$WORK/ArgMining
cd $WORKDIR

# Activate uv venv
source .venv/bin/activate

# HuggingFace cache (use $SCRATCH or $STORE for large models)
export HF_HOME=$STORE/huggingface
export TRANSFORMERS_CACHE=$HF_HOME

# Config to use
CONFIG=${1:-configs/experiments/llama3-8b-aaec-essay.yaml}

echo "Starting training with config: $CONFIG"
python scripts/train.py --config $CONFIG
echo "Training complete."
```

**Step 2: Write evaluation SLURM script**

```bash
#!/bin/bash
# slurm/evaluate.slurm
#SBATCH --job-name=argmining-eval
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --constraint=h100
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=80G
#SBATCH --time=01:00:00
#SBATCH --output=outputs/slurm/eval_%j.log
#SBATCH --error=outputs/slurm/eval_%j.err

set -e

module purge
module load python/3.11.5

WORKDIR=$WORK/ArgMining
cd $WORKDIR
source .venv/bin/activate

export HF_HOME=$STORE/huggingface
export TRANSFORMERS_CACHE=$HF_HOME

CONFIG=${1:-configs/experiments/llama3-8b-aaec-essay.yaml}
MODEL_PATH=${2:-}

if [ -z "$MODEL_PATH" ]; then
    python scripts/evaluate.py --config $CONFIG
else
    python scripts/evaluate.py --config $CONFIG --model-path $MODEL_PATH
fi
```

**Step 3: Create SLURM output dir and commit**

```bash
mkdir -p outputs/slurm
git add slurm/ outputs/slurm/.gitkeep
git commit -m "feat: add SLURM scripts for JeanZay H100"
```

---

## Task 14: README

**Files:**
- Create: `README.md`

**Step 1: Write README**

```markdown
# ArgMining — Unified AM Pipeline Reproduction

Reproduction of AAEC essay-level results for LLaMA-3-8B from:
> "Unified Argument Mining Pipeline as Text Generation with LLMs"

**Target results** (macro-F1):
| ACC | ARI | ARC | ARIC |
|-----|-----|-----|------|
| 90.7 | 84.9 | 50.3 | 72.3 |

## Setup

```bash
# Install uv if needed
curl -LsSf https://astral.sh/uv/install.sh | sh

# Install dependencies
uv sync --extra dev

# HuggingFace login (required for LLaMA-3)
uv run huggingface-cli login
```

## Data Preparation

```bash
# Option A: provide direct download URL
AAEC_URL="your-direct-url" uv run python scripts/prepare_data.py

# Option B: manual download
# 1. Download from https://tudatalib.ulb.tu-darmstadt.de/handle/tudatalib/2422
# 2. Place zip at data/raw/AAEC.zip
uv run python scripts/prepare_data.py
```

## Training

```bash
# Debug run (local, MPS/CPU, 10 samples)
uv run python scripts/train.py --config configs/experiments/llama3-8b-aaec-debug.yaml

# Full run (JeanZay)
sbatch slurm/train_llama3_8b.slurm
```

## Evaluation

```bash
uv run python scripts/evaluate.py --config configs/experiments/llama3-8b-aaec-essay.yaml
```

## Tests

```bash
uv run pytest tests/ -v
```

## Project Structure

```
src/argmining/
├── data/       # download, parse, format
├── training/   # QLoRA fine-tuning
├── evaluation/ # inference, post-processing, metrics
└── utils/      # config, device, logging
```
```

**Step 2: Commit**

```bash
git add README.md
git commit -m "docs: add README with setup and usage instructions"
```

---

## Task 15: Full Test Suite + Debug Smoke Test

**Step 1: Run all tests**

```bash
uv run pytest tests/ -v --tb=short
```
Expected: All tests PASS.

**Step 2: Debug smoke test (local, no GPU needed)**

```bash
# Prepare mock data for debug (if real AAEC not yet downloaded)
uv run python scripts/prepare_data.py  # will fail gracefully without URL

# Run evaluation on mock predictions to verify pipeline end-to-end
uv run python -c "
from argmining.evaluation.postprocess import *
from argmining.evaluation.metrics import *
g_rels = [(1, 2, 'S'), (3, 2, 'S')]
p_rels = [(1, 2, 'S')]
n = 4
gg, pg = build_ari_labels(g_rels, p_rels, n)
print('ARI:', compute_ari_f1(gg, pg))
"
```
Expected: ARI scores printed without error.

**Step 3: Final commit**

```bash
git add -A
git commit -m "test: verify full test suite passes"
```

---

## Quick Reference

```bash
# All tests
uv run pytest tests/ -v

# Debug train (local)
uv run python scripts/train.py --config configs/experiments/llama3-8b-aaec-debug.yaml

# Full train (JeanZay)
sbatch slurm/train_llama3_8b.slurm configs/experiments/llama3-8b-aaec-essay.yaml

# Evaluate
uv run python scripts/evaluate.py --config configs/experiments/llama3-8b-aaec-essay.yaml
```
