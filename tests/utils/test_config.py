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

def test_load_config_requires_dataset_key(tmp_path):
    cfg_file = tmp_path / "bad.yaml"
    cfg_file.write_text("model: x\nlevel: essay\n")
    with pytest.raises(KeyError, match="dataset"):
        load_config(cfg_file)

def test_load_config_requires_level_key(tmp_path):
    cfg_file = tmp_path / "bad.yaml"
    cfg_file.write_text("model: x\ndataset: aaec\n")
    with pytest.raises(KeyError, match="level"):
        load_config(cfg_file)
