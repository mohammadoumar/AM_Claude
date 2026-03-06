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
