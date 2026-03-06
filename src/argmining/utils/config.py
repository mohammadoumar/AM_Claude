from pathlib import Path
import yaml

REQUIRED_KEYS = ["model", "dataset", "level"]
_PROJECT_ROOT = Path(__file__).parent.parent.parent.parent  # src/argmining/utils/ → project root
BASE_CONFIG_PATH = _PROJECT_ROOT / "configs" / "base.yaml"


def load_config(path: Path) -> dict:
    """Load a YAML config file, merging base.yaml defaults if it exists."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Config not found: {path}")

    # Load base defaults if available
    cfg = {}
    if BASE_CONFIG_PATH.exists():
        with open(BASE_CONFIG_PATH) as f:
            base = yaml.safe_load(f) or {}
        cfg.update(base)

    # Load and merge experiment config (overrides base)
    with open(path) as f:
        experiment = yaml.safe_load(f) or {}
    cfg.update(experiment)

    # Validate required keys
    for key in REQUIRED_KEYS:
        if key not in cfg:
            raise KeyError(f"Missing required config key: '{key}'")
    return cfg
