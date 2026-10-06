"""
config.py — Load and expose project configuration from config.yaml.
"""

import os
import yaml
from pathlib import Path

# Project root is one level above src/
_ROOT = Path(__file__).resolve().parent.parent


def load_config(path: str | None = None) -> dict:
    """Load config.yaml from the project root (or a custom path)."""
    config_path = Path(path) if path else _ROOT / "config.yaml"
    with open(config_path, "r") as f:
        cfg = yaml.safe_load(f)

    # Resolve all paths relative to project root
    paths = cfg.get("paths", {})
    cfg["paths"] = {k: str(_ROOT / v) for k, v in paths.items()}

    return cfg


def get_root() -> Path:
    return _ROOT


# Module-level singleton — import and use directly
CFG = load_config()


if __name__ == "__main__":
    import pprint
    pprint.pprint(CFG)
