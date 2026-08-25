"""
Small helpers for loading the platform's YAML configuration files
(config/settings.yaml, config/thresholds.yaml, config/scoring.yaml).

Keeping this centralized is what makes the "configuration-driven design"
principle (project scope §29) actually hold — nothing else in the codebase
should open these YAML files directly.
"""

import os
from pathlib import Path
from typing import Any, Union

import yaml

CONFIG_DIR = Path(__file__).resolve().parent.parent.parent / "config"

PathLike = Union[str, os.PathLike]


def load_yaml(path: PathLike) -> dict[str, Any]:
    """Load a YAML file into a dict.

    Raises FileNotFoundError with the offending path if the file is
    missing, rather than failing later with a confusing KeyError.
    """
    resolved = Path(path)
    if not resolved.exists():
        raise FileNotFoundError(f"Config file not found: {resolved}")
    with open(resolved, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return data or {}


def load_settings(config_dir: PathLike = CONFIG_DIR) -> dict[str, Any]:
    return load_yaml(Path(config_dir) / "settings.yaml")


def load_thresholds(config_dir: PathLike = CONFIG_DIR) -> dict[str, Any]:
    return load_yaml(Path(config_dir) / "thresholds.yaml")


def load_scoring(config_dir: PathLike = CONFIG_DIR) -> dict[str, Any]:
    return load_yaml(Path(config_dir) / "scoring.yaml")
