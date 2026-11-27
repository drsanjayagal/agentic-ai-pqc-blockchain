"""Configuration loading and merging utilities.

Provides deterministic, deep-merged access to YAML configuration files and
typed helpers for commonly used sections.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any, Dict, Mapping, Optional

import yaml

_DEFAULT_CONFIG_DIR = Path(__file__).resolve().parents[2] / "configs"
_CACHE: Dict[str, Dict[str, Any]] = {}


def _load_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise ValueError(f"Top-level YAML in {path} must be a mapping.")
    return data


def _deep_merge(base: Dict[str, Any], override: Mapping[str, Any]) -> Dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(value, Mapping):
            out[key] = _deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_config(
    names: Optional[list[str]] = None,
    config_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Load and deep-merge named YAML configs (always includes ``default``)."""
    cdir = Path(config_dir) if config_dir else _DEFAULT_CONFIG_DIR
    names = names or ["default"]
    if "default" not in names:
        names = ["default", *names]

    merged: Dict[str, Any] = {}
    for name in names:
        path = cdir / f"{name}.yaml"
        merged = _deep_merge(merged, _load_yaml(path))
    return merged


def get_config(
    name: str,
    default: Optional[Dict[str, Any]] = None,
    config_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Return cached single-file config with optional default merge."""
    cache_key = f"{config_dir or _DEFAULT_CONFIG_DIR}::{name}"
    if cache_key in _CACHE:
        return copy.deepcopy(_CACHE[cache_key])
    names = [name]
    if default is not None:
        merged = _deep_merge(default, _load_yaml((config_dir or _DEFAULT_CONFIG_DIR) / f"{name}.yaml"))
    else:
        merged = load_config(names, config_dir=config_dir)
    _CACHE[cache_key] = merged
    return copy.deepcopy(merged)


def get_run_mode(cfg: Mapping[str, Any]) -> str:
    return str(cfg.get("run", {}).get("mode", "smoke"))


def get_path(cfg: Mapping[str, Any], key: str) -> Path:
    """Resolve a configured path key (e.g. 'data_raw') to an absolute path."""
    rel = cfg.get("paths", {}).get(key)
    if rel is None:
        raise KeyError(f"Path key '{key}' not found in config['paths'].")
    root = Path(__file__).resolve().parents[2]
    return root / rel