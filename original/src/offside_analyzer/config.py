from __future__ import annotations

import copy
from argparse import Namespace
from pathlib import Path
from typing import Any


DEFAULT_CONFIG: dict[str, Any] = {
    "model": {
        "path": "yolo11n.pt",
        "confidence": 0.25,
        "iou": 0.45,
        "device": None,
    },
    "analysis": {
        "direction": "right",
        "attacking_team": "auto",
        "attacker_index": "auto",
        "borderline_px": 25,
        "high_risk_px": 55,
        "frame_step": 15,
    },
    "clustering": {
        "spatial_eps_px": 85,
        "min_samples": 2,
    },
    "output": {
        "draw_detection_ids": True,
        "save_video_frames": True,
    },
}


def _deep_update(base: dict[str, Any], update: dict[str, Any]) -> dict[str, Any]:
    for key, value in update.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _deep_update(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path: Path | None) -> dict[str, Any]:
    config = copy.deepcopy(DEFAULT_CONFIG)
    if path is None or not path.exists():
        return config

    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError(
            "PyYAML is required to read config/default.yaml. Install dependencies from requirements.txt."
        ) from exc

    with path.open("r", encoding="utf-8") as handle:
        user_config = yaml.safe_load(handle) or {}
    if not isinstance(user_config, dict):
        raise ValueError(f"Config file must contain a YAML dictionary: {path}")
    return _deep_update(config, user_config)


def merge_cli_overrides(config: dict[str, Any], args: Namespace) -> dict[str, Any]:
    config = copy.deepcopy(config)
    if args.model is not None:
        config["model"]["path"] = args.model
    if args.conf is not None:
        config["model"]["confidence"] = args.conf
    if args.iou is not None:
        config["model"]["iou"] = args.iou
    if args.device is not None:
        config["model"]["device"] = args.device
    if args.direction is not None:
        config["analysis"]["direction"] = args.direction
    if args.attacking_team is not None:
        config["analysis"]["attacking_team"] = args.attacking_team
    if args.attacker_index is not None:
        config["analysis"]["attacker_index"] = args.attacker_index
    if args.frame_step is not None:
        config["analysis"]["frame_step"] = max(1, args.frame_step)
    return config
