"""JSON / YAML grade preset save and load."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from halation.output import staged_file

PRESET_KEYS = (
    "stock",
    "halation",
    "grain",
    "weave",
    "anamorphic",
    "aspect",
    "vignette",
    "ca",
    "seed",
    "exposure",
    "temp",
    "tint",
    "contrast",
    "saturation",
    "halation_threshold",
    "halation_radius",
    "grain_size",
    "lut",
    "split",
    "scopes",
)


def _load_yaml(text: str) -> dict[str, Any]:
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to load YAML presets") from exc
    data = yaml.safe_load(text)
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError("preset YAML must be a mapping")
    return data


def load_preset(path: str | Path) -> dict[str, Any]:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Preset not found: {path}")
    text = path.read_text(encoding="utf-8")
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        data = _load_yaml(text)
    elif suffix == ".json":
        data = json.loads(text)
    else:
        try:
            data = json.loads(text)
        except json.JSONDecodeError:
            data = _load_yaml(text)
    if not isinstance(data, dict):
        raise ValueError("preset must be a JSON/YAML object")
    unknown = [key for key in data if key not in PRESET_KEYS]
    if unknown:
        raise ValueError(f"Unknown preset keys: {', '.join(unknown)}")
    return data


def save_preset(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    payload = {key: data[key] for key in PRESET_KEYS if key in data and data[key] is not None}
    suffix = path.suffix.lower()
    if suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError as exc:
            raise RuntimeError("PyYAML is required to save YAML presets") from exc
        text = yaml.safe_dump(payload, sort_keys=False)
    else:
        text = json.dumps(payload, indent=2) + "\n"
    with staged_file(path) as candidate:
        candidate.write_text(text, encoding="utf-8")
