"""Saved jobs: one part_configs/<part>.json per part number, plus the
.last_part marker used to auto-load the previous job on boot."""

import json
from typing import Optional

from .paths import LAST_PART_FILE, PART_CONFIGS_DIR, sanitize_part_no


def list_saved_jobs() -> list:
    """[(part_no, config_path, config)] for every readable saved job."""
    jobs = []
    config_paths = sorted(PART_CONFIGS_DIR.glob("*.json")) if PART_CONFIGS_DIR.exists() else []
    for config_path in config_paths:
        try:
            config = json.loads(config_path.read_text())
        except Exception:
            continue
        jobs.append((config.get("part_no") or config_path.stem, config_path, config))
    return jobs


def inspection_types(config: dict) -> list:
    """What a job inspects, in display order: "mark" (the AI judges by Required
    Marks), "gauge" (the AI reads a dial gauge), "ai" (the AI judges by Target
    Classes) and / or "vision" (image processing tools). Older jobs without "judge_mode" judged by Required Marks
    whenever any were ticked."""
    kinds = []
    if config.get("model_path"):
        required = config.get("required_classes") or []
        mode = config.get("judge_mode") or ("required" if required else "detection")
        kinds.append("gauge" if mode == "gauge" else "mark" if mode == "required" and required else "ai")
    if config.get("tools"):
        kinds.append("vision")
    return kinds


def save_part_config(part_no: str, config: dict) -> None:
    PART_CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    path = PART_CONFIGS_DIR / f"{sanitize_part_no(part_no)}.json"
    path.write_text(json.dumps(config, indent=2))


def load_part_config(part_no: str) -> Optional[dict]:
    path = PART_CONFIGS_DIR / f"{sanitize_part_no(part_no)}.json"
    if not path.exists():
        return None
    return json.loads(path.read_text())


def read_last_part(path=None) -> Optional[str]:
    """path: the station's last-job file (None = LAST_PART_FILE)."""
    path = path or LAST_PART_FILE
    if not path.exists():
        return None
    return path.read_text().strip() or None


def write_last_part(part_no: str, path=None) -> None:
    PART_CONFIGS_DIR.mkdir(parents=True, exist_ok=True)
    (path or LAST_PART_FILE).write_text(part_no)


def clear_last_part(path=None) -> None:
    try:
        (path or LAST_PART_FILE).unlink()
    except OSError:
        pass
