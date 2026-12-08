"""Resolve Hub identifiers against an explicitly configured local model root."""

import os
from pathlib import Path


def resolve_model_path(model_name: str) -> str:
    if Path(model_name).is_dir():
        return model_name
    root = os.environ.get("WORLDMM_MODELS_DIR")
    if not root:
        return model_name
    path = Path(root) / model_name.replace("/", "__")
    if not path.is_dir():
        raise FileNotFoundError(f"Local model not found: {path} (requested {model_name})")
    return str(path)
