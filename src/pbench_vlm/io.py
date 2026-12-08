"""Strict, reproducible JSON/JSONL I/O, hashing, and safe path utilities."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

INTERFACE_VERSION = "pbench-worker-v1"
MAX_RECORD_BYTES = 16 * 1024 * 1024


def digest(path: Path) -> str:
    """Return the lowercase SHA-256 hex digest of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def content_id(value: Any) -> str:
    """Return a canonical SHA-256 hex digest for a JSON-serializable object."""
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def packet_id(packet: dict[str, Any]) -> str:
    """Compute the content identity of a public question packet."""
    return content_id({k: v for k, v in packet.items() if k != "input_sha256"})


def safe_id(value: str) -> str:
    """Validate an identifier used in filenames."""
    if not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
        raise ValueError(f"Unsafe identifier: {value!r}")
    return value


def inside(root: Path, relative_path: str | Path) -> Path:
    """Resolve a relative path and ensure it does not escape ``root``."""
    rel = Path(relative_path)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"Non-relative path: {relative_path}")
    resolved_root = Path(root).resolve()
    path = (resolved_root / rel).resolve()
    if not path.is_relative_to(resolved_root):
        raise ValueError(f"Path escapes root: {relative_path}")
    return path


def read_json(path: Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_json(path: Path, value: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    text = Path(path).read_text(encoding="utf-8")
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def write_jsonl(path: Path, items: list[dict[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n" for item in items)
    target.write_text(text, encoding="utf-8")


def save_atomic(path: Path, value: Any) -> None:
    """Atomically write JSON with fsync to protect resumable run records."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    tmp = target.with_name(target.name + ".pending")
    with tmp.open("x", encoding="utf-8") as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(tmp, target)


def load_record(path: Path) -> Any:
    target = Path(path)
    if target.stat().st_size > MAX_RECORD_BYTES:
        raise ValueError(f"Record exceeds size limit: {target}")
    return json.loads(target.read_bytes())


def clean_endpoint(value: str) -> str:
    """Validate an HTTP(S) base URL without inline credentials, query, or fragment."""
    parsed = urlsplit(value)
    if parsed.scheme not in ("http", "https") or not parsed.hostname or (
        parsed.username or parsed.password or parsed.query or parsed.fragment
    ):
        raise ValueError("Endpoint must be HTTP(S) without inline credentials, query, or fragment")
    return value.rstrip("/")


def redact(value: Any) -> Any:
    """Redact credentials and data-URI payloads before persisting logs."""
    if isinstance(value, dict):
        return {
            k: (
                "[REDACTED]"
                if k.lower().endswith(("_api_key", "_access_token", "_password", "_secret"))
                or k.lower() in {"authorization", "api_key", "access_token", "password", "secret", "token"}
                else redact(v)
            )
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [redact(v) for v in value]
    if isinstance(value, str) and value.startswith("data:"):
        return {"data_url_sha256": hashlib.sha256(value.encode("utf-8")).hexdigest()}
    return value


def expand_env_str(value: str) -> str:
    """Expand ``${VAR}`` or ``${VAR:-default}`` references using process environment."""
    pattern = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-(.*?))?\}")

    def _replace(match: re.Match[str]) -> str:
        name, default = match.group(1), match.group(2)
        if name in os.environ:
            return os.environ[name]
        if default is not None:
            return default
        raise ValueError(f"Required environment variable is not set: {name}")

    return pattern.sub(_replace, value)


def resolve_env_config(value: Any) -> Any:
    """Recursively expand ``${VAR}`` placeholders in a config dict/list."""
    if isinstance(value, dict):
        return {k: resolve_env_config(v) for k, v in value.items()}
    if isinstance(value, list):
        return [resolve_env_config(v) for v in value]
    if isinstance(value, str):
        return expand_env_str(value)
    return value


def start_output(output: Path, protected: list[Path]) -> Path:
    """Create a fresh staging directory, refusing to overwrite existing outputs."""
    output = Path(output).resolve()
    stage = output.with_name(output.name + ".staging")
    if output.exists() or stage.exists() or any(output.is_relative_to(Path(p).resolve()) for p in protected):
        raise ValueError(f"Refusing existing output/staging or writes inside protected inputs: {output}")
    stage.mkdir(parents=True)
    return stage


def finish_output(stage: Path, output: Path, metadata: dict[str, Any]) -> None:
    """Write a SHA-256 manifest and atomically finalize the output directory."""
    files = {
        p.relative_to(stage).as_posix(): {"sha256": digest(p), "size_bytes": p.stat().st_size}
        for p in sorted(stage.rglob("*"))
        if p.is_file()
    }
    write_json(stage / "manifest.json", {**metadata, "files": files})
    stage.rename(Path(output).resolve())


def verify_manifest(root: Path) -> dict[str, Any]:
    """Verify every file listed in ``manifest.json`` matches its recorded size and SHA-256."""
    root = Path(root).resolve()
    manifest = read_json(root / "manifest.json")
    for name, item in manifest["files"].items():
        path = inside(root, name)
        if path.stat().st_size != item["size_bytes"] or digest(path) != item["sha256"]:
            raise ValueError(f"Manifest integrity mismatch: {name}")
    return manifest


def snapshot_code(roots: list[Path]) -> dict[str, str]:
    """Hash all Python files under the given roots for run reproducibility."""
    files: dict[str, str] = {}
    for root in roots:
        root_path = Path(root).resolve()
        if not root_path.exists():
            raise ValueError(f"Missing code root: {root_path}")
        paths = [root_path] if root_path.is_file() else sorted(root_path.rglob("*.py"))
        for path in paths:
            if "__pycache__" not in path.parts:
                rel = path.name if root_path.is_file() else path.relative_to(root_path).as_posix()
                files[f"{root_path.name}/{rel}"] = digest(path)
    return files
