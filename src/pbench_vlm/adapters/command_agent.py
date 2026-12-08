"""Process-isolated ``pbench-worker-v1`` command adapter for video agents (e.g., WorldMM)."""

from __future__ import annotations

import os
import signal
import subprocess
import time
from pathlib import Path
from typing import Any

from ..io import INTERFACE_VERSION, MAX_RECORD_BYTES, inside, load_record


def execute(request: dict[str, Any], config: dict[str, Any], attempt_dir: Path) -> dict[str, Any]:
    """Run an external video-agent worker in a fresh process group with strict timeout control."""
    env = {k: os.environ[k] for k in ("PATH", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "HOME") if k in os.environ}
    env.update(config.get("env", {}))
    for name in config.get("pass_env", []):
        if name in os.environ:
            env[name] = os.environ[name]
    env["PYTHONUNBUFFERED"] = "1"

    argv = list(config["command"]) + ["--request", str(attempt_dir / "request.json")]
    started = time.monotonic()

    with (attempt_dir / "stdout.log").open("xb") as stdout, (attempt_dir / "stderr.log").open("xb") as stderr:
        proc = subprocess.Popen(
            argv,
            cwd=attempt_dir / "work",
            env=env,
            stdout=stdout,
            stderr=stderr,
            start_new_session=True,
        )
        try:
            while proc.poll() is None:
                if time.monotonic() - started > request["timeout_s"]:
                    raise TimeoutError("Agent worker deadline exceeded")
                if max(os.fstat(stdout.fileno()).st_size, os.fstat(stderr.fileno()).st_size) > MAX_RECORD_BYTES:
                    raise ValueError("Agent worker log exceeded size limit")
                time.sleep(0.1)
            if proc.returncode != 0:
                raise RuntimeError(f"Agent worker exited with code {proc.returncode}")
        finally:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            proc.wait()

    result = load_record(attempt_dir / "work/result.json")
    if result.get("interface_version") != INTERFACE_VERSION or result.get("task_id") != request["task_id"]:
        raise ValueError("Worker result interface_version or task_id mismatch")
    if result.get("execution_status") not in ("ok", "failed"):
        raise ValueError("Invalid worker execution_status")

    final = ""
    if result["execution_status"] == "ok":
        final_path = inside(attempt_dir / "work", result["final_file"])
        if final_path.stat().st_size > MAX_RECORD_BYTES:
            raise ValueError("Worker final response exceeded size limit")
        final = final_path.read_bytes().decode("utf-8")
        if not final:
            raise ValueError("Worker returned empty final response")
        (attempt_dir / "final.txt").write_bytes(final.encode("utf-8"))

    return {**result, "raw_response": final}
