"""Standard-library OpenAI-compatible Chat Completions client for VLM evaluation."""

from __future__ import annotations

import base64
import json
import mimetypes
import os
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

from ..io import MAX_RECORD_BYTES, clean_endpoint, inside, load_record, redact, save_atomic
from ..prompts import all_packet_assets, build_chat_messages, render_task_prompt


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


def execute(request: dict[str, Any], config: dict[str, Any], attempt_dir: Path) -> dict[str, Any]:
    """Send one fixed-evidence question (0-shot or 1-shot) to an OpenAI-compatible endpoint."""
    packet = load_record(attempt_dir / "input/question.json")
    contract_defs = load_record(attempt_dir / "input/output-contracts.json")
    prompt_path = attempt_dir / "input/task-prompt.txt"
    text = prompt_path.read_text(encoding="utf-8") if prompt_path.exists() else render_task_prompt(packet, contract_defs)

    def encode_asset(asset: dict[str, Any]) -> dict[str, Any]:
        path = inside(attempt_dir / "input", asset["path"])
        mime = mimetypes.guess_type(path.name)[0]
        if mime not in ("video/mp4", "image/png", "image/jpeg"):
            raise ValueError(f"Unsupported media MIME type: {mime!r}")
        kind = "video_url" if asset["kind"] == "video" else "image_url"
        url = f"data:{mime};base64," + base64.b64encode(path.read_bytes()).decode("ascii")
        return {"type": kind, kind: {"url": url}}

    assets = all_packet_assets(packet)
    payload: dict[str, Any] = {
        "model": config["model"],
        "messages": build_chat_messages(packet, text, encode_asset),
        "temperature": config.get("temperature", 0),
        "max_tokens": config.get("max_tokens", 4096),
    }

    if assets and all(a.get("layout") == "horizontal-native-v1" for a in assets):
        payload["mm_processor_kwargs"] = {"do_resize": False}
    if "media_io_kwargs" in config:
        payload["media_io_kwargs"] = config["media_io_kwargs"]
    if "fewshot" in packet and any(a["kind"] == "video" for a in assets):
        payload.setdefault("mm_processor_kwargs", {})["do_sample_frames"] = False
        media_opts = dict(payload.get("media_io_kwargs", {}))
        video_opts = {"num_frames": 32, **media_opts.get("video", {})}
        video_opts.update(video_backend="opencv", fps=-1)
        media_opts["video"] = video_opts
        payload["media_io_kwargs"] = media_opts
    if "enable_thinking" in config:
        payload["chat_template_kwargs"] = {"enable_thinking": config["enable_thinking"]}

    save_atomic(attempt_dir / "http-request.json", redact(payload))

    headers = {"Content-Type": "application/json"}
    if config.get("api_key_env"):
        api_key = os.environ.get(config["api_key_env"])
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

    url = clean_endpoint(config["base_url"]) + "/chat/completions"
    req = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    try:
        with urllib.request.build_opener(_NoRedirect).open(req, timeout=request["timeout_s"]) as resp:
            raw = resp.read(MAX_RECORD_BYTES + 1)
    except urllib.error.HTTPError as exc:
        body = exc.read(MAX_RECORD_BYTES).decode("utf-8", errors="replace")
        save_atomic(attempt_dir / "http-error.json", {"status": exc.code, "body": redact(body)})
        raise

    if len(raw) > MAX_RECORD_BYTES:
        raise ValueError("HTTP response exceeded size limit")

    response = json.loads(raw)
    save_atomic(attempt_dir / "response.json", redact(response))
    choice = response["choices"][0]
    final = choice["message"].get("content")
    if not isinstance(final, str) or not final:
        raise ValueError("Endpoint returned empty message content")

    (attempt_dir / "final.txt").write_bytes(final.encode("utf-8"))
    return {
        "execution_status": "ok",
        "raw_response": final,
        "finish_reason": choice.get("finish_reason"),
        "usage": response.get("usage"),
        "reported_model": response.get("model"),
    }
