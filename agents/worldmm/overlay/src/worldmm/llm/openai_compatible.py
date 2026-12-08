"""Chat Completions transport for local or remote multimodal model servers."""

import base64
import io
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import BoundedSemaphore

from openai import OpenAI
from PIL import Image


class ChatCompletionsModel:
    """Translate WorldMM image/video messages and Pydantic outputs to an API."""

    def __init__(self, model_name, *, base_url=None, api_key=None, max_retries=3,
                 timeout=600, fps=None, nframes=None, max_size=(512, 512),
                 max_size_video=(256, 256), quality=85, response_observer=None,
                 preserve_text=False, **kwargs):
        if fps is not None and nframes is not None:
            raise ValueError("Specify fps or nframes, not both")
        if fps is not None and fps <= 0:
            raise ValueError("fps must be positive")
        if nframes is not None and nframes <= 0:
            raise ValueError("nframes must be positive")
        self.model_name, self.kwargs = model_name, kwargs
        self.fps, self.nframes = fps, nframes
        self.max_size, self.max_size_video = max_size, max_size_video
        self.quality = quality
        self.response_observer = response_observer
        self.preserve_text = preserve_text
        self.concurrency = max(1, int(os.getenv("WORLDMM_API_MAX_CONCURRENCY", "2")))
        self._slots = BoundedSemaphore(self.concurrency)
        self.client = OpenAI(
            base_url=base_url or os.environ["WORLDMM_API_BASE_URL"],
            api_key=api_key or os.getenv("WORLDMM_API_KEY", "EMPTY"),
            max_retries=max_retries, timeout=timeout,
        )

    def _image(self, value, size):
        if isinstance(value, (str, Path)):
            with Image.open(value) as source:
                img = source.convert("RGB")
        elif isinstance(value, Image.Image):
            img = value.convert("RGB").copy()
        else:
            raise TypeError(f"Unsupported image type: {type(value)}")
        if size is not None:
            img.thumbnail(size, Image.Resampling.LANCZOS)
        buffer = io.BytesIO()
        if size is None:
            img.save(buffer, format="PNG")
        else:
            img.save(buffer, format="JPEG", quality=self.quality)
        data = base64.b64encode(buffer.getvalue()).decode("ascii")
        mime = "image/png" if size is None else "image/jpeg"
        return {"type": "image_url", "image_url": {"url": f"data:{mime};base64," + data}}

    def _video(self, path):
        from decord import VideoReader, cpu

        reader = VideoReader(str(path), ctx=cpu(0))
        count, rate = len(reader), reader.get_avg_fps()
        if count == 0 or rate <= 0:
            raise ValueError(f"Invalid video: {path}")
        if self.nframes is not None:
            n = min(self.nframes, count)
            indices = [round(i * (count - 1) / max(1, n - 1)) for i in range(n)]
        else:
            step = max(1, int(rate / (self.fps or 1)))
            indices = sorted(set(list(range(0, count, step)) + [count - 1]))
        content = []
        for index in indices:
            content.append({"type": "text", "text": f"Frame at {index / rate:.2f}s:"})
            content.append(self._image(Image.fromarray(reader[index].asnumpy()), self.max_size_video))
        return content

    def _messages(self, prompt):
        if isinstance(prompt, str):
            return [{"role": "user", "content": prompt}]
        messages = []
        for message in prompt:
            content = message["content"]
            if not isinstance(content, str):
                parts = []
                for part in content:
                    if part["type"] == "image":
                        parts.append(self._image(part["image"], self.max_size))
                    elif part["type"] == "video":
                        parts.extend(self._video(part["video"]))
                    elif part["type"] in {"text", "image_url"}:
                        parts.append(dict(part))
                    else:
                        raise ValueError(f"Unsupported content type: {part['type']}")
                content = parts
            messages.append({**message, "content": content})
        return messages

    def generate(self, prompt, *, text_format=None, **kwargs):
        params = {**self.kwargs, **kwargs}
        params.setdefault("max_tokens", params.pop("max_new_tokens", 2048))
        if params.pop("do_sample", None) is False:
            params["temperature"] = 0
        thinking = os.getenv("WORLDMM_API_ENABLE_THINKING")
        if thinking is not None:
            extra = dict(params.get("extra_body") or {})
            template = dict(extra.get("chat_template_kwargs") or {})
            template.setdefault("enable_thinking", thinking == "1")
            extra["chat_template_kwargs"] = template
            params["extra_body"] = extra
        if text_format is not None:
            params["response_format"] = {
                "type": "json_schema", "json_schema": {
                    "name": text_format.__name__,
                    "schema": text_format.model_json_schema(), "strict": True,
                },
            }
        with self._slots:
            response = self.client.chat.completions.create(
                model=self.model_name, messages=self._messages(prompt), **params,
            )
        choice = response.choices[0]
        if self.response_observer is not None:
            self.response_observer({"content": choice.message.content,
                                    "finish_reason": choice.finish_reason,
                                    "model": response.model,
                                    "usage": response.usage.model_dump() if response.usage else None})
        if choice.finish_reason == "length" and (not self.preserve_text or text_format is not None):
            raise RuntimeError("Model output was truncated; increase max_tokens")
        content = choice.message.content
        if not content:
            raise RuntimeError("Model returned no text content")
        return text_format.model_validate_json(content) if text_format else content

    def generate_batch(self, batch_prompts, **kwargs):
        with ThreadPoolExecutor(max_workers=self.concurrency) as executor:
            return list(executor.map(lambda prompt: self.generate(prompt, **kwargs), batch_prompts))
