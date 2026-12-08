"""Single-task pbench worker; model dependencies load only on execution."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import threading
import time
import traceback

INTERFACE = "pbench-worker-v1"


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def inside(root, name):
    relative = Path(name)
    path = (root / relative).resolve()
    if relative.is_absolute() or ".." in relative.parts or not path.is_relative_to(root.resolve()):
        raise ValueError("Input path escapes task")
    return path


def read_task(request):
    if request["interface_version"] != INTERFACE:
        raise ValueError("Unsupported worker contract")
    root = Path(request["input_root"]).resolve()
    packet = json.loads((root / "question.json").read_bytes())
    body = {k: v for k, v in packet.items() if k != "input_sha256"}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"),
                                       ensure_ascii=False, allow_nan=False).encode()).hexdigest()
    if (packet["input_sha256"] != digest or digest != request["input_sha256"] or
            packet["question_id"] != request["task_id"] or packet["protocol_id"] != request["protocol_id"]):
        raise ValueError("Input identity mismatch")
    if packet["kind"] != "full" or len(packet["assets"]) != 1 or packet["assets"][0]["kind"] != "video":
        raise ValueError("WorldMM requires one complete public video")
    for asset in packet["assets"]:
        if sha(inside(root, asset["path"])) != asset["sha256"]:
            raise ValueError("Input asset mismatch")
    groups={packet.get('agent_fewshot',{}).get('target_group')}
    for demo in packet.get('agent_demonstrations',[]):
        body={k:v for k,v in demo.items() if k!='content_sha256'}
        digest=hashlib.sha256(json.dumps(body,sort_keys=True,separators=(',',':'),ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        if digest!=demo['content_sha256'] or demo['source_group'] in groups:
            raise ValueError('Invalid or related demonstration')
        groups.add(demo['source_group'])
        if sha(inside(root,demo['asset']['path']))!=demo['asset']['sha256']:
            raise ValueError('Demonstration media changed')
    prompt_path = root / "task-prompt.txt"
    if prompt_path.exists() or "task_prompt_sha256" in request:
        if not prompt_path.is_file() or sha(prompt_path) != request.get("task_prompt_sha256"):
            raise ValueError("Rendered task prompt identity mismatch")
    return packet, json.loads((root / "output-contracts.json").read_bytes())


def describe_prompt(value):
    if isinstance(value, dict):
        return {k: describe_prompt(v) for k, v in value.items()}
    if isinstance(value, list):
        return [describe_prompt(v) for v in value]
    if hasattr(value, "tobytes") and hasattr(value, "size"):
        return {"pixels_sha256": hashlib.sha256(value.tobytes()).hexdigest(), "size": value.size}
    return value


def structured_instruction(text_format):
    schema = text_format.model_json_schema()
    examples = {
        "TripleRawOutput": {"triples": [["example subject", "example relation", "example object"]]},
        "NerRawOutput": {"named_entities": ["example entity"]},
    }
    instruction = "Return a JSON value matching this schema:\n" + json.dumps(schema)
    example = examples.get(text_format.__name__)
    if example is not None:
        instruction += ("\nComplete JSON format example (illustrative strings, not observed facts):\n" +
                        json.dumps(example) + "\nReplace illustrative strings with supported observations. "
                        "Use an empty array when none are supported. Return arrays as JSON arrays, "
                        "without schema keywords such as items or properties in the answer.")
        instruction += (" Keep at most 12 distinct, directly supported items. "
                        "Avoid repetitions and speculative combinations. "
                        "Close all JSON arrays and objects before ending the response.")
    return instruction


class AuditedModel:
    """One serialized client and budget for every memory and reasoning call."""

    benchmark_no_retry = True

    def __init__(self, model, output, config, deadline):
        self.client, self.model_name = model, config["model"]
        self.output, self.config, self.deadline = Path(output), config, deadline
        self.lock = threading.RLock()
        self.calls, self.total_tokens, self.total_images = 0, 0, 0
        self.failed, self.last_response, self.stage = False, None, "memory"
        self.client.model.response_observer = self.observe
        self.client.model.preserve_text = True

    def observe(self, response):
        self.last_response = response
        write(self.output / "calls" / f"{self.calls:04d}-response.json", response)

    def generate(self, prompt, text_format=None, **kwargs):
        with self.lock:
            if self.failed:
                raise RuntimeError("Earlier model failure; implicit retry disabled")
            if time.monotonic() >= self.deadline or self.calls >= self.config["max_calls"]:
                self.failed = True
                raise TimeoutError("Global model budget exhausted")
            max_tokens = kwargs.pop("max_new_tokens", self.config["call_max_tokens"])
            if max_tokens > self.config["max_total_output_tokens"] - self.total_tokens:
                self.failed = True
                raise RuntimeError("Output token budget cannot fit another call")
            if text_format is not None and self.config["provider"] == "qwen3vl":
                prompt = ([{"role": "user", "content": prompt}] if isinstance(prompt, str) else list(prompt))
                prompt.append({"role": "user", "content": structured_instruction(text_format)})
            description = describe_prompt(prompt)
            image_count = json.dumps(description).count('"pixels_sha256"')
            if image_count > self.config["max_images_per_call"] or (
                    self.total_images + image_count > self.config["max_total_images"]):
                self.failed = True
                raise RuntimeError("Image budget exceeded")
            self.total_images += image_count
            self.calls += 1
            self.last_response = None
            write(self.output / "calls" / f"{self.calls:04d}-request.json",
                  {"stage": self.stage, "prompt": description, "max_new_tokens": max_tokens,
                   "structured_schema": text_format.model_json_schema() if text_format else None})
            start, status = time.monotonic(), {"stage": self.stage}
            try:
                if hasattr(self.client.model, "client"):
                    self.client.model.client.timeout = max(1, min(self.config["api_timeout_s"], self.deadline - start))
                result = self.client.generate(prompt, text_format=text_format,
                                              max_new_tokens=max_tokens, do_sample=False, **kwargs)
                if self.last_response is None:
                    raise RuntimeError("No auditable model response")
                usage = self.last_response.get("usage") or {}
                self.total_tokens += usage.get("completion_tokens", max_tokens)
                if text_format is not None and self.last_response["finish_reason"] == "length":
                    raise RuntimeError("Internal structured response truncated")
                status["ok"] = True
                return result
            except Exception as exc:
                self.failed = True
                status.update(ok=False, error_type=type(exc).__name__)
                raise
            finally:
                status["elapsed_s"] = time.monotonic() - start
                write(self.output / "calls" / f"{self.calls:04d}-status.json", status)

    def generate_batch(self, prompts, **kwargs):
        return [self.generate(p, **kwargs) for p in prompts]

    def check(self):
        if self.failed:
            raise RuntimeError("Memory construction swallowed a model failure")
        if time.monotonic() >= self.deadline:
            raise TimeoutError("Task deadline exhausted")


def validate_config(config):
    if config.get("provider") not in ("openai-compatible", "qwen3vl"):
        raise ValueError("Explicit API or local provider required")
    for name in ("max_calls", "max_total_output_tokens", "call_max_tokens", "final_max_tokens",
                 "max_images_per_call", "max_total_images", "max_rounds", "frames_per_window",
                 "image_size", "api_timeout_s", "caption_window_s"):
        if type(config.get(name)) is not int or config[name] <= 0:
            raise ValueError(f"Positive integer budget required: {name}")
    if config.get("memory_profile") != "episodic_semantic_visual":
        raise ValueError("This profile requires all three WorldMM memories")


def execute(request):
    packet, contracts = read_task(request)
    config = request["worker_config"]
    validate_config(config)
    output = Path(request["output_root"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError("Worker output must be empty")
    os.environ["WORLDMM_API_MAX_CONCURRENCY"] = "1"
    os.environ["WORLDMM_API_ENABLE_THINKING"] = "0"
    from worldmm.llm import LLMModel
    from .evidence_task import evidence_task
    started = time.monotonic()
    options = {"max_retries": 1 if config["provider"] == "qwen3vl" else 0,
               "max_size": (config["image_size"], config["image_size"])}
    native_resolution = packet["assets"][0].get("layout") == "horizontal-native-v1"
    if native_resolution:
        options.update(max_size=None, max_size_video=None)
    if config["provider"] == "openai-compatible":
        options.update(base_url=config["base_url"], timeout=config["api_timeout_s"])
        if native_resolution:
            options["extra_body"] = {"mm_processor_kwargs": {"do_resize": False}}
    model = LLMModel(config["model"], provider=config["provider"], **options)
    audited = AuditedModel(model, output, config, started + request["timeout_s"])
    write(output / "effective-config.json", {**config, "isolation": "development_unisolated",
          "effective_image_max_size": options["max_size"],
          "media_resolution_policy": "native" if native_resolution else "legacy_thumbnail",
          "model_path": getattr(model.model, "model_name", config["model"]),
          "packages": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "openai", "decord")},
          "visible_gpus": os.environ.get("CUDA_VISIBLE_DEVICES"),
          "model_identity_basis": "user_confirmed_local_weights"})
    answer = evidence_task(packet, contracts, Path(request["input_root"]), output, audited, config)
    audited.check()
    if not isinstance(answer, str) or not answer:
        raise ValueError("No final model text")
    (output / "final.txt").write_bytes(answer.encode("utf-8"))
    return {"interface_version": INTERFACE, "task_id": request["task_id"],
            "execution_status": "ok", "final_file": "final.txt", "model_calls": audited.calls,
            "elapsed_s": time.monotonic() - started, "output_tokens": audited.total_tokens,
            "images_sent": audited.total_images, "finish_reason": audited.last_response["finish_reason"],
            "memory_profile": config["memory_profile"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--request", type=Path, required=True)
    args = parser.parse_args()
    request = json.loads(args.request.read_bytes())
    result_path = Path(request["output_root"]) / "result.json"
    if result_path.exists():
        raise FileExistsError("Completed worker result exists")
    try:
        result = execute(request)
    except Exception as exc:
        traceback.print_exc()
        result = {"interface_version": INTERFACE, "task_id": request["task_id"],
                  "execution_status": "failed", "error_type": type(exc).__name__}
    write(result_path, result)


if __name__ == "__main__":
    main()
