# Integrating a Custom Video Agent (`pbench-worker-v1`)

PBench-VLM isolates full-video agents behind a language- and framework-agnostic subprocess contract (`pbench-worker-v1`), allowing you to benchmark any video-agent architecture without modifying the runner or scorer.

## Worker Contract

For each episode, `pbench-vlm run` creates an isolated attempt directory and invokes your configured `command` with:

```bash
<your_command...> --request /path/to/attempt-001/request.json
```

### Input (`request.json`)

```json
{
  "interface_version": "pbench-worker-v1",
  "task_id": "ep001-abc-full",
  "input_root": "/path/to/attempt-001/input",
  "output_root": "/path/to/attempt-001/work",
  "protocol_id": "pbench-vlm-full-abc:...",
  "input_sha256": "<sha256>",
  "task_prompt_sha256": "<sha256>",
  "timeout_s": 5400,
  "worker_config": {}
}
```

Inside `input_root`:
- `question.json` — public question packet containing `prompt`, `output_contract`, `assets` (path to the `1920x480` 3-view MP4 video), and `agent_task` (`instruction`, `criteria`).
- `output-contracts.json` — global output vocabulary and schema definitions.
- `task-prompt.txt` — pre-rendered complete prompt ready for LLM/VLM consumption.
- `media/<question_id>.mp4` — lossless 3-view execution video.

### Output (`<output_root>/result.json`)

Write your agent's raw JSON response string to a file inside `output_root` (e.g., `final.txt`) and write `result.json`:

```json
{
  "interface_version": "pbench-worker-v1",
  "task_id": "ep001-abc-full",
  "execution_status": "ok",
  "final_file": "final.txt"
}
```

If execution fails, set `"execution_status": "failed"` (optionally include `"error_type"` and `"error_message"`).

## Config Template

```json
{
  "system_id": "my-video-agent-v1",
  "track": "agent",
  "adapter": "command",
  "model": "my-backbone-vlm",
  "timeout_s": 5400,
  "workers": 1,
  "command": ["python3", "-m", "my_agent.pbench_worker"],
  "env": {
    "CUDA_VISIBLE_DEVICES": "${CUDA_VISIBLE_DEVICES:-0}"
  },
  "worker_config": {
    "max_rounds": 5
  }
}
```

See `agents/worldmm/overlay/src/worldmm/benchmarks/pbench_worker.py` for a complete reference implementation.
