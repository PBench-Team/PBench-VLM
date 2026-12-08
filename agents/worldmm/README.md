# WorldMM Video-Agent Baseline for PBench-VLM

This directory provides the PBench-VLM full-video retrieval integration for **[WorldMM](https://github.com/wgcyeo/WorldMM)** (licensed under Apache-2.0). Rather than vendoring third-party code or unrelated datasets into `PBench-VLM`, this directory contains:

- `upstream.patch` — minimal compatibility patch against upstream `wgcyeo/WorldMM` commit `3a55b65` (local/offline model resolution, OpenAI-compatible vLLM backend support, and a zero-weight HippoRAG edge-case fix).
- `overlay/src/worldmm/` — PBench-VLM worker modules (`pbench_worker.py`, `evidence_task.py`, `event_review.py`, `openai_compatible.py`, `config.py`) implementing the `pbench-worker-v1` interface.
- `setup_worldmm.sh` — automated script to clone upstream WorldMM, verify the pinned commit, apply `upstream.patch`, and copy `overlay/`.

## Setup

```bash
bash agents/worldmm/setup_worldmm.sh third_party/WorldMM
```

Follow `third_party/WorldMM/README.md` to install WorldMM's Python environment (GPU + PyTorch + Decord + HippoRAG dependencies).

## Running Full-Video Evaluation

1. Serve your target VLM (e.g., Qwen3.8-27B, Qwen3.5-27B, or ProcVLM-2B) behind an OpenAI-compatible endpoint (e.g., vLLM on `http://127.0.0.1:8008/v1`).
2. Export environment variables used by `configs/agents/worldmm_vllm.json`:

```bash
export WORLDMM_ROOT="$(pwd)/third_party/WorldMM"
export WORLDMM_PYTHON="/path/to/worldmm-env/bin/python"
export WORLDMM_MODELS_DIR="/path/to/local/embedding/models"  # Optional if using HuggingFace Hub
export VLM_MODEL_NAME="qwen3.8-27b"
export VLM_BASE_URL="http://127.0.0.1:8008/v1"
```

3. Prepare the 215-episode full-video bundle and run:

```bash
pbench-vlm prepare --mode full-video --dataset ./datasets/PBench-VLM --output ./outputs/bundle-full-abc
pbench-vlm run --config configs/agents/worldmm_vllm.json \
  --public ./outputs/bundle-full-abc/public \
  --output ./outputs/run-worldmm-qwen38
pbench-vlm score \
  --bundle ./outputs/bundle-full-abc \
  --predictions ./outputs/run-worldmm-qwen38/predictions.jsonl \
  --output ./outputs/score-worldmm-qwen38
```

## Attribution

WorldMM is developed by the WorldMM authors and released under the [Apache License 2.0](https://github.com/wgcyeo/WorldMM/blob/main/LICENSE). All modifications in `upstream.patch` and `overlay/` are provided under the same Apache-2.0 license.
