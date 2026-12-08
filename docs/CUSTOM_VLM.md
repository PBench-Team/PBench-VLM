# Evaluating Custom VLMs on Fixed-Evidence PBench-VLM

Any vision-language model served behind an **OpenAI-compatible `/v1/chat/completions` API** (vLLM, SGLang, llama.cpp, or hosted APIs supporting base64 `image_url` and `video_url`) can be evaluated directly without writing new code.

## 1. Serve Your VLM

Example using vLLM for an open-weight multimodal model (e.g., Qwen3.8-27B):

```bash
vllm serve /path/to/your-vlm-checkpoint \
  --served-model-name my-vlm \
  --host 127.0.0.1 --port 8008 \
  --max-model-len 65536 \
  --limit-mm-per-prompt '{"image": 16, "video": 4}'
```

## 2. Configure the Endpoint

Copy `configs/vlm/openai_compatible.json` or pass environment variables directly:

```bash
export VLM_MODEL_NAME="my-vlm"
export VLM_BASE_URL="http://127.0.0.1:8008/v1"
export VLM_API_KEY="EMPTY"  # Set a real key for remote APIs
```

Key inference settings aligned with the paper:
- `temperature`: `0`
- `max_tokens`: `4096`
- `enable_thinking`: `false`
- `media_io_kwargs.video.num_frames`: `32` (caps sampled frames consistently across 0-shot and 1-shot runs)
- `workers`: `1` (increase if your server supports concurrent multimodal batches)

## 3. Prepare, Run, and Score

```bash
# Zero-shot fixed-evidence bundle (137 episodes, 595 questions, 3-view abc)
pbench-vlm prepare --mode fixed-evidence --dataset ./datasets/PBench-VLM \
  --output ./outputs/bundle-fixed-abc-0shot --views abc --shots 0 \
  --media-cache ./outputs/media-cache

# One-shot bundle (reuses cached composite videos/images instantly)
pbench-vlm prepare --mode fixed-evidence --dataset ./datasets/PBench-VLM \
  --output ./outputs/bundle-fixed-abc-1shot --views abc --shots 1 \
  --media-cache ./outputs/media-cache

# Run inference (supports --resume if interrupted)
pbench-vlm run --config configs/vlm/openai_compatible.json \
  --public ./outputs/bundle-fixed-abc-1shot/public \
  --output ./outputs/run-my-vlm-1shot

# Offline scoring
pbench-vlm score \
  --bundle ./outputs/bundle-fixed-abc-1shot \
  --predictions ./outputs/run-my-vlm-1shot/predictions.jsonl \
  --output ./outputs/score-my-vlm-1shot
```

Inspect `./outputs/score-my-vlm-1shot/report.md` and `metrics.json` for the complete breakdown.
