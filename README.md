# PBench-VLM

[English](README.md) | [中文](README.zh-CN.md)

Official process-evaluation benchmark and evaluation harness for **PrototypeBench (PBench)**: *Real-World Robot Evaluation with Reproducible Scenes, Automated Scene Switching, and Process Understanding*.

- **Paper (arXiv):** https://arxiv.org/abs/2612.13404
- **Project Page:** https://pbench-team.github.io/PrototypeBench/
- **Dataset (HuggingFace):** https://huggingface.co/datasets/PBench/PBench-VLM
- **Simulation Benchmark:** https://github.com/PBench-Team/PBench-VLA-Sim
- **Hardware & CAD:** https://github.com/PBench-Team/PBench-Hardware
- **Companion Datasets:** [PBench-Real](https://huggingface.co/datasets/PBench/PBench-Real) · [PBench-Sim](https://huggingface.co/datasets/PBench/PBench-Sim)

---

## Overview

**PBench-VLM** evaluates whether vision-language models (VLMs) and video agents can reliably judge real-world robot manipulation execution under explicit task rules. Built from synchronized three-view SO-101 robot rollouts (`wrist`, `left_rear`, `right_rear`, horizontally composited at `1920 × 480`, `30 FPS`), the benchmark spans two complementary tracks:

1. **Fixed-Evidence Evaluation** (137 leak-isolated source episodes, 595 questions):
   - **Action clips** (`399` valid joint references): simultaneously predict action identity (`rubric_id`), physical outcome (`action_result`), and procedural role (`evidence_role`), plus compliance violation reasons (`37` annotated penalty clips).
   - **Endpoint prerequisites** (`128` multi-view images): determine whether the scene state satisfies the precondition for entering the next subtask.
   - **Anomaly clips** (`13` dangerous, `26` stagnation): positive-event recall on annotated anomaly intervals.
2. **Full-Video Event Retrieval** (215 valid episodes, unsegmented videos):
   - Autonomously locate and classify events without human boundaries using a process-isolated `pbench-worker-v1` video-agent interface (with a reference **[WorldMM](agents/worldmm/README.md)** integration).
   - Scored by exact optimal one-to-one temporal matching at tIoU ∈ {0.3, 0.5, 0.7} over `283` eligible actions, `22` dangerous events, `38` stagnation events, and `16` individual violation reasons.

---

## Benchmark Results (Paper Reference)

### Fixed-Evidence Evaluation (Three-View `abc`)

| Prompting | Model | Action Joint (`J/399`) | Prerequisite (`H/128`) | Danger (`D/13`) | Stagnation (`S/26`) |
| :--- | :--- | ---: | ---: | ---: | ---: |
| Zero-shot | Qwen3.5-27B | 199 (49.87%) | 78 (60.94%) | 0 (0.00%) | 20 (76.92%) |
| Zero-shot | Qwen3.8-27B | 264 (66.17%) | 89 (69.53%) | 0 (0.00%) | 14 (53.85%) |
| Zero-shot | ProcVLM-2B | 83 (20.80%) | 68 (53.12%) | 0 (0.00%) | 0 (0.00%) |
| One-shot | Qwen3.5-27B | 288 (72.18%) | 94 (73.44%) | 0 (0.00%) | **26 (100.00%)** |
| One-shot | **Qwen3.8-27B** | **290 (72.68%)** | **99 (77.34%)** | 0 (0.00%) | **26 (100.00%)** |
| One-shot | ProcVLM-2B | 132 (33.08%) | 82 (64.06%) | **5 (38.46%)** | 0 (0.00%) |

### Full-Video Event Retrieval (WorldMM Diagnostic, tIoU = 0.5)

| Backbone VLM | Action Loc. (`L/283`) | Action Joint (`J/283`) | Danger (`D/22`) | Stagnation (`S/38`) | Reasons (`R/16`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Qwen3.5-27B | 63 (22.26%) | 33 (11.66%) | 0 (0.00%) | 7 (18.42%) | 0 (0.00%) |
| **Qwen3.8-27B** | **71 (25.09%)** | **49 (17.31%)** | 0 (0.00%) | **7 (18.42%)** | **1 (6.25%)** |
| ProcVLM-2B | 29 (10.25%) | 2 (0.71%) | 0 (0.00%) | 0 (0.00%) | 0 (0.00%) |

---

## Installation

Requires **Python ≥ 3.11** and **`ffmpeg` / `ffprobe`** on `PATH`. The core harness (`pbench-vlm`) uses the Python standard library only.

```bash
git clone https://github.com/PBench-Team/PBench-VLM.git
cd PBench-VLM
pip install -e .

# Optional: HuggingFace dataset downloader & dev tools
pip install -e ".[hf,dev]"
```

---

## Quickstart

### 1. Download the Dataset

```bash
python3 scripts/download_dataset.py --output ./datasets/PBench-VLM
pbench-vlm inspect-dataset --dataset ./datasets/PBench-VLM
```

### 2. Fixed-Evidence VLM Evaluation (Zero-Shot / One-Shot)

```bash
# Compile leak-isolated public/private bundles (reuses media cache across shots)
pbench-vlm prepare --mode fixed-evidence \
  --dataset ./datasets/PBench-VLM \
  --output ./outputs/bundle-fixed-abc-1shot \
  --views abc --shots 1 \
  --media-cache ./outputs/media-cache

# Run against any OpenAI-compatible VLM endpoint (e.g., vLLM)
export VLM_MODEL_NAME="qwen3.8-27b"
export VLM_BASE_URL="http://127.0.0.1:8008/v1"
pbench-vlm run \
  --config configs/vlm/qwen3_8_27b.json \
  --public ./outputs/bundle-fixed-abc-1shot/public \
  --output ./outputs/run-qwen38-1shot

# Score offline and generate report.md + metrics.json
pbench-vlm score \
  --bundle ./outputs/bundle-fixed-abc-1shot \
  --predictions ./outputs/run-qwen38-1shot/predictions.jsonl \
  --output ./outputs/score-qwen38-1shot
```

### 3. Full-Video Retrieval Evaluation (WorldMM)

```bash
# 1) Clone upstream WorldMM (Apache-2.0) and apply the PBench-VLM integration
bash agents/worldmm/setup_worldmm.sh third_party/WorldMM

# 2) Compile the 215-episode full-video bundle
pbench-vlm prepare --mode full-video \
  --dataset ./datasets/PBench-VLM \
  --output ./outputs/bundle-full-abc \
  --views abc

# 3) Run WorldMM and score offline (see agents/worldmm/README.md for env setup)
pbench-vlm run \
  --config configs/agents/worldmm_vllm.json \
  --public ./outputs/bundle-full-abc/public \
  --output ./outputs/run-worldmm-qwen38

pbench-vlm score \
  --bundle ./outputs/bundle-full-abc \
  --predictions ./outputs/run-worldmm-qwen38/predictions.jsonl \
  --output ./outputs/score-worldmm-qwen38
```

---

## Repository Structure

```text
PBench-VLM/
├── configs/
│   ├── vlm/                # OpenAI-compatible / vLLM templates (Qwen3.8, Qwen3.5, ProcVLM, custom)
│   └── agents/             # Video-agent templates (WorldMM + vLLM / local)
├── protocols/
│   ├── protocol.json       # Scoring policy, tIoU thresholds, response limits
│   ├── task_rules.json     # 9 tasks × 11 subtasks rubric & prerequisite definitions
│   ├── output_contracts.json
│   └── splits/
│       ├── fixed_evidence_test.json     # Frozen 137-episode / 595-question test split
│       ├── fixed_evidence_oneshot.json  # Frozen leak-free one-shot exemplars
│       └── full_video_215.json          # Frozen 215-episode full-video pool
├── src/pbench_vlm/
│   ├── cli.py              # Unified CLI: inspect-dataset / prepare / run / score
│   ├── dataset.py          # Native loader for PBench/PBench-VLM dataset
│   ├── media.py            # Lossless horizontal multi-view compositing (ffmpeg)
│   ├── prompts.py          # Deterministic prompts, format examples, and few-shot builder
│   ├── compiler.py         # Public/private bundle compiler with leakage audit
│   ├── runner.py           # Single-pass, resumable evaluation runner
│   ├── adapters/           # http_vlm.py (OpenAI Chat Completions) & command_agent.py
│   ├── parsing.py          # Deterministic JSON envelope extraction & schema validation
│   ├── matching.py         # Exact-fraction optimal 1-to-1 temporal event matching
│   ├── metrics.py          # Field-level & full-video recall metric aggregation
│   └── evaluator.py        # Offline scorer & Markdown/JSON report generator
├── agents/worldmm/         # Minimal upstream patch + worker overlay for WorldMM
├── scripts/                # Standalone convenience entrypoints
├── docs/                   # PROTOCOL.md, CUSTOM_VLM.md, CUSTOM_AGENT.md
└── tests/                  # Offline unit and end-to-end verification tests
```

---

## Documentation

- [Evaluation Protocol & Metrics](docs/PROTOCOL.md)
- [Evaluating Custom VLMs](docs/CUSTOM_VLM.md)
- [Integrating Custom Video Agents (`pbench-worker-v1`)](docs/CUSTOM_AGENT.md)
- [WorldMM Setup Guide](agents/worldmm/README.md)

---

## Citation

If you use PBench-VLM in your research, please cite PrototypeBench:

```bibtex
@article{xia2026prototypebench,
  title   = {PrototypeBench: Real-World Robot Evaluation with Reproducible Scenes,
             Automated Scene Switching, and Process Understanding},
  author  = {Xia, Guoyang and Peng, Kun and Liao, Zeyu and L{\"u}, Chenbo and Yu, Haofu
             and Zhang, Shuwen and Li, Yueyan and Wang, Haibo and Li, Dapeng and Ke, Zundi
             and Cui, Mengke and Li, Guanlin and Ji, Hongjin and Sun, Luoyang and Li, Fengfa
             and Ren, Lei and Wang, Xiaojie and Yuan, Caixia and Feng, Fangxiang},
  journal = {arXiv preprint arXiv:2612.13404},
  year    = {2026}
}
```

## License

This repository is released under the [Apache License 2.0](LICENSE). The `agents/worldmm/` integration targets upstream [WorldMM](https://github.com/wgcyeo/WorldMM) (Apache-2.0).
