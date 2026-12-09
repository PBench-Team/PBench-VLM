# PBench-VLM

[English](README.md) | [中文](README.zh-CN.md)

**PrototypeBench (PBench)** 的官方过程理解评测基准与评测框架（论文：*Real-World Robot Evaluation with Reproducible Scenes, Automated Scene Switching, and Process Understanding*）。

- **论文（arXiv）：** https://arxiv.org/abs/2612.13404
- **项目主页：** https://pbench-team.github.io/PrototypeBench/
- **数据集（HuggingFace）：** https://huggingface.co/datasets/PBench/PBench-VLM
- **仿真基准代码：** https://github.com/PBench-Team/PBench-VLA-Sim
- **硬件与 CAD：** https://github.com/PBench-Team/PBench-Hardware
- **配套数据集：** [PBench-Real](https://huggingface.co/datasets/PBench/PBench-Real) · [PBench-Sim](https://huggingface.co/datasets/PBench/PBench-Sim)

---

## 简介

**PBench-VLM** 用于检验视觉语言模型（VLM）与视频智能体（Video Agent）能否依据显式任务规则，可靠地评估真实机器人操作执行过程。数据源自 SO-101 机械臂在 4 类场景、9 个任务上的真实三视角录像（腕部 `wrist`、左后 `left_rear`、右后 `right_rear`，横向无损拼接为 `1920 × 480`、`30 FPS`），包含两条互补评测赛道：

1. **固定证据评测（Fixed-Evidence）**：137 个严格防泄漏测试 episode、共 595 题（支持 Zero-shot 与 One-shot）
   - **动作片段（`399` 有效联合参考）**：联合判定动作标识（`rubric_id`）、物理结果（`action_result`）与证据角色（`evidence_role`），并在 `37` 道扣分题上评估违规原因覆盖率。
   - **子任务前置条件（`128` 终点多视角图像）**：判断当前场景状态是否满足进入下一子任务的前置条件。
   - **异常片段（`13` 危险、`26` 停滞）**：已标异常事件正例召回率。
2. **全视频无边界检索（Full-Video Retrieval）**：215 个完整有效 episode
   - 通过进程隔离的 `pbench-worker-v1` 标准协议接入视频智能体（内置 **[WorldMM](agents/worldmm/README.md)** 参考基线）。
   - 在 tIoU ∈ {0.3, 0.5, 0.7} 下执行精确分数一对一最优时序匹配，统计 `283` 个有效动作、`22` 个危险事件、`38` 个停滞事件与 `16` 个独立违规原因的召回率。

---

## 安装

需要 **Python ≥ 3.11** 以及系统环境变量中的 **`ffmpeg` / `ffprobe`**。核心评测框架仅依赖 Python 标准库。

```bash
git clone https://github.com/PBench-Team/PBench-VLM.git
cd PBench-VLM
pip install -e .

# 可选：安装 HuggingFace 下载器与测试依赖
pip install -e ".[hf,dev]"
```

---

## 快速开始

### 1. 下载公开数据集

```bash
python3 scripts/download_dataset.py --output ./datasets/PBench-VLM
pbench-vlm inspect-dataset --dataset ./datasets/PBench-VLM
```

### 2. 固定证据 VLM 评测（Zero-shot / One-shot）

```bash
# 编译固定证据评测包（自动执行 public/private 隔离与防泄漏检查）
pbench-vlm prepare --mode fixed-evidence \
  --dataset ./datasets/PBench-VLM \
  --output ./outputs/bundle-fixed-abc-1shot \
  --views abc --shots 1 \
  --media-cache ./outputs/media-cache

# 对接任意 OpenAI 兼容 / vLLM 服务执行评测（支持 --resume 断点续跑）
export VLM_MODEL_NAME="qwen3.8-27b"
export VLM_BASE_URL="http://127.0.0.1:8008/v1"
pbench-vlm run \
  --config configs/vlm/qwen3_8_27b.json \
  --public ./outputs/bundle-fixed-abc-1shot/public \
  --output ./outputs/run-qwen38-1shot

# 离线计分并生成 report.md 与 metrics.json
pbench-vlm score \
  --bundle ./outputs/bundle-fixed-abc-1shot \
  --predictions ./outputs/run-qwen38-1shot/predictions.jsonl \
  --output ./outputs/score-qwen38-1shot
```

### 3. 全视频检索评测（WorldMM）

```bash
# 1) 拉取上游 WorldMM (Apache-2.0) 并应用 PBench-VLM 最小兼容补丁
bash agents/worldmm/setup_worldmm.sh third_party/WorldMM

# 2) 编译 215 集全视频评测包
pbench-vlm prepare --mode full-video \
  --dataset ./datasets/PBench-VLM \
  --output ./outputs/bundle-full-abc \
  --views abc

# 3) 运行 WorldMM 并离线计分（环境变量配置见 agents/worldmm/README.md）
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

## 详细文档

- [评测协议与指标定义](docs/PROTOCOL.md)
- [接入自定义 VLM](docs/CUSTOM_VLM.md)
- [接入自定义视频智能体 (`pbench-worker-v1`)](docs/CUSTOM_AGENT.md)
- [WorldMM 配置指南](agents/worldmm/README.md)

## 引用

如果你的研究使用了 PBench-VLM，请引用 PrototypeBench：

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

## 许可协议

本仓库采用 [Apache License 2.0](LICENSE) 开源协议；`agents/worldmm/` 集成适配自上游 [WorldMM](https://github.com/wgcyeo/WorldMM)（Apache-2.0）。
