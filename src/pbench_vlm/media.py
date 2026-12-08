"""Deterministic lossless horizontal multi-view compositing via ffmpeg/ffprobe."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any

VIEW_COMBINATIONS = ("abc", "bc", "ab", "ac", "b", "c")
CAMERAS = {"a": "wrist", "b": "left_rear", "c": "right_rear"}
LAYOUT = "horizontal-native-v1"


def require_ffmpeg() -> tuple[str, str]:
    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise RuntimeError("ffmpeg and ffprobe are required on PATH for multi-view compositing")
    return ffmpeg, ffprobe


def probe(path: Path, ffprobe: str = "ffprobe") -> dict[str, Any]:
    """Inspect video/image stream geometry, frame count, FPS, and audio presence."""
    result = subprocess.run(
        [ffprobe, "-v", "error", "-show_streams", "-of", "json", str(path)],
        check=True,
        capture_output=True,
        text=True,
    )
    streams = json.loads(result.stdout)["streams"]
    video = next(s for s in streams if s["codec_type"] == "video")
    return {
        "width": int(video["width"]),
        "height": int(video["height"]),
        "frame_count": int(video.get("nb_frames", 1)),
        "fps": video.get("avg_frame_rate"),
        "audio": any(s["codec_type"] == "audio" for s in streams),
    }


def check_combo(combo: str) -> None:
    if combo not in VIEW_COMBINATIONS:
        raise ValueError(f"Unsupported view combination {combo!r}; choose from {VIEW_COMBINATIONS}")


def composite(
    inputs: dict[str, Path],
    combo: str,
    destination: Path,
    *,
    ffmpeg: str = "ffmpeg",
    ffprobe: str = "ffprobe",
    frame_count: int | None = None,
) -> dict[str, Any]:
    """Horizontally stack 640x480 camera tiles without resizing or blank padding.

    - ``combo="abc"`` produces a 1920x480 composite (``[wrist, left_rear, right_rear]``).
    - If ``frame_count`` is ``None``, writes a single PNG frame; otherwise writes a lossless H.264 MP4.
    """
    check_combo(combo)
    destination = Path(destination)
    if destination.exists():
        raise FileExistsError(destination)

    specs = [probe(inputs[CAMERAS[c]], ffprobe) for c in combo]
    for spec in specs:
        if (spec["width"], spec["height"]) != (640, 480):
            raise ValueError("Source tiles must be 640x480; implicit resizing is forbidden")
        if frame_count is not None and (spec["frame_count"] != frame_count or spec["fps"] != "30/1"):
            raise ValueError("Source views have unequal frame counts or non-30 FPS timing")

    args = [ffmpeg, "-nostdin", "-v", "error", "-n", "-filter_complex_threads", "1"]
    for c in combo:
        args += ["-threads", "1", "-i", str(inputs[CAMERAS[c]])]

    if frame_count is None:
        filters = [f"[{idx}:v]setpts=PTS-STARTPTS[i{idx}]" for idx in range(len(combo))]
    else:
        filters = [f"[{idx}:v]settb=1/30,setpts=N[i{idx}]" for idx in range(len(combo))]
    if len(combo) > 1:
        labels = "".join(f"[i{idx}]" for idx in range(len(combo)))
        filters.append(f"{labels}hstack=inputs={len(combo)}:shortest=1[out]")
        output_label = "[out]"
    else:
        output_label = "[i0]"

    args += ["-filter_complex", ";".join(filters), "-map", output_label, "-an"]
    if frame_count is None:
        args += ["-frames:v", "1", "-threads", "1"]
    else:
        args += [
            "-r", "30", "-c:v", "libx264", "-preset", "veryfast", "-crf", "0", "-pix_fmt", "yuv420p",
            "-fps_mode", "cfr", "-threads", "2", "-movflags", "+faststart",
        ]

    destination.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(args + [str(destination)], check=True, capture_output=True)

    actual = probe(destination, ffprobe)
    if (actual["width"], actual["height"]) != (640 * len(combo), 480) or actual["audio"]:
        raise ValueError("Composite output has invalid geometry or unexpected audio stream")
    if frame_count is not None and (actual["frame_count"] != frame_count or actual["fps"] != "30/1"):
        raise ValueError("Composite changed source video timing")

    return {
        **actual,
        "layout": LAYOUT,
        "camera_order": [CAMERAS[c] for c in combo],
    }
