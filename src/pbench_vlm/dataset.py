"""Read-only loader for the public PBench-VLM dataset (HuggingFace PBench/PBench-VLM)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .io import inside, read_json, read_jsonl

DEFAULT_PROTOCOLS_DIR = Path(__file__).resolve().parents[2] / "protocols"


def process_dependency(dep: dict[str, Any]) -> bool:
    """Return True if a prerequisite requires full-process video rather than endpoint images."""
    text = (dep.get("dependency_id", "") + " " + dep.get("label", "")).lower()
    return any(token in text for token in ("unchanged", "untouched"))


def exclusion_closure(
    episodes: dict[str, dict[str, Any]],
    labels: dict[str, dict[str, Any]],
    seeds: set[str],
) -> set[str]:
    """Expand episode exclusions across shared lineage groups and confirmed execution chains."""
    excluded = set(seeds)
    groups: dict[tuple[str, ...], set[str]] = {}
    for eid, ep in episodes.items():
        if ep.get("lineage_group"):
            groups.setdefault(("lineage", str(ep["lineage_group"])), set()).add(eid)
        chain = labels[eid].get("chain") or {}
        if chain.get("human_confirmed"):
            if chain.get("chain_id"):
                groups.setdefault(("chain", str(chain["chain_id"])), set()).add(eid)
            for key in ("previous_episode_id", "next_episode_id"):
                other = chain.get(key)
                if other in episodes:
                    groups.setdefault(("link", eid, other), set()).update((eid, other))
    while True:
        prev = set(excluded)
        for members in groups.values():
            if members & excluded:
                excluded.update(members)
        if excluded == prev:
            return excluded


class PBenchVLMDataset:
    """Read-only interface to the PBench-VLM dataset and task-rule definitions.

    Expected directory structure (matches ``huggingface.co/datasets/PBench/PBench-VLM``)::

        <dataset_root>/
        ├── index/
        │   ├── episodes.jsonl
        │   ├── segments.jsonl
        │   └── rois.jsonl          (optional)
        ├── labels/
        │   ├── episodes.jsonl
        │   └── segments.jsonl
        └── media/
            ├── episodes/
            ├── segments/
            └── frames/
    """

    def __init__(self, root: Path, protocols_dir: Path | None = None) -> None:
        self.root = Path(root).resolve()
        self.protocols_dir = Path(protocols_dir).resolve() if protocols_dir else DEFAULT_PROTOCOLS_DIR

        for required in (
            "index/episodes.jsonl",
            "index/segments.jsonl",
            "labels/episodes.jsonl",
            "labels/segments.jsonl",
        ):
            if not (self.root / required).is_file():
                raise FileNotFoundError(f"Missing required dataset file: {self.root / required}")

        self.episodes: dict[str, dict[str, Any]] = {
            row["episode_id"]: row for row in read_jsonl(self.root / "index/episodes.jsonl")
        }
        self.episode_labels: dict[str, dict[str, Any]] = {
            row["episode_id"]: row for row in read_jsonl(self.root / "labels/episodes.jsonl")
        }
        self.segments: dict[str, dict[str, Any]] = {
            row["segment_id"]: row for row in read_jsonl(self.root / "index/segments.jsonl")
        }
        self.segment_labels: dict[str, dict[str, Any]] = {
            row["segment_id"]: row for row in read_jsonl(self.root / "labels/segments.jsonl")
        }
        rois_path = self.root / "index/rois.jsonl"
        self.rois: list[dict[str, Any]] = read_jsonl(rois_path) if rois_path.is_file() else []

        if set(self.episodes) != set(self.episode_labels):
            raise ValueError("Episode index and label IDs do not match")
        if set(self.segments) != set(self.segment_labels):
            raise ValueError("Segment index and label IDs do not match")

        self.task_rules: dict[str, Any] = read_json(self.protocols_dir / "task_rules.json")
        self.protocol: dict[str, Any] = read_json(self.protocols_dir / "protocol.json")
        self.output_contracts: dict[str, Any] = read_json(self.protocols_dir / "output_contracts.json")

    def task_definition(self, episode_id: str) -> dict[str, Any]:
        """Return the subtask rule dict (id, rubric_ids, rule_ids) for an episode."""
        ep = self.episodes[episode_id]
        grid_tasks = self.task_rules["tasks"][ep["grid_id"]]["subtasks"]
        for subtask in grid_tasks:
            if subtask["id"] == ep["subtask_id"]:
                return subtask
        raise KeyError(f"Unknown subtask {ep['subtask_id']} for grid {ep['grid_id']}")

    def episode_video(self, episode_id: str, view: str) -> Path:
        """Return the validated local path for one camera view of an episode."""
        media = self.episodes[episode_id]["media"][view]
        return inside(self.root, media["path"])

    def segment_video(self, segment_id: str, view: str) -> Path:
        """Return the validated local path for one camera view of a segmented clip."""
        media = self.segments[segment_id]["media"][view]
        return inside(self.root, media["path"])

    def endpoint_frame(self, episode_id: str, view: str, endpoint: str = "last") -> Path:
        """Return the validated local path for an episode endpoint PNG frame."""
        frame = self.episodes[episode_id]["endpoint_frames"][view][endpoint]
        return inside(self.root, frame["path"])

    def dependency(self, episode_id: str, dependency_id: str) -> dict[str, Any]:
        """Return the labeled handoff dependency record for an episode."""
        for dep in self.episode_labels[episode_id]["handoff"]["dependencies"]:
            if dep["dependency_id"] == dependency_id:
                return dep
        raise KeyError(f"Dependency {dependency_id!r} not found in episode {episode_id!r}")

    def summary(self) -> dict[str, Any]:
        """Return high-level corpus statistics."""
        seg_types = {}
        for lab in self.segment_labels.values():
            seg_types[lab["type"]] = seg_types.get(lab["type"], 0) + 1
        return {
            "root": str(self.root),
            "episodes": len(self.episodes),
            "segments": len(self.segments),
            "segment_types": seg_types,
            "rois": len(self.rois),
        }
