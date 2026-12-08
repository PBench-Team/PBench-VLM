"""Deterministic JSON envelope extraction and strict/compatible schema validation."""

from __future__ import annotations

import copy
import json
import math
import re
from typing import Any

from .prompts import ACTION_RESULTS, COMPLIANCE_ISSUES, EVIDENCE_ROLES

EXTRACTION_VERSION = "json-envelope-v2"
EXTRACTION_POLICIES = ("compatible", "strict")

_FENCE = re.compile(r"^ {0,3}(`{3,}|~{3,})([^\r\n]*)\r?$", re.MULTILINE)
_WRAPPERS = ("answer", "response", "result", "prediction", "output")
_KIND_FIELDS = {
    "full": {"events", "rubric_summary", "coverage_notes"},
    "event": {"events", "danger", "stagnation", "coverage_notes"},
    "clip": {"rubric_id", "rule_id", "action_result", "start_s", "end_s"},
    "handoff": {"prerequisite_id", "status", "evidence_views"},
}

_DEFAULT_LIMITS = {
    "max_response_bytes": 1048576,
    "max_events": 1000,
    "time_epsilon_s": 0.000001,
}
_ACTION_FIELDS = (
    "rubric_id",
    "rule_id",
    "action_result",
    "evidence_role",
    "compliance_issues",
    "compliance_assessment",
    "actual_object",
    "actual_source",
    "actual_target",
    "evidence_views",
    "evidence_description",
)
_TIME_FIELDS = ("start_s", "end_s")
_EVIDENCE_FIELDS = ("evidence_views", "evidence_description")


class ExtractionError(ValueError):
    def __init__(self, code: str) -> None:
        self.code = code
        super().__init__(code)


def _fences(raw: str) -> list[tuple[int, int, str]]:
    opened = None
    spans = []
    for match in _FENCE.finditer(raw):
        marker, label = match.groups()
        if opened is None:
            opened = (marker, label.strip().lower(), match.end())
        elif marker[0] == opened[0][0] and len(marker) >= len(opened[0]) and not label.strip():
            spans.append((opened[2], match.start(), opened[1]))
            opened = None
    if opened is not None:
        raise ExtractionError("unclosed_code_fence")
    return spans


def _containers(raw: str) -> list[tuple[int, int]]:
    stack: list[str] = []
    spans: list[tuple[int, int]] = []
    quoted = escaped = False
    start = 0
    for idx, ch in enumerate(raw):
        if quoted:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                quoted = False
            continue
        if stack and ch == '"':
            quoted = True
        elif ch in "{[":
            if not stack:
                start = idx
            stack.append(ch)
        elif stack and ch in "}]":
            if stack.pop() != {"}": "{", "]": "["}[ch]:
                raise ExtractionError("invalid_json")
            if not stack:
                spans.append((start, idx + 1))
                if len(spans) > 1:
                    raise ExtractionError("ambiguous_json_candidates")
    if stack:
        raise ExtractionError("invalid_json")
    return spans


def extract_json_text(raw: str, policy: str) -> tuple[str, dict[str, Any]]:
    """Extract a single unchanged JSON slice and return auditable metadata."""
    stripped = raw.strip()
    start = len(raw) - len(raw.lstrip())
    record: dict[str, Any] = {
        "version": EXTRACTION_VERSION,
        "policy": policy,
        "strategy": "direct_json",
        "span_chars": [start, start + len(stripped)],
        "wrapper_path": [],
    }
    if policy == "strict":
        return stripped, record
    try:
        json.loads(stripped)
        return stripped, record
    except json.JSONDecodeError:
        pass
    fences = _fences(raw)
    spans = _containers(raw)
    if not spans:
        raise ExtractionError("invalid_json")
    left_s, right_s = spans[0]
    strategy = "prose_json"
    if fences:
        if len(fences) != 1:
            raise ExtractionError("ambiguous_json_candidates")
        f_left, f_right, label = fences[0]
        if label not in ("", "json", "application/json"):
            raise ExtractionError("unsupported_code_fence")
        if not (f_left <= left_s < right_s <= f_right):
            raise ExtractionError("ambiguous_json_candidates")
        if raw[f_left:left_s].strip() or raw[right_s:f_right].strip():
            raise ExtractionError("invalid_json")
        strategy = "markdown_json" if label else "markdown_unlabelled"
    record.update(strategy=strategy, span_chars=[left_s, right_s])
    return raw[left_s:right_s], record


def _unwrap(answer: Any, kind: str, record: dict[str, Any]) -> Any:
    if record["policy"] == "strict":
        return answer
    for _ in range(8):
        if not isinstance(answer, dict):
            return answer
        if _KIND_FIELDS[kind].intersection(answer):
            return answer
        keys = [k for k in _WRAPPERS if isinstance(answer.get(k), dict)]
        if not keys:
            return answer
        if len(keys) > 1:
            raise ExtractionError("ambiguous_json_candidates")
        if any(isinstance(v, (dict, list)) for k, v in answer.items() if k != keys[0]):
            raise ExtractionError("ambiguous_json_candidates")
        record["wrapper_path"].append(keys[0])
        answer = answer[keys[0]]
    raise ExtractionError("too_many_envelopes")


def _is_finite_number(value: Any) -> bool:
    return type(value) in (int, float) and (type(value) is int or math.isfinite(value))


def _field_path(parent: str, key: str) -> str:
    return f"{parent}.{key}" if key.isidentifier() else f"{parent}[{json.dumps(key)}]"


def _root_field(path: str, parent: str = "$") -> str:
    suffix = path.removeprefix(parent)
    if suffix.startswith('["'):
        return json.JSONDecoder().raw_decode(suffix[1:])[0]
    if suffix.startswith("."):
        return suffix[1:].split(".")[0].split("[")[0]
    return "$"


def _validate_contract(contract: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(contract, dict):
        raise ValueError("contract must be an object")
    if contract.get("kind") not in ("full", "clip", "event", "handoff"):
        raise ValueError(f"Unsupported contract kind: {contract.get('kind')!r}")
    if contract.get("issue_policy") not in (None, "penalty_known_reasons"):
        raise ValueError("Unsupported issue_policy")
    for key in ("active_views", "rubric_ids", "rule_ids"):
        values = contract.get(key)
        if (
            not isinstance(values, list)
            or any(not isinstance(v, str) or not v for v in values)
            or len(set(values)) != len(values)
        ):
            raise ValueError(f"{key} must be a unique list of nonempty strings")
    dep = contract.get("dependency_id")
    if (
        "dependency_id" not in contract
        or (dep is not None and (not isinstance(dep, str) or not dep))
        or (contract["kind"] == "handoff" and dep is None)
    ):
        raise ValueError("Invalid dependency_id")
    duration = contract.get("duration_s")
    if not _is_finite_number(duration) or duration < 0:
        raise ValueError("duration_s must be finite and nonnegative")
    supplied = contract.get("limits", {})
    if not isinstance(supplied, dict) or supplied.keys() - _DEFAULT_LIMITS.keys():
        raise ValueError("Invalid limits")
    limits = {**_DEFAULT_LIMITS, **supplied}
    for key in ("max_response_bytes", "max_events"):
        if type(limits[key]) is not int or limits[key] <= 0:
            raise ValueError(f"{key} must be a positive integer")
    if not _is_finite_number(limits["time_epsilon_s"]) or limits["time_epsilon_s"] < 0:
        raise ValueError("time_epsilon_s must be finite and nonnegative")
    return limits


class _Pairs(list):
    """Preserve raw JSON object key/value pairs to detect duplicate keys."""


class _DecodeError(ValueError):
    def __init__(self, path: str, code: str) -> None:
        self.path = path
        self.code = code


def _decode(value: Any, path: str = "$") -> Any:
    if isinstance(value, _Pairs):
        result: dict[str, Any] = {}
        for key, item in value:
            child = _field_path(path, key)
            if key in result:
                raise _DecodeError(child, "duplicate_key")
            result[key] = _decode(item, child)
        return result
    if isinstance(value, list):
        return [_decode(item, f"{path}[{i}]") for i, item in enumerate(value)]
    if isinstance(value, float) and not math.isfinite(value):
        raise _DecodeError(path, "nonfinite_number")
    return value


class _Validator:
    def __init__(self, contract: dict[str, Any], limits: dict[str, Any]) -> None:
        self.contract = contract
        self.limits = limits
        self.result: dict[str, Any] = {
            "answer": None,
            "fatal": False,
            "schema_valid": False,
            "errors": [],
            "invalid_fields": [],
            "events_valid": True,
            "events": [],
            "normalizations": [],
        }

    def error(self, path: str, code: str) -> None:
        diag = {"path": path, "code": code}
        if diag not in self.result["errors"]:
            self.result["errors"].append(diag)
        root = _root_field(path)
        if root not in self.result["invalid_fields"]:
            self.result["invalid_fields"].append(root)

    def fatal(self, path: str, code: str) -> dict[str, Any]:
        self.error(path, code)
        self.result.update(
            answer=None, fatal=True, schema_valid=False, events_valid=False, events=[], normalizations=[]
        )
        return self.result

    def check_fields(self, obj: Any, expected_fields: tuple[str, ...], path: str) -> bool:
        if not isinstance(obj, dict):
            self.error(path, "invalid_type")
            return False
        for field in expected_fields:
            if field not in obj:
                if (
                    field == "compliance_issues"
                    and self.contract.get("issue_policy") == "penalty_known_reasons"
                    and obj.get("event_type", "action") == "action"
                    and obj.get("evidence_role") in ("positive", "negative", None)
                ):
                    continue
                self.error(f"{path}.{field}", "missing_field")
        for field in obj:
            if field not in expected_fields:
                if self.result["extraction"]["policy"] == "strict":
                    self.error(_field_path(path, field), "unknown_field")
                else:
                    self.result["extraction"].setdefault("ignored_fields", []).append(_field_path(path, field))
        return True

    def check_enum(self, obj: dict[str, Any], key: str, choices: Any, path: str, nullable: bool = False) -> None:
        if key not in obj:
            return
        value = obj[key]
        if nullable and value is None:
            return
        if not isinstance(value, str) or value not in choices:
            self.error(f"{path}.{key}", "invalid_enum")

    def check_text(
        self, obj: dict[str, Any], key: str, path: str, nullable: bool = False, nonempty: bool = False
    ) -> None:
        if key in obj and not (nullable and obj[key] is None):
            if not isinstance(obj[key], str):
                self.error(f"{path}.{key}", "invalid_type")
            elif nonempty and not obj[key]:
                self.error(f"{path}.{key}", "empty_string")

    def check_array(self, obj: dict[str, Any], key: str, path: str, choices: Any = None) -> list[Any] | None:
        if key not in obj:
            return None
        values = obj[key]
        child = f"{path}.{key}"
        if not isinstance(values, list):
            self.error(child, "invalid_type")
            return None
        seen: set[str] = set()
        for i, val in enumerate(values):
            ident = json.dumps(val, sort_keys=True, ensure_ascii=True)
            if ident in seen:
                self.error(child, "duplicate_item")
            seen.add(ident)
            if choices is not None and (not isinstance(val, str) or val not in choices):
                self.error(f"{child}[{i}]", "invalid_enum")
        return values

    def check_evidence(self, obj: dict[str, Any], path: str) -> None:
        self.check_array(obj, "evidence_views", path, self.contract["active_views"])
        self.check_text(obj, "evidence_description", path)

    def check_interval(self, obj: dict[str, Any], path: str, nullable: bool = False) -> dict[str, Any]:
        if nullable and all(k in obj and obj[k] is None for k in _TIME_FIELDS):
            return {}
        normalized: dict[str, Any] = {}
        duration = self.contract["duration_s"]
        eps = self.limits["time_epsilon_s"]
        for key in _TIME_FIELDS:
            if key not in obj:
                continue
            val = obj[key]
            child = f"{path}.{key}"
            if not _is_finite_number(val):
                self.error(child, "invalid_type")
                continue
            bound = 0 if val < 0 else duration if val > duration else val
            if val != bound:
                if abs(val - bound) > eps:
                    self.error(child, "out_of_bounds")
                    continue
                self.result["normalizations"].append({"path": child, "code": "clamp_time", "from": val, "to": bound})
            normalized[key] = bound
        if len(normalized) == 2 and normalized["start_s"] >= normalized["end_s"]:
            for key in _TIME_FIELDS:
                self.error(f"{path}.{key}", "invalid_interval")
        return normalized

    def check_action(self, obj: dict[str, Any], path: str, non_action: bool = False) -> None:
        self.check_enum(obj, "rubric_id", self.contract["rubric_ids"], path, nullable=True)
        self.check_enum(obj, "rule_id", self.contract["rule_ids"], path, nullable=True)
        if non_action:
            for key in ("action_result", "evidence_role", "compliance_assessment"):
                if key in obj and obj[key] is not None:
                    self.error(f"{path}.{key}", "must_be_null")
        else:
            self.check_enum(obj, "action_result", ACTION_RESULTS, path)
            self.check_enum(obj, "evidence_role", EVIDENCE_ROLES, path, nullable=True)
            self.check_enum(obj, "compliance_assessment", ("compliant", "violation", "unknown"), path)
        issues = self.check_array(obj, "compliance_issues", path, COMPLIANCE_ISSUES)
        if non_action and issues:
            self.error(f"{path}.compliance_issues", "must_be_empty")
        for key in ("actual_object", "actual_source", "actual_target"):
            self.check_text(obj, key, path, nullable=True)
        self.check_evidence(obj, path)

    def check_coverage(self, answer: dict[str, Any]) -> None:
        notes = self.check_array(answer, "coverage_notes", "$")
        for i, note in enumerate(notes or []):
            path = f"$.coverage_notes[{i}]"
            if self.check_fields(note, (*_TIME_FIELDS, "reason"), path):
                self.check_interval(note, path)
                self.check_text(note, "reason", path)

    def check_events(self, answer: dict[str, Any], full: bool) -> None:
        records = self.check_array(answer, "events", "$")
        if records is None:
            self.result["events_valid"] = False
            return
        ids: set[str] = set()
        for i, rec in enumerate(records):
            path = f"$.events[{i}]"
            begin = len(self.result["errors"])
            fields = (
                ("event_id", "event_type", *_TIME_FIELDS, *_ACTION_FIELDS)
                if full
                else ("event_type", *_TIME_FIELDS, "rubric_id", *_EVIDENCE_FIELDS, "interpretation")
            )
            if not self.check_fields(rec, fields, path):
                self.result["events_valid"] = False
                self.result["events"].append({"valid_for_matching": False, "invalid_fields": ["$"]})
                continue
            self.check_enum(
                rec, "event_type", ("action", "danger", "stagnation") if full else ("danger", "stagnation"), path
            )
            if full:
                self.check_text(rec, "event_id", path, nonempty=True)
                eid = rec.get("event_id")
                if isinstance(eid, str) and eid:
                    if eid in ids:
                        self.error(f"{path}.event_id", "duplicate_event_id")
                    ids.add(eid)
                self.check_action(rec, path, rec.get("event_type") in ("danger", "stagnation"))
            else:
                self.check_enum(rec, "rubric_id", self.contract["rubric_ids"], path, nullable=True)
                self.check_evidence(rec, path)
                self.check_text(rec, "interpretation", path)
            times = self.check_interval(rec, path)
            invalid: list[str] = []
            for err in self.result["errors"][begin:]:
                local = _root_field(err["path"], path)
                if local not in invalid:
                    invalid.append(local)
            event = copy.deepcopy(rec)
            event.update(times)
            if not full:
                event["event_id"] = f"e{i}"
            event["invalid_fields"] = invalid
            matching_keys = (
                ("start_s", "end_s", "rubric_id", "rule_id", "event_type", "event_id")
                if full
                else ("start_s", "end_s", "rubric_id", "event_type")
            )
            event["valid_for_matching"] = not set(invalid).intersection(matching_keys)
            self.result["events"].append(event)
            if "event_type" in invalid or (full and "event_id" in invalid):
                self.result["events_valid"] = False
        if not self.result["events_valid"]:
            for ev in self.result["events"]:
                ev["valid_for_matching"] = False

    def check_summary(self, answer: dict[str, Any]) -> None:
        entries = self.check_array(answer, "rubric_summary", "$")
        seen: set[str] = set()
        event_ids = {e["event_id"] for e in self.result["events"] if isinstance(e.get("event_id"), str)}
        for i, entry in enumerate(entries or []):
            path = f"$.rubric_summary[{i}]"
            if (
                self.result["extraction"]["policy"] == "compatible"
                and isinstance(entry, dict)
                and "supporting_event_ids" in entry
            ):
                if "event_ids" in entry and entry["event_ids"] != entry["supporting_event_ids"]:
                    self.error(f"{path}.event_ids", "alias_conflict")
                elif "event_ids" not in entry:
                    entry = {**entry, "event_ids": entry["supporting_event_ids"]}
                    self.result["normalizations"].append(
                        {"path": f"{path}.event_ids", "code": "field_alias", "source": f"{path}.supporting_event_ids"}
                    )
            if not self.check_fields(entry, ("rubric_id", "conclusion", "event_ids"), path):
                continue
            self.check_enum(entry, "rubric_id", self.contract["rubric_ids"], path)
            rid = entry.get("rubric_id")
            if isinstance(rid, str):
                if rid in seen:
                    self.error(f"{path}.rubric_id", "duplicate_rubric_id")
                seen.add(rid)
            self.check_enum(entry, "conclusion", ("satisfied", "not_satisfied", "unknown"), path)
            refs = self.check_array(entry, "event_ids", path)
            for j, ref in enumerate(refs or []):
                if not self.result["events_valid"]:
                    self.error(f"{path}.event_ids[{j}]", "invalid_events_reference")
                elif not isinstance(ref, str) or ref not in event_ids:
                    self.error(f"{path}.event_ids[{j}]", "invalid_reference")
        if set(self.contract["rubric_ids"]) - seen:
            self.error("$.rubric_summary", "missing_rubric")

    def validate(self, answer: dict[str, Any]) -> dict[str, Any]:
        self.result["answer"] = answer
        kind = self.contract["kind"]
        if kind in ("full", "event"):
            fields = ("events", "rubric_summary", "coverage_notes") if kind == "full" else (
                "danger", "stagnation", "events", "coverage_notes"
            )
            self.check_fields(answer, fields, "$")
            self.check_events(answer, kind == "full")
            self.check_coverage(answer)
            if kind == "full":
                self.check_summary(answer)
            else:
                for key in ("danger", "stagnation"):
                    self.check_enum(answer, key, ("present", "absent", "unknown"), "$")
        elif kind == "clip":
            self.check_fields(answer, (*_ACTION_FIELDS, *_TIME_FIELDS), "$")
            self.check_action(answer, "$")
            self.check_interval(answer, "$", nullable=True)
        else:
            self.check_fields(answer, ("prerequisite_id", "status", *_EVIDENCE_FIELDS), "$")
            self.check_enum(answer, "prerequisite_id", (self.contract["dependency_id"],), "$")
            self.check_enum(answer, "status", ("satisfied", "unsatisfied", "unknown"), "$")
            self.check_evidence(answer, "$")
        self.result["schema_valid"] = not self.result["errors"]
        return self.result


def parse_prediction(
    raw: str,
    contract: dict[str, Any],
    *,
    extraction_policy: str = "compatible",
) -> dict[str, Any]:
    """Validate one raw model response string against its public output contract."""
    limits = _validate_contract(contract)
    if extraction_policy not in EXTRACTION_POLICIES:
        raise ValueError(f"Unsupported extraction_policy: {extraction_policy!r}")
    validator = _Validator(contract, limits)
    validator.result["extraction"] = {
        "version": EXTRACTION_VERSION,
        "policy": extraction_policy,
        "strategy": None,
        "span_chars": None,
        "wrapper_path": [],
    }
    if not isinstance(raw, str):
        return validator.fatal("$", "invalid_type")
    try:
        size = len(raw.encode("utf-8"))
    except UnicodeEncodeError:
        return validator.fatal("$", "invalid_encoding")
    if size > limits["max_response_bytes"]:
        return validator.fatal("$", "response_too_large")
    try:
        text, extraction = extract_json_text(raw, extraction_policy)
        validator.result["extraction"] = extraction
        answer = _decode(json.loads(text, object_pairs_hook=_Pairs))
        answer = _unwrap(answer, contract["kind"], extraction)
        if not isinstance(answer, dict):
            return validator.fatal("$", "top_not_object")
        if (
            extraction_policy == "compatible"
            and contract["kind"] == "clip"
            and not set((*_ACTION_FIELDS, *_TIME_FIELDS)).intersection(answer)
            and isinstance(answer.get("events"), list)
        ):
            if len(answer["events"]) != 1 or not isinstance(answer["events"][0], dict):
                return validator.fatal("$.events", "ambiguous_clip_events")
            extraction["structure_template"] = "single_event_clip"
            extraction["ignored_fields"] = [_field_path("$", k) for k in answer if k != "events"]
            answer = answer["events"][0]
        if (
            contract["kind"] in ("full", "event")
            and isinstance(answer.get("events"), list)
            and len(answer["events"]) > limits["max_events"]
        ):
            return validator.fatal("$.events", "too_many_events")
        return validator.validate(answer)
    except ExtractionError as exc:
        return validator.fatal("$", exc.code)
    except _DecodeError as exc:
        return validator.fatal(exc.path, exc.code)
    except RecursionError:
        return validator.fatal("$", "nesting_too_deep")
    except (ValueError, OverflowError):
        return validator.fatal("$", "invalid_json")
