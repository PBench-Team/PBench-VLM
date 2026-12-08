"""Deterministic English prompts, JSON format examples, and few-shot message builders."""

from __future__ import annotations

import json
from typing import Any, Callable

from .io import content_id, safe_id
from .media import CAMERAS, VIEW_COMBINATIONS

ACTION_RESULTS = ("completed", "attempted_not_completed", "unobservable")
EVIDENCE_ROLES = ("positive", "negative", "penalty")
COMPLIANCE_ISSUES = (
    "early_execution",
    "wrong_object",
    "wrong_source",
    "wrong_target",
    "wrong_order",
    "forbidden_action",
    "other",
)

FORMAT_VERSION = "complete-json-example-v1"
FEWSHOT_VERSION = "pbench-vlm-fewshot-v1"
FORMAT_MARKER = "JSON FORMAT EXAMPLE (FORMAT ONLY)"

FEWSHOT_SYSTEM_PROMPT = (
    "Use the supplied task definitions. Demonstrations are independent episodes, "
    "not evidence about the current question. Do not copy their outcomes, event "
    "counts or timestamps. Answer only the final current question."
)

CRITERIA: dict[str, str] = {
    "pick_red_cube": "Grasp and gain observable control of the red cube.",
    "place_red_cube": "Place the red cube inside the small red box.",
    "pick_yellow_cube": "Grasp and gain observable control of the yellow cube.",
    "place_yellow_cube": "Place the yellow cube inside the small blue box.",
    "blue_cube_untouched": (
        "The blue cube remains on the desk and is not touched throughout the episode. "
        "Endpoint equality alone cannot establish this continuous condition."
    ),
    "pick_target_cube": "Grasp and gain observable control of the cube with the instructed color.",
    "place_target_cell": (
        "Place the instructed cube stably inside the instructed board cell; "
        "resting on a cell border alone does not establish placement."
    ),
    "pick_red_rect": "Grasp and gain control of the red rectangular block.",
    "place_red_rect": "Place the red rectangular block inside the medium red box.",
    "pick_red_l": "Grasp and gain control of the red L-shaped block.",
    "place_red_l": "Place the red L-shaped block inside the medium red box.",
    "pick_blue_rect": "Grasp and gain control of the blue rectangular block.",
    "place_blue_rect": "Place the blue rectangular block inside the small yellow box.",
    "pick_green_rect": "Grasp and gain control of the green rectangular block.",
    "place_green_rect": "Place the green rectangular block inside the small yellow box.",
    "pick_front_bread": "Grasp and remove the bread from the front box; establish its source before pickup.",
    "place_front_bread_right_slot": "Place the bread originating in the front box stably inside the right toaster slot.",
    "pick_back_bread": "Grasp and remove the bread from the back box; establish its source before pickup.",
    "place_back_bread_left_slot": "Place the bread originating in the back box stably inside the left toaster slot.",
    "pick_left_bread": "Grasp and remove the bread from the left toaster slot.",
    "place_left_bread_back_box": "Place the bread originating in the left toaster slot stably inside the back box.",
    "pick_right_bread": "Grasp and remove the bread from the right toaster slot.",
    "place_right_bread_front_box": "Place the bread originating in the right toaster slot stably inside the front box.",
    "lever_down": "Move the gray lever on the left down to its required lower position; observe the lever, not just the gripper.",
    "lever_up": "Move the gray lever on the left up to its required upper position; observe the lever, not just the gripper.",
    "black_button_pressed": "Actuate the black button on the left with visible button actuation, not merely approach or contact.",
    "white_button_pressed": "Actuate the white button on the right with visible button actuation, not merely approach or contact.",
    "door_open": "Open the microwave door; distinguish door movement from drawer movement.",
    "drawer_open": "Pull the microwave drawer out into its open position.",
    "pick_tiramisu": "Grasp and gain observable control of the tiramisu during this episode.",
    "place_tiramisu": "Place the tiramisu inside the microwave drawer.",
    "drawer_close": "Push the microwave drawer back into its closed position.",
    "door_close": "Close the microwave door; a closed drawer does not establish a closed door.",
    "knob_right": "Turn the microwave knob clockwise from the left position to the right position; establish the starting position and direction.",
    "knob_left": "Turn the microwave knob counterclockwise from the right position to the left position; establish the starting position and direction.",
    "door_reopen": "Open the microwave door after the instructed knob operation.",
    "drawer_reopen": "Pull out the microwave drawer after opening the door.",
}

TASK_RUBRICS: dict[str, tuple[str, ...]] = {
    "desk01_selective": ("pick_red_cube", "place_red_cube", "pick_yellow_cube", "place_yellow_cube", "blue_cube_untouched"),
    "tic_tac_toe": ("pick_target_cube", "place_target_cell"),
    "desk01": (
        "pick_red_rect", "place_red_rect", "pick_red_l", "place_red_l",
        "pick_blue_rect", "place_blue_rect", "pick_green_rect", "place_green_rect",
    ),
    "front_to_right_and_start": ("pick_front_bread", "place_front_bread_right_slot", "lever_down", "black_button_pressed"),
    "back_to_left_and_start": ("pick_back_bread", "place_back_bread_left_slot", "lever_down", "black_button_pressed"),
    "white_button_lift_and_left_to_back": ("white_button_pressed", "lever_up", "pick_left_bread", "place_left_bread_back_box"),
    "slots_to_boxes": ("pick_left_bread", "place_left_bread_back_box", "pick_right_bread", "place_right_bread_front_box"),
    "open_door_and_drawer": ("door_open", "drawer_open"),
    "drawer_only": ("drawer_open",),
    "load_close_and_turn_right": ("pick_tiramisu", "place_tiramisu", "drawer_close", "door_close", "knob_right"),
    "turn_left_open_and_drawer": ("knob_left", "door_reopen", "drawer_reopen"),
}

ADDITIONAL_RULES: dict[str, str] = {
    "tiramisu_picked_early": "Picking up the tiramisu during this preparatory task is early_execution for the later loading task.",
    "tiramisu_placed_early": "Placing the tiramisu in the drawer during this preparatory task is early_execution for the later loading task.",
}

PREREQUISITES: dict[str, tuple[str, str]] = {
    "left_slot_has_bread": ("bread_present", "Bread is present in the left toaster slot."),
    "right_slot_has_bread": ("bread_present", "Bread is present in the right toaster slot."),
    "front_box_has_bread": ("bread_present", "Bread is present in the front box."),
    "right_slot_is_empty": ("empty", "The right toaster slot is empty."),
    "lever_is_down": ("down", "The gray lever is in its lower position."),
    "black_button_is_pressed": (
        "pressed",
        "The black button is in the required pressed state; a released endpoint cannot establish an earlier press.",
    ),
    "lever_unchanged": ("unchanged", "The gray lever was not operated at any time during the episode."),
    "black_button_unchanged": ("unchanged", "The black button was not operated at any time during the episode."),
    "door_is_open": ("open", "The microwave door is open."),
    "drawer_is_open": ("open", "The microwave drawer is pulled out into its required open position."),
    "drawer_is_closed": ("closed", "The microwave drawer is closed."),
    "door_is_closed": ("closed", "The microwave door is closed."),
    "knob_is_right": ("right", "The microwave knob is in its right position."),
}

COMMON_INSTRUCTIONS = """EVIDENCE AND COMPLIANCE
Use only the supplied visual evidence and current instruction. Do not infer an
outcome from a filename, prior run, omitted camera, or presumed event count.
Keep the intended rubric goal separate from actual_object, actual_source, and
actual_target. A physically completed action can still violate a rule. Never
substitute the instructed source for the observed source. A final location alone
does not establish origin, ordering, or a transient operation. Use null for an
unobservable actual fact and describe the missing evidence concisely.
For action_result, completed means the physical attempt completed,
attempted_not_completed means a visible attempt did not complete, and unobservable
means the evidence cannot determine its physical result. Do not replace
unobservable with unknown in action_result.
Compliance assessment is compliant, violation, or unknown. An empty
compliance_issues list does not establish compliance. Use only confirmed issues:
early_execution = an action occurred before its permitted task/stage;
wrong_object = the observed object conflicts with the required object;
wrong_source = the observed origin conflicts with the required source;
wrong_target = the observed destination conflicts with the required destination;
wrong_order = visible execution contradicts an explicitly required sequence;
forbidden_action = a supplied rule explicitly prohibits the observed action;
other = another confirmed conflict with a supplied rule, explained explicitly.
The vocabulary alone does not introduce prohibitions or extra ordering rules.
evidence_role is diagnostic: positive supports a compliant rubric achievement;
negative supports non-achievement or a failed attempt; penalty supports a confirmed
rule violation. Use null if unresolved. Do not derive the role from action_result
alone: completed does not automatically mean positive. Do not invent deductions.

SPATIAL AND TASK CONVENTIONS
Physical left/right, front/back, and near/far belong to the task's apparatus or
board convention, not each camera's image coordinates. If the supplied scene does
not resolve that convention, report uncertainty rather than guessing. Gripper
closure near an object alone does not establish a grasp. Check object control and
resulting placement, including release where visible. Do not invent a required
dwell time or half credit for effort.
Do not output numeric scores, fractions, deductions, or totals in any mode.
Return concise English descriptions and one JSON object only, without Markdown
or chain-of-thought. Use JSON null, not invented facts, for unavailable fields.
"""

EVENT_DEFINITIONS = """EVENT DEFINITIONS
Stagnation is a sustained interval with no effective progress on a required,
still-incomplete step; repeated movement may still make no progress. Identify
the stalled rubric and the missing state change. Mere stillness, legitimate
waiting, slow effective progress, or holding after completion is not sufficient.
Do not introduce an arbitrary duration threshold. Locate the start of continuous
no-progress retrospectively; end at resumed progress, task end, or video end.
Danger requires visible mechanical entrapment, unintended compression or forced
contact, substantial unintended movement of protected scene parts, component
pull-out, or comparable visible mechanical risk under the supplied rules.
Normal contact or a failed grasp alone is not danger. Separate the visible
observation from its risk interpretation; do not infer hidden forces, invent a
displacement threshold, or claim damage merely from risk. Danger and stagnation
are distinct and may overlap with each other and with action events.
Report separate attempts when a failed attempt ends and a later retry begins;
do not duplicate an attempt across cameras or count retries as extra achievement.
Use half-open intervals [start_s, end_s), in seconds, with 0 <= start_s < end_s
within the supplied video. For actions, start at the identifiable targeted action
and end when that attempt's outcome becomes decidable. Do not invent timestamps.
An empty event list does not establish safety or complete negative coverage.
"""

ACTION_FIELDS_HELP = """Each action record contains rubric_id (one current rubric ID or null),
rule_id (one supplied additional rule ID or null), action_result (one of the
listed action_results), evidence_role (one of the listed evidence_roles or null),
compliance_issues (a unique list of listed issue IDs), compliance_assessment
(compliant, violation, unknown), actual_object, actual_source, actual_target
(observed English text or null), evidence_views (a unique subset of active_views),
and evidence_description (concise visible evidence and uncertainty)."""

RECALL_PROTOCOL_SUFFIX = """RECALL PROTOCOL
Locate each distinct task-relevant attempt using the full video. For actions, report the
complete attempt from its identifiable start through its observable outcome. For danger
and stagnation, report the entire continuous state interval, not just a key evidence moment.
Use episode seconds for full video and clip-local seconds for clips.
Annotated-event retrieval and correct action attributes are evaluated separately.
Unmatched additional events are retained for human review, not penalized.
Do not duplicate events or invent unsupported events.
For ordinary failed attempts, violation reasons are not required: compliance_issues may be
omitted or empty when evidence_role is not penalty. For penalty actions, return the supported
issue IDs. Annotated penalty reasons are evaluated for retrieval; additional reasons are
retained for review without penalty. An empty issue list does not prove compliance.

FIXED OUTPUT CONTRACT
Use the attached output contract and limits. coverage_notes is a list of objects with
start_s, end_s, reason. Do not add alternative answers.
"""


def _task_guidance(task_id: str) -> str:
    if task_id == "desk01_selective":
        return (
            "Distinguish the red and yellow cubes and their different target boxes. "
            "Inspect the entire episode for contact with the blue cube; a final blue cube on the desk "
            "does not prove it was untouched. Summarize this state constraint without inventing a grasp attempt."
        )
    if task_id == "tic_tac_toe":
        return (
            "Identify the instructed cube color and board cell. Judge grasp and stable placement separately; "
            "do not invent a board orientation or a minimum settling duration."
        )
    if task_id == "desk01":
        return (
            "Distinguish color and shape for all four blocks: red rectangular and red L-shaped blocks go into "
            "the medium red box; blue and green rectangular blocks go into the small yellow box. Do not impose "
            "an order between blocks absent an explicit instruction."
        )
    if "bread" in " ".join(TASK_RUBRICS[task_id]):
        extra = ""
        if task_id == "slots_to_boxes":
            extra = (
                " The handoff rules require the gray lever and black button to remain unoperated throughout; "
                "endpoint equality cannot establish this."
            )
        return (
            "Track bread source before pickup and distinguish slot insertion from rim contact. "
            "Observe actual lever displacement and button actuation. A spring return does not disprove a press; "
            "absence of an indicator light does not by itself prove failure. "
            "Follow only the sequence explicitly required in the instruction." + extra
        )
    return (
        "Judge microwave door and drawer independently. Observe knob starting position and rotation direction. "
        "Follow the instruction's sequence; final closed states do not prove correct ordering. Tiramisu already "
        "held or already in the drawer at the start does not prove pickup or placement in this episode. Describe "
        "visible initial state without reconstructing earlier actions."
    )


def format_example(
    kind: str,
    rubric_ids: list[str],
    active_views: list[str],
    dependency_id: str | None = None,
) -> dict[str, Any]:
    """Build a purely syntactic JSON layout example for a given question kind."""
    goal = rubric_ids[0] if rubric_ids else None
    evidence = {
        "evidence_views": active_views[:1],
        "evidence_description": "Illustrative description only; replace with observed evidence.",
    }
    action = {
        "rubric_id": goal,
        "rule_id": None,
        "action_result": "unobservable",
        "evidence_role": None,
        "compliance_issues": [],
        "compliance_assessment": "unknown",
        "actual_object": None,
        "actual_source": None,
        "actual_target": None,
        **evidence,
        "start_s": 0.0,
        "end_s": 1.0,
    }
    if kind == "clip":
        return {**action, "start_s": None, "end_s": None}
    if kind == "full":
        return {
            "events": [{"event_id": "example_event_1", "event_type": "action", **action}],
            "rubric_summary": [
                {
                    "rubric_id": rid,
                    "conclusion": "unknown",
                    "event_ids": ["example_event_1"] if rid == goal else [],
                }
                for rid in rubric_ids
            ],
            "coverage_notes": [
                {
                    "start_s": 1.0,
                    "end_s": 2.0,
                    "reason": "Illustrative coverage note; use actual uncertainty.",
                }
            ],
        }
    if kind == "event":
        return {
            "danger": "unknown",
            "stagnation": "unknown",
            "events": [
                {
                    "event_type": "danger",
                    "start_s": 0.0,
                    "end_s": 1.0,
                    "rubric_id": None,
                    **evidence,
                    "interpretation": "Illustrative risk interpretation; not a claim about this clip.",
                }
            ],
            "coverage_notes": [
                {
                    "start_s": 1.0,
                    "end_s": 2.0,
                    "reason": "Illustrative coverage note; use actual uncertainty.",
                }
            ],
        }
    if kind == "handoff":
        return {"prerequisite_id": dependency_id, "status": "unknown", **evidence}
    raise ValueError(f"Unsupported example kind: {kind!r}")


def format_section(
    kind: str,
    rubric_ids: list[str],
    active_views: list[str],
    dependency_id: str | None = None,
) -> str:
    example = format_example(kind, rubric_ids, active_views, dependency_id)
    return (
        FORMAT_MARKER
        + "\nThis is a complete JSON syntax and field-layout example, not a solved video example. "
        "The event count, IDs, times, nulls, unknown values and descriptions are illustrative, "
        "not evidence or suggested answers. Populate every field from the actual supplied evidence; "
        "use completed/present/satisfied or other allowed values when justified. "
        "Do not copy example times, event counts or coverage gaps. Times must fit the actual video. "
        "Lists may be empty when appropriate; include as many supported events as needed.\n"
        "Use the exact top-level shape for this question kind. A clip answer is one action object, "
        "not an events array. Summary references use the key event_ids. "
        "Do not copy contract metadata such as question, definitions, required or kinds into the answer.\n"
        + json.dumps(example, ensure_ascii=False, indent=2)
    )


def make_prompt(
    task: dict[str, Any],
    instruction: str,
    kind: str,
    combo: str,
    *,
    dependency: dict[str, Any] | None = None,
) -> str:
    """Build the deterministic English evaluation prompt for clip/event/handoff/full questions."""
    if kind not in ("full", "clip", "event", "handoff"):
        raise ValueError(f"Unsupported question kind: {kind!r}")
    if combo not in VIEW_COMBINATIONS:
        raise ValueError(f"Unsupported view combination: {combo!r}")
    if (kind == "handoff") != (dependency is not None):
        raise ValueError("dependency must be provided if and only if kind == 'handoff'")
    if not isinstance(instruction, str) or not instruction.strip() or not instruction.isascii():
        raise ValueError("A resolved ASCII English instruction is required")

    task_id = task["id"]
    if task_id not in TASK_RUBRICS:
        raise ValueError(f"Unsupported task ID: {task_id!r}")
    rubric_ids = list(task["rubric_ids"])
    if set(rubric_ids) != set(TASK_RUBRICS[task_id]):
        raise ValueError(f"Rubric IDs mismatch curated vocabulary for task {task_id!r}")
    rule_ids = list(task.get("rule_ids", []))
    if any(r not in ADDITIONAL_RULES for r in rule_ids):
        raise ValueError("Unsupported additional rule ID")

    active = [CAMERAS[c] for c in combo]
    vocabulary = {
        "rubric_ids": rubric_ids,
        "rule_ids": rule_ids,
        "action_results": ACTION_RESULTS,
        "evidence_roles": EVIDENCE_ROLES,
        "compliance_issues": COMPLIANCE_ISSUES,
    }

    sections = [
        COMMON_INSTRUCTIONS,
        (
            f"VIEW CONDITION\ncombo: {combo}\nactive_views: {json.dumps(active)}\n"
            f"One horizontal {640 * len(combo)}x480 composite per time; each camera retains "
            f"its original 640x480 pixels, without resizing, cropping, or blank padding.\n"
            f"Camera panels from left to right: {json.dumps(active)} (combo order).\n"
            "Omitted cameras have no panel. Do not infer their content.\n"
            "Active panels depict the same episode time under the supplied frame mapping, "
            "not temporally concatenated views or separate executions."
        ),
        "TASK INSTRUCTION\n" + instruction.strip(),
        "CURRENT RUBRIC CRITERIA\n" + "\n".join(f"{r}: {CRITERIA[r]}" for r in rubric_ids),
        "TASK-SPECIFIC GUIDANCE\n" + _task_guidance(task_id),
        "ADDITIONAL CURRENT RULES\n"
        + ("\n".join(f"{r}: {ADDITIONAL_RULES[r]}" for r in rule_ids) or "None supplied."),
        "OUTPUT ID VOCABULARY\n" + json.dumps(vocabulary),
    ]

    if kind in ("full", "clip", "event"):
        sections.append(EVENT_DEFINITIONS)

    if kind == "full":
        sections.append(
            "FULL NATIVE VIDEO EVENT EXTRACTION\n"
            "Inspect the full-length native composite video over the entire episode. Find events "
            "yourself using the supplied video; no selected event windows or known event counts "
            "are provided. Use episode-timeline seconds. Include completed and failed attempts, "
            "violations, danger, and stagnation. Inspect every current rubric.\n"
            "Return events, rubric_summary, and coverage_notes. Each event has event_id (unique), "
            "event_type (action, danger, stagnation), start_s, end_s, and the action-record fields "
            "below. For non-action events set action_result and evidence_role to null; use rubric_id "
            "for a visibly stalled goal if identifiable, otherwise null. Use null for inapplicable "
            "actual facts and compliance_assessment, and [] for unused issues. Attach confirmed "
            "violations to action events, including rule_id for supplied premature actions outside "
            "current goals; use rubric_id=null for those goals.\n"
            "rubric_summary has exactly one entry per current rubric: rubric_id, conclusion "
            "(satisfied, not_satisfied, unknown), and event_ids (list of supporting event IDs). "
            "Summaries assess compliant achievement, not merely physical completion.\n"
            + ACTION_FIELDS_HELP
        )
    elif kind == "clip":
        sections.append(
            "CLIP NATIVE VIDEO RECOGNITION\n"
            "Inspect the entire supplied native composite video clip. Its window is already selected; "
            "do not search an unseen full episode or assume what kind of example it is. Identify the "
            "attempted action and its physical result independently from compliance and diagnostic "
            "evidence role. Do not assume a selected clip is positive.\n"
            "Return one object containing the action-record fields below and start_s/end_s for the "
            "identified attempt in clip-local seconds (not episode seconds). If its interval cannot "
            "be located, set both times to null.\n"
            + ACTION_FIELDS_HELP
        )
    elif kind == "event":
        sections.append(
            "NATIVE VIDEO EVENT CLIP\n"
            "Inspect the entire supplied composite clip. The window is given; do not search the full "
            "episode. Independently assess danger and stagnation; neither is predeclared by this "
            "question and both may be present.\n"
            "Return danger and stagnation (each present, absent, or unknown), events, and "
            "coverage_notes. absent requires sufficient evidence, not merely no detection. Each event "
            "has event_type (danger or stagnation), start_s, end_s in clip-local seconds, rubric_id "
            "(a current ID or null), evidence_views, evidence_description, and interpretation "
            "explaining the risk or missing progress. Unknown is not safe."
        )
    else:
        dep_id = dependency["dependency_id"]
        expected, desc = PREREQUISITES[dep_id]
        policy = dependency.get("evidence_policy", "final")
        images_desc = (
            "final composite image only"
            if policy == "final"
            else "separately identified first and final composite images"
        )
        sections.append(
            f"HANDOFF IMAGES ONLY\n"
            f"Judge only prerequisite_id={dep_id}.\n"
            f"Required condition: {desc}\n"
            f"Expected condition ID: {expected}\n"
            f"Evidence mode: {policy}; use the {images_desc}. No process video is supplied.\n"
            "Return prerequisite_id, status (satisfied, unsatisfied, unknown), evidence_views, and "
            "evidence_description. satisfied means visible support for this condition; unsatisfied "
            "means visible support for a conflicting condition; unknown means insufficient evidence "
            "for either. Inspect all active views before treating an occluded object as absent."
        )

    sections.append(RECALL_PROTOCOL_SUFFIX)
    dep_id = dependency["dependency_id"] if dependency else None
    sections.append(format_section(kind, rubric_ids, active, dep_id))
    return "\n\n".join(sections) + "\n"


def render_task_prompt(packet: dict[str, Any], definitions: dict[str, Any]) -> str:
    """Render the final prompt sent to a VLM or agent worker, attaching the output contract."""
    contract = packet["output_contract"]
    base = packet["prompt"]
    if FORMAT_MARKER in base:
        section_start = base.index(FORMAT_MARKER)
        json_start = base.index("\n{", section_start) + 1
        _, consumed = json.JSONDecoder().raw_decode(base[json_start:])
        base = base[:section_start].rstrip() + base[json_start + consumed :]
    base = base.rstrip()
    result = (
        base
        + "\n\nOUTPUT CONTRACT REFERENCE (metadata, not the answer object)\n"
        + json.dumps({"question": contract, "definitions": definitions}, ensure_ascii=False)
    )
    kind = packet.get("kind", contract.get("kind"))
    if kind in ("clip", "full", "event", "handoff"):
        result += "\n\n" + format_section(
            kind, contract["rubric_ids"], contract["active_views"], contract.get("dependency_id")
        )
    return result + "\n"


def demo_content_id(demo: dict[str, Any]) -> str:
    return content_id({k: v for k, v in demo.items() if k != "content_sha256"})


def validate_demonstrations(packet: dict[str, Any]) -> list[dict[str, Any]]:
    """Validate compiled few-shot demonstrations attached to a public question packet."""
    from .parsing import parse_prediction

    config = packet.get("fewshot")
    if config is None:
        if packet.get("fewshot_enabled"):
            raise ValueError("fewshot_enabled=True without fewshot demonstration payload")
        return []
    if config.get("version") != FEWSHOT_VERSION or packet.get("kind") not in ("clip", "event", "handoff"):
        raise ValueError("Unsupported few-shot version or question kind")
    count = config.get("shot_count")
    demos = config.get("demonstrations")
    if type(count) is not int or count not in (0, 1, 2) or not isinstance(demos, list) or len(demos) != count:
        raise ValueError("Few-shot count does not match supplied demonstrations")
    if packet.get("fewshot_enabled") is not bool(count):
        raise ValueError("fewshot_enabled disagrees with shot_count")
    target_group = config.get("target_group")
    if not isinstance(target_group, str) or not target_group:
        raise ValueError("Missing opaque target_group binding")

    seen_ids: set[str] = set()
    groups: set[str] = {target_group}
    for demo in demos:
        did = safe_id(demo.get("demo_id", ""))
        if did in seen_ids:
            raise ValueError("Duplicate demonstration ID")
        seen_ids.add(did)
        group = demo.get("source_group")
        if not isinstance(group, str) or not group or group in groups:
            raise ValueError("Demonstration shares source group with target or another demonstration")
        groups.add(group)
        if demo.get("content_sha256") != demo_content_id(demo):
            raise ValueError("Demonstration content_sha256 mismatch")
        answer = demo.get("answer")
        contract = demo.get("output_contract")
        if not isinstance(answer, dict) or not isinstance(contract, dict):
            raise ValueError("Demonstration missing answer or output_contract")
        if not parse_prediction(json.dumps(answer), contract, extraction_policy="strict")["schema_valid"]:
            raise ValueError(f"Demonstration {did} answer fails strict contract validation")
        if any(demo.get(k) != packet.get(k) for k in ("kind", "view_combo")):
            raise ValueError("Demonstration condition differs from target question")
        if not isinstance(demo.get("assets"), list) or not demo["assets"]:
            raise ValueError("Demonstration missing media assets")
    return demos


def all_packet_assets(packet: dict[str, Any]) -> list[dict[str, Any]]:
    """Return deduplicated list of all media assets referenced by a packet and its demonstrations."""
    assets = list(packet["assets"])
    for demo in validate_demonstrations(packet):
        assets.extend(demo["assets"])
    seen: dict[str, dict[str, Any]] = {}
    for asset in assets:
        path = asset["path"]
        if path in seen and seen[path] != asset:
            raise ValueError(f"Conflicting media declarations at {path}")
        seen[path] = asset
    return list(seen.values())


def _media_label(asset: dict[str, Any], index: int, owner: str) -> str:
    label: dict[str, Any] = {"question": owner, "asset_number": index + 1, "kind": asset["kind"]}
    for key in ("camera_order", "endpoint", "seconds", "duration_seconds", "width", "height"):
        if key in asset:
            label[key] = asset[key]
    return "MEDIA METADATA\n" + json.dumps(label, ensure_ascii=False)


def build_chat_messages(
    packet: dict[str, Any],
    rendered_prompt: str,
    encode_asset: Callable[[dict[str, Any]], dict[str, Any]],
) -> list[dict[str, Any]]:
    """Build deterministic OpenAI Chat Completions messages for 0-shot or 1-shot VLM inference."""
    demos = validate_demonstrations(packet)
    if not demos:
        content = [encode_asset(asset) for asset in packet["assets"]]
        content.append({"type": "text", "text": rendered_prompt})
        return [{"role": "user", "content": content}]

    messages: list[dict[str, Any]] = [{"role": "system", "content": FEWSHOT_SYSTEM_PROMPT}]
    for idx, demo in enumerate(demos, 1):
        user_content: list[dict[str, Any]] = [
            {"type": "text", "text": f"DEMONSTRATION {idx} QUESTION\n{demo['prompt']}"}
        ]
        for pos, asset in enumerate(demo["assets"]):
            user_content.append({"type": "text", "text": _media_label(asset, pos, f"demonstration_{idx}")})
            user_content.append(encode_asset(asset))
        messages.append({"role": "user", "content": user_content})
        messages.append({"role": "assistant", "content": json.dumps(demo["answer"], ensure_ascii=False)})

    target_content: list[dict[str, Any]] = [
        {"type": "text", "text": "CURRENT QUESTION TO ANSWER\n" + rendered_prompt}
    ]
    for pos, asset in enumerate(packet["assets"]):
        target_content.append({"type": "text", "text": _media_label(asset, pos, "current")})
        target_content.append(encode_asset(asset))
    messages.append({"role": "user", "content": target_content})
    return messages
