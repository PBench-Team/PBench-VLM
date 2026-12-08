# PBench-VLM Evaluation Protocol

This document specifies the dataset splits, input format, structured output schema, and exact metric definitions for **PBench-VLM**, matching Section 4 and Appendices C, E, and F of the PrototypeBench paper.

---

## 1. Visual Input Representation

All primary paper experiments use the **three-view horizontal composite (`abc`)**:

- Camera order (left to right): `wrist`, `left_rear`, `right_rear`
- Per-view native resolution: `640 × 480` at `30 FPS`
- Composite resolution: `1920 × 480` (lossless H.264 MP4 for clips and full videos; PNG for endpoint keyframes; no resizing, cropping, or blank padding)

Subset camera combinations (`bc`, `ab`, `ac`, `b`, `c`) are also supported via `--views` for ablation studies.

---

## 2. Benchmark Splits and Denominators

The `PBench/PBench-VLM` corpus contains **217** annotated execution episodes and **749** verified segments (`689` actions, `22` dangerous events, `38` stagnation events). Removing `2` episodes with unresolved instructions leaves **215 valid source episodes**.

### 2.1 Fixed-Evidence Evaluation (`protocols/splits/fixed_evidence_test.json`)

To guarantee zero leakage between one-shot exemplars and evaluation targets, `75` source episodes linked to exemplar/review chains and `3` development episodes are strictly excluded via lineage and execution-chain closure (`215 - 75 - 3 = 137`).

- **Test set**: **137 source episodes**, **595 questions** (`428` action clips, `128` endpoint prerequisites, `39` anomaly event clips)
- **Valid-reference denominators**:

| Metric / Field | Valid Denominator | Definition |
| :--- | ---: | :--- |
| Action identity (`clip.rubric_id`) | 407 | Excludes 21 vocabulary-mismatch questions (premature tiramisu actions outside Stage-1 rubric vocabulary) |
| Action outcome (`clip.action_result`) | 420 | Excludes 8 questions lacking outcome reference |
| Evidence role (`clip.evidence_role`) | 420 | Excludes 8 questions lacking role reference |
| **Action joint (`clip.joint`)** | **399** | `rubric_id`, `action_result`, and `evidence_role` simultaneously valid and correct (`428 - 21 - 8 = 399`) |
| Violation reasons (`clip.compliance_issues`) | 37 | Full-set coverage (`G ⊆ P`) on penalty clips with annotated compliance issues |
| **Prerequisite (`handoff.status`)** | **128** | `prerequisite_id` valid and `status` exact match (`90` satisfied, `38` unsatisfied) |
| **Dangerous event (`event.danger`)** | **13** | Positive-event recall on annotated dangerous clips |
| **Stagnation event (`event.stagnation`)** | **26** | Positive-event recall on annotated stagnation clips |

Missing responses, schema errors, `unknown` / `null`, or failed requests on valid-reference questions are counted as incorrect and **never shrink denominators**.

### 2.2 Full-Video Event Retrieval (`protocols/splits/full_video_215.json`)

Evaluates unsegmented three-view execution videos across all **215 valid episodes** without human-provided boundaries:

| Metric | Eligible Denominator | Definition |
| :--- | ---: | :--- |
| Action localization recall (`L`) | 283 | Matched action intervals above tIoU threshold $\theta$ with matching `rubric_id` |
| Action joint recall (`J`) | 283 | Matched actions whose `action_result` and `evidence_role` are both correct |
| Dangerous-event recall (`D`) | 22 | Matched annotated dangerous intervals above $\theta$ |
| Stagnation-event recall (`S`) | 38 | Matched annotated stagnation intervals above $\theta$ |
| Individual violation-reason recall (`R`) | 16 | Recovered individual compliance reasons on matched penalty actions |

---

## 3. Structured Output Schema

Every model returns a single JSON object validated by `pbench_vlm.parsing.parse_prediction` (`json-envelope-v2`):

- **Action clip (`clip`)**: `rubric_id`, `rule_id`, `action_result` (`completed` / `attempted_not_completed` / `unobservable`), `evidence_role` (`positive` / `negative` / `penalty` / `null`), `compliance_issues`, `compliance_assessment`, `actual_object`, `actual_source`, `actual_target`, `evidence_views`, `evidence_description`, `start_s`, `end_s`.
- **Prerequisite (`handoff`)**: `prerequisite_id`, `status` (`satisfied` / `unsatisfied` / `unknown`), `evidence_views`, `evidence_description`.
- **Event clip (`event`)**: `danger`, `stagnation` (`present` / `absent` / `unknown`), `events`, `coverage_notes`.
- **Full video (`full`)**: `events` (list of `action` / `danger` / `stagnation` records with `event_id`, `start_s`, `end_s`, and action attributes), `rubric_summary`, `coverage_notes`.

---

## 4. Optimal One-to-One Temporal Matching

For half-open intervals $P = [s_1, e_1)$ and $G = [s_2, e_2)$:

$$\operatorname{tIoU}(P, G) = \frac{|P \cap G|}{|P \cup G|}$$

At thresholds $\theta \in \{0.3, 0.5, 0.7\}$ (primary threshold $\theta = 0.5$):
1. Candidate pairs require matching episode, event type, and (for actions) matching `rubric_id` or `rule_id`, with $\operatorname{tIoU}(P, G) \ge \theta$.
2. Exact rational (`fractions.Fraction`) min-cost max-flow solves deterministic one-to-one matching, maximizing **(1) match cardinality**, **(2) total tIoU**, and **(3) lexicographically smallest sorted `(reference_id, prediction_id)` tie-breaker**.
3. Action outcome, evidence role, and violation reasons are checked **after** temporal matching.
