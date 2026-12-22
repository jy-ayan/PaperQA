"""Offline ablation and error attribution for the Task 8 deliverable.

The analyzer consumes the per-question JSON emitted by ``paperqa.eval``. It
does not call an LLM, and it validates that every condition was run against
the same test set before computing paired changes.
"""

from __future__ import annotations

import csv
import json
import math
import re
import xml.sax.saxutils
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


METRIC_FIELDS = (
    "recall_hit_k",
    "answer_accuracy",
    "partial_rate",
    "wrong_rate",
    "citation_valid_rate",
    "citation_support_rate",
    "inference_grounded_rate",
)

VERDICT_SCORE = {"wrong": 0, "partial": 1, "correct": 2}
PAGE_MARKER_RE = re.compile(r"第?\s*(\d+)\s*页")
CHUNK_MARKER_RE = re.compile(r"片段\s*(\d+)")


@dataclass(frozen=True)
class Condition:
    name: str
    path: Path
    testset: str
    records: dict[str, dict[str, Any]]
    metrics: dict[str, float | None]
    ranking_pages: dict[str, dict[int, int] | None] | None = None


def _mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _effective_citation_valid(
    citation: dict[str, Any], ranking_pages: dict[int, int] | None
) -> bool | None:
    if ranking_pages is None:
        recorded = citation.get("valid")
        return recorded if isinstance(recorded, bool) else None

    raw = str(citation.get("raw", ""))
    pages = [int(value) for value in PAGE_MARKER_RE.findall(raw)]
    chunks = [int(value) for value in CHUNK_MARKER_RE.findall(raw)]
    chunk_id = citation.get("chunk_id")
    if chunk_id is not None:
        if chunk_id not in ranking_pages:
            return False
        retrieved_page = ranking_pages[chunk_id]
        if pages and chunks and chunk_id in chunks:
            index = chunks.index(chunk_id)
            if len(pages) == len(chunks):
                return retrieved_page == pages[index]
            if len(pages) == 1:
                return retrieved_page == pages[0]
            if index < len(pages):
                return retrieved_page == pages[index]
        page = citation.get("page")
        if page is not None:
            return retrieved_page == page
        return not pages or retrieved_page in pages

    page = citation.get("page")
    cited_pages = pages or ([page] if page is not None else [])
    return any(cited_page in ranking_pages.values() for cited_page in cited_pages)


def _record_citation_rates(
    record: dict[str, Any], ranking_pages: dict[int, int] | None = None
) -> tuple[float | None, float | None]:
    citations = record.get("citations") or []
    if not isinstance(citations, list):
        raise ValueError(f"{record.get('qid', '<unknown>')}: citations must be a list")
    if not citations:
        return None, None

    for citation in citations:
        if not isinstance(citation, dict):
            raise ValueError(f"{record.get('qid', '<unknown>')}: citation entry must be an object")

    valid_rate = sum(_effective_citation_valid(citation, ranking_pages) for citation in citations) / len(citations)
    judged = [citation for citation in citations if citation.get("supported") is not None]
    support_rate = (
        sum(citation.get("supported") is True for citation in judged) / len(judged)
        if judged
        else None
    )
    return valid_rate, support_rate


def _metrics(
    records: dict[str, dict[str, Any]],
    rankings: dict[str, dict[int, int] | None] | None = None,
) -> dict[str, float | None]:
    rows = list(records.values())
    total = len(rows)
    applicable_recall = [row["recall_hit"] for row in rows if row.get("recall_hit") is not None]
    valid_rates: list[float] = []
    support_rates: list[float] = []
    inference_rates: list[float] = []

    for qid, row in records.items():
        valid_rate, support_rate = _record_citation_rates(row, (rankings or {}).get(qid))
        if valid_rate is not None:
            valid_rates.append(valid_rate)
        if support_rate is not None:
            support_rates.append(support_rate)
        inference_total = row.get("inference_total", 0) or 0
        if inference_total:
            inference_rates.append((row.get("inference_grounded", 0) or 0) / inference_total)

    denominator = total or 1
    return {
        "recall_hit_k": (
            sum(value is True for value in applicable_recall) / len(applicable_recall)
            if applicable_recall
            else None
        ),
        "answer_accuracy": sum(row.get("verdict") == "correct" for row in rows) / denominator,
        "partial_rate": sum(row.get("verdict") == "partial" for row in rows) / denominator,
        "wrong_rate": sum(row.get("verdict") == "wrong" for row in rows) / denominator,
        "citation_valid_rate": _mean(valid_rates),
        "citation_support_rate": _mean(support_rates),
        "inference_grounded_rate": _mean(inference_rates),
    }


def load_condition(
    name: str, path: str | Path, ranking_path: str | Path | None = None
) -> Condition:
    """Load and validate one raw evaluation result JSON file."""
    source = Path(path)
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"cannot read evaluation result {source}: {exc}") from exc

    if not isinstance(payload, dict) or not isinstance(payload.get("results"), list):
        raise ValueError(f"{source}: expected an object with a results array")
    summary = payload.get("summary") or {}
    testset = summary.get("testset")
    if not isinstance(testset, str) or not testset:
        raise ValueError(f"{source}: summary.testset is required")

    records: dict[str, dict[str, Any]] = {}
    for index, row in enumerate(payload["results"]):
        if not isinstance(row, dict):
            raise ValueError(f"{source}: results[{index}] must be an object")
        qid = row.get("qid")
        if not isinstance(qid, str) or not qid:
            raise ValueError(f"{source}: results[{index}].qid must be a non-empty string")
        if qid in records:
            raise ValueError(f"{source}: duplicate qid {qid!r}")
        _record_citation_rates(row)
        records[qid] = row

    if not records:
        raise ValueError(f"{source}: results array is empty")
    if summary.get("total") is not None and summary["total"] != len(records):
        raise ValueError(
            f"{source}: summary.total={summary['total']} but found {len(records)} result rows"
        )
    ranking_pages: dict[str, dict[int, int] | None] | None = None
    if ranking_path is not None:
        ranking_source = Path(ranking_path)
        try:
            ranking_lines = ranking_source.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise ValueError(f"cannot read ranking log {ranking_source}: {exc}") from exc
        ranking_pages = {}
        for index, line in enumerate(ranking_lines, 1):
            if not line.strip():
                continue
            try:
                item = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{ranking_source}:{index}: invalid JSON: {exc}") from exc
            qid = item.get("qid") if isinstance(item, dict) else None
            hits = item.get("hits") if isinstance(item, dict) else None
            if not isinstance(qid, str):
                raise ValueError(f"{ranking_source}:{index}: expected a qid field")
            if qid in ranking_pages:
                raise ValueError(f"{ranking_source}: duplicate qid {qid!r}")
            if not isinstance(hits, list):
                if isinstance(item.get("retrieved_pages"), list):
                    ranking_pages[qid] = None
                    continue
                raise ValueError(f"{ranking_source}:{index}: expected hits or retrieved_pages")
            pages_by_chunk: dict[int, int] = {}
            for hit in hits:
                if not isinstance(hit, dict) or not isinstance(hit.get("id"), int) or not isinstance(hit.get("page"), int):
                    raise ValueError(f"{ranking_source}:{index}: each hit needs integer id and page fields")
                chunk_id, page = hit["id"], hit["page"]
                if chunk_id in pages_by_chunk and pages_by_chunk[chunk_id] != page:
                    raise ValueError(f"{ranking_source}:{index}: chunk {chunk_id} maps to multiple pages")
                pages_by_chunk[chunk_id] = page
            ranking_pages[qid] = pages_by_chunk
        if set(ranking_pages) != set(records):
            raise ValueError(f"{ranking_source}: qid set must match the evaluation result file")

    return Condition(name, source, testset, records, _metrics(records, ranking_pages), ranking_pages)


def _citation_issue(
    record: dict[str, Any], ranking_pages: dict[int, int] | None = None
) -> tuple[bool, bool]:
    invalid = False
    unsupported = False
    for citation in record.get("citations") or []:
        invalid = invalid or _effective_citation_valid(citation, ranking_pages) is False
        unsupported = unsupported or citation.get("supported") is False
    return invalid, unsupported


def _primary_issue(record: dict[str, Any], ranking_pages: dict[int, int] | None = None) -> str | None:
    verdict = record.get("verdict")
    if verdict in {"partial", "wrong"}:
        if record.get("fault_layer") == "retrieval" or record.get("recall_hit") is False:
            return "retrieval"
        return "generation"
    if verdict == "correct":
        invalid, unsupported = _citation_issue(record, ranking_pages)
        if invalid or unsupported:
            return "citation"
    return None


def _paired_change(baseline: Condition, condition: Condition, metric: str) -> dict[str, int] | None:
    outcomes: list[int] = []
    for qid in sorted(baseline.records):
        left = baseline.records[qid]
        right = condition.records[qid]
        if metric == "answer_accuracy":
            a = VERDICT_SCORE.get(left.get("verdict"))
            b = VERDICT_SCORE.get(right.get("verdict"))
        elif metric == "recall_hit_k":
            a = left.get("recall_hit")
            b = right.get("recall_hit")
            if a is not None and b is not None:
                a, b = int(a), int(b)
        else:
            a_valid, a_support = _record_citation_rates(left, baseline.ranking_pages.get(qid) if baseline.ranking_pages else None)
            b_valid, b_support = _record_citation_rates(right, condition.ranking_pages.get(qid) if condition.ranking_pages else None)
            if metric == "citation_valid_rate":
                a, b = a_valid, b_valid
            elif metric == "citation_support_rate":
                a, b = a_support, b_support
            else:
                continue
        if a is None or b is None:
            continue
        outcomes.append((b > a) - (b < a))

    if not outcomes:
        return None
    return {
        "improved": sum(outcome > 0 for outcome in outcomes),
        "unchanged": sum(outcome == 0 for outcome in outcomes),
        "regressed": sum(outcome < 0 for outcome in outcomes),
        "paired_questions": len(outcomes),
    }


def analyze_conditions(conditions: Iterable[Condition], baseline_name: str) -> dict[str, Any]:
    conditions = list(conditions)
    if len(conditions) < 2:
        raise ValueError("at least two conditions are required for ablation comparison")
    names = [condition.name for condition in conditions]
    if len(names) != len(set(names)):
        raise ValueError("condition names must be unique")
    by_name = {condition.name: condition for condition in conditions}
    if baseline_name not in by_name:
        raise ValueError(f"baseline {baseline_name!r} is not among the conditions")

    baseline = by_name[baseline_name]
    for condition in conditions:
        if condition.testset != baseline.testset:
            raise ValueError(
                f"testset mismatch: {baseline.name} uses {baseline.testset!r}, "
                f"{condition.name} uses {condition.testset!r}"
            )
        if set(condition.records) != set(baseline.records):
            missing = sorted(set(baseline.records) - set(condition.records))
            extra = sorted(set(condition.records) - set(baseline.records))
            raise ValueError(
                f"qid mismatch in {condition.name}: missing={missing}, extra={extra}"
            )
        for qid in baseline.records:
            left, right = baseline.records[qid], condition.records[qid]
            if left.get("question") != right.get("question") or left.get("qtype") != right.get("qtype"):
                raise ValueError(f"question or qtype mismatch for qid {qid!r} in {condition.name}")

    comparisons: list[dict[str, Any]] = []
    for condition in conditions:
        deltas = {
            metric: (
                condition.metrics[metric] - baseline.metrics[metric]
                if condition.metrics[metric] is not None and baseline.metrics[metric] is not None
                else None
            )
            for metric in METRIC_FIELDS
        }
        comparisons.append({
            "name": condition.name,
            "path": str(condition.path),
            "citation_validity_source": (
                "recorded evaluator status"
                if condition.ranking_pages is None
                else (
                    "mixed ranking audit and recorded status"
                    if any(value is None for value in condition.ranking_pages.values())
                    else "ranking log audit"
                )
            ),
            "metrics": condition.metrics,
            "delta_vs_baseline": deltas,
            "paired_changes": {
                metric: _paired_change(baseline, condition, metric)
                for metric in ("answer_accuracy", "recall_hit_k", "citation_valid_rate", "citation_support_rate")
            },
        })

    attribution: dict[str, Any] = {}
    all_cases: list[dict[str, Any]] = []
    for condition in conditions:
        buckets: Counter[str] = Counter()
        citation_invalid_count = 0
        citation_unsupported_count = 0
        eval_error_count = 0
        for qid, record in condition.records.items():
            if record.get("verdict") == "error":
                eval_error_count += 1
            ranking_pages = condition.ranking_pages.get(qid) if condition.ranking_pages is not None else None
            issue = _primary_issue(record, ranking_pages)
            invalid, unsupported = _citation_issue(record, ranking_pages)
            citation_invalid_count += invalid
            citation_unsupported_count += unsupported
            if issue is None:
                continue
            buckets[issue] += 1
            all_cases.append({
                "condition": condition.name,
                "qid": qid,
                "category": issue,
                "question": record.get("question", ""),
                "verdict": record.get("verdict"),
                "fault_layer": record.get("fault_layer"),
                "gold_pages": record.get("gold_pages", []),
                "retrieved_pages": record.get("retrieved_pages", []),
                "judge_reason": record.get("judge_reason", ""),
                "answer": record.get("answer", ""),
                "invalid_citation": invalid,
                "unsupported_citation": unsupported,
            })
        attribution[condition.name] = {
            "primary_categories": {key: buckets.get(key, 0) for key in ("retrieval", "generation", "citation")},
            "answer_level_errors": buckets.get("retrieval", 0) + buckets.get("generation", 0),
            "citation_invalid_questions": citation_invalid_count,
            "citation_unsupported_questions": citation_unsupported_count,
            "evaluation_errors": eval_error_count,
            "cases": [case for case in all_cases if case["condition"] == condition.name],
        }

    return {
        "testset": baseline.testset,
        "baseline": baseline.name,
        "question_count": len(baseline.records),
        "conditions": comparisons,
        "attribution": attribution,
        "cases": all_cases,
        "limitations": [
            "A single evaluation run on a small test set is an engineering observation, not a significance test.",
            "LLM-judge results may be biased when the judge and answer generator share a model family.",
            "Citation support and answer verdict are separate signals and may disagree.",
            *(
                ["Without ranking JSONL, citation validity uses the evaluator's recorded status. Historical evaluator versions could mispair grouped page and chunk markers."]
                if any(
                    condition.ranking_pages is None
                    or any(value is None for value in condition.ranking_pages.values())
                    for condition in conditions
                )
                else []
            ),
        ],
    }


def _pct(value: float | None) -> str:
    return "N/A" if value is None else f"{value * 100:.1f}%"


def render_markdown(analysis: dict[str, Any]) -> str:
    metric_labels = {
        "recall_hit_k": "Hit@k",
        "answer_accuracy": "Answer accuracy",
        "partial_rate": "Partial rate",
        "wrong_rate": "Wrong rate",
        "citation_valid_rate": "Citation validity",
        "citation_support_rate": "Citation support",
        "inference_grounded_rate": "Inference grounding",
    }
    lines = [
        f"# Task 8 ablation and error attribution · {analysis['testset']}",
        "",
        f"Baseline: `{analysis['baseline']}` · questions: {analysis['question_count']}",
        "",
        "All conditions were checked for identical test-set name, question IDs, question text, and question types.",
        "Metric deltas are condition minus baseline. Positive values indicate an increase in the metric.",
        "Citation validity is rechecked against ranking logs where they were supplied.",
        "",
        "## Ablation comparison",
        "",
        "| Condition | Citation audit | " + " | ".join(metric_labels.values()) + " |",
        "|---|---|" + "---:|" * len(metric_labels),
    ]
    for condition in analysis["conditions"]:
        cells = [condition["name"], condition["citation_validity_source"]]
        for metric in metric_labels:
            value = condition["metrics"][metric]
            delta = condition["delta_vs_baseline"][metric]
            cells.append(f"{_pct(value)} ({'—' if delta is None else f'{delta * 100:+.1f} pp'})")
        lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## Paired changes", "", "| Condition | Metric | Improved | Unchanged | Regressed | N |", "|---|---|---:|---:|---:|---:|"]
    for condition in analysis["conditions"]:
        for metric, label in (("answer_accuracy", "Answer verdict"), ("recall_hit_k", "Hit@k"),
                              ("citation_valid_rate", "Citation validity"),
                              ("citation_support_rate", "Citation support")):
            paired = condition["paired_changes"][metric]
            if paired is None:
                cells = [condition["name"], label, "N/A", "N/A", "N/A", "0"]
            else:
                cells = [condition["name"], label, str(paired["improved"]), str(paired["unchanged"]),
                         str(paired["regressed"]), str(paired["paired_questions"])]
            lines.append("| " + " | ".join(cells) + " |")

    lines += ["", "## Error attribution", "", "Primary categories are mutually exclusive per question. Citation-risk counts are also shown separately.",
              "", "![Primary error attribution](task8_error_attribution.svg)",
              "", "| Condition | Retrieval | Generation | Citation | Invalid citation questions | Unsupported citation questions | Evaluation errors |", "|---|---:|---:|---:|---:|---:|---:|"]
    for name, counts in analysis["attribution"].items():
        primary = counts["primary_categories"]
        lines.append(
            f"| {name} | {primary['retrieval']} | {primary['generation']} | {primary['citation']} "
            f"| {counts['citation_invalid_questions']} | {counts['citation_unsupported_questions']} | {counts['evaluation_errors']} |"
        )

    for name, counts in analysis["attribution"].items():
        lines += ["", f"### {name}", ""]
        if counts["answer_level_errors"] == 0:
            lines.append("No answer-level error samples were observed in this condition.")
        condition_cases = counts["cases"]
        if not condition_cases:
            lines.append("No primary bad cases were observed.")
            continue
        for case in condition_cases:
            lines += [
                f"#### {case['qid']} · {case['category']}",
                f"- Question: {case['question']}",
                f"- Verdict: {case['verdict']} · fault layer: {case['fault_layer'] or 'not assigned'}",
                f"- Gold pages: {case['gold_pages']} · retrieved pages: {case['retrieved_pages']}",
                f"- Judge reason: {case['judge_reason'] or 'not recorded'}",
                f"- Answer excerpt: {str(case['answer']).strip()[:500] or 'empty'}",
                "",
            ]

    lines += ["## Limitations", ""]
    lines.extend(f"- {item}" for item in analysis["limitations"])
    lines.append("")
    return "\n".join(lines)


def render_attribution_svg(analysis: dict[str, Any], condition_name: str | None = None) -> str:
    """Render the selected condition's mutually exclusive primary categories as SVG."""
    condition_name = condition_name or analysis["baseline"]
    if condition_name not in analysis["attribution"]:
        raise ValueError(f"unknown attribution condition {condition_name!r}")
    counts = analysis["attribution"][condition_name]["primary_categories"]
    colors = {"retrieval": "#3B82F6", "generation": "#F59E0B", "citation": "#EF4444"}
    total = sum(counts.values())
    title = xml.sax.saxutils.escape(f"Primary error attribution · {condition_name}")
    fragments = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="560" height="360" viewBox="0 0 560 360">',
        f'<title>{title}</title>',
        '<rect width="560" height="360" rx="16" fill="#FFFFFF"/>',
        f'<text x="24" y="34" font-family="Arial,sans-serif" font-size="20" font-weight="700" fill="#111827">{title}</text>',
    ]
    cx, cy, radius = 185, 190, 122
    if total == 0:
        fragments.append('<circle cx="185" cy="190" r="122" fill="#E5E7EB"/>')
        fragments.append('<text x="185" y="195" text-anchor="middle" font-family="Arial,sans-serif" font-size="16" fill="#374151">No classified cases</text>')
    elif len([count for count in counts.values() if count]) == 1:
        category = next(category for category, count in counts.items() if count)
        fragments.append(f'<circle cx="{cx}" cy="{cy}" r="{radius}" fill="{colors[category]}"/>')
        fragments.append(f'<text x="{cx}" y="{cy + 5}" text-anchor="middle" font-family="Arial,sans-serif" font-size="18" font-weight="700" fill="#FFFFFF">100%</text>')
    else:
        angle = -90.0
        for category in ("retrieval", "generation", "citation"):
            count = counts.get(category, 0)
            if not count:
                continue
            sweep = count / total * 360.0
            end = angle + sweep
            x1 = cx + radius * math.cos(math.radians(angle))
            y1 = cy + radius * math.sin(math.radians(angle))
            x2 = cx + radius * math.cos(math.radians(end))
            y2 = cy + radius * math.sin(math.radians(end))
            large_arc = 1 if sweep > 180 else 0
            fragments.append(
                f'<path d="M {cx} {cy} L {x1:.3f} {y1:.3f} A {radius} {radius} 0 {large_arc} 1 {x2:.3f} {y2:.3f} Z" '
                f'fill="{colors[category]}"/>'
            )
            angle = end

    labels = {"retrieval": "Retrieval", "generation": "Generation", "citation": "Citation"}
    for index, category in enumerate(("retrieval", "generation", "citation")):
        y = 145 + index * 48
        count = counts.get(category, 0)
        percent = count / total * 100 if total else 0.0
        fragments.extend([
            f'<rect x="365" y="{y - 14}" width="16" height="16" rx="3" fill="{colors[category]}"/>',
            f'<text x="392" y="{y}" font-family="Arial,sans-serif" font-size="15" fill="#111827">{labels[category]} · {count} ({percent:.1f}%)</text>',
        ])
    fragments.append(f'<text x="24" y="342" font-family="Arial,sans-serif" font-size="12" fill="#6B7280">Primary category counts · n={total} · denominator is classified questions</text>')
    fragments.append('</svg>')
    return "\n".join(fragments)


def write_analysis(analysis: dict[str, Any], output_dir: str | Path) -> dict[str, str]:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    json_path = output / "task8_analysis.json"
    markdown_path = output / "task8_analysis.md"
    csv_path = output / "task8_ablation.csv"
    svg_path = output / "task8_error_attribution.svg"
    json_path.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    markdown_path.write_text(render_markdown(analysis), encoding="utf-8")
    svg_path.write_text(render_attribution_svg(analysis), encoding="utf-8")
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["condition", "metric", "value", "delta_vs_baseline", "improved", "unchanged", "regressed", "paired_questions"])
        for condition in analysis["conditions"]:
            for metric in METRIC_FIELDS:
                paired = condition["paired_changes"].get(metric) or {}
                writer.writerow([
                    condition["name"], metric, condition["metrics"][metric],
                    condition["delta_vs_baseline"][metric], paired.get("improved"),
                    paired.get("unchanged"), paired.get("regressed"), paired.get("paired_questions"),
                ])
    return {
        "json": str(json_path),
        "markdown": str(markdown_path),
        "csv": str(csv_path),
        "attribution_svg": str(svg_path),
    }
