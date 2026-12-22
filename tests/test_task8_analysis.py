import json
import tempfile
import unittest
from pathlib import Path

from paperqa.task8_analysis import analyze_conditions, load_condition, render_attribution_svg, render_markdown


def result(qid, verdict="correct", recall=True, fault=None, citations=None):
    return {
        "qid": qid,
        "qtype": "fact",
        "question": f"question {qid}",
        "recall_hit": recall,
        "verdict": verdict,
        "fault_layer": fault,
        "citations": citations or [],
        "gold_pages": [1],
        "retrieved_pages": [1] if recall else [2],
        "judge_reason": "reason",
        "answer": "answer",
        "inference_total": 0,
        "inference_grounded": 0,
    }


def write_result(folder, filename, rows, testset="same-set"):
    path = Path(folder) / filename
    path.write_text(json.dumps({"summary": {"testset": testset, "total": len(rows)}, "results": rows}), encoding="utf-8")
    return path


def write_ranking(folder, filename, qid="q1"):
    path = Path(folder) / filename
    rows = [{"qid": qid, "hits": [{"id": 0, "page": 1}, {"id": 1, "page": 2}]}]
    path.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    return path


class Task8AnalysisTests(unittest.TestCase):
    def test_ablation_deltas_are_computed_from_per_question_rows(self):
        with tempfile.TemporaryDirectory() as folder:
            baseline = load_condition("full", write_result(folder, "full.json", [
                result("q1", "correct", citations=[{"valid": True, "supported": True}]),
                result("q2", "wrong", recall=False, fault="retrieval"),
            ]))
            ablated = load_condition("no-rewrite", write_result(folder, "off.json", [
                result("q1", "partial", citations=[{"valid": False, "supported": False}]),
                result("q2", "wrong", recall=False, fault="retrieval"),
            ]))
            analysis = analyze_conditions([baseline, ablated], "full")
            comparison = analysis["conditions"][1]
            self.assertEqual(comparison["delta_vs_baseline"]["answer_accuracy"], -0.5)
            self.assertEqual(comparison["delta_vs_baseline"]["citation_valid_rate"], -1.0)
            self.assertEqual(comparison["paired_changes"]["answer_accuracy"], {
                "improved": 0, "unchanged": 1, "regressed": 1, "paired_questions": 2,
            })

    def test_qid_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as folder:
            baseline = load_condition("full", write_result(folder, "full.json", [result("q1")]))
            ablated = load_condition("off", write_result(folder, "off.json", [result("q2")]))
            with self.assertRaisesRegex(ValueError, "qid mismatch"):
                analyze_conditions([baseline, ablated], "full")

    def test_ranking_log_corrects_historical_grouped_page_chunk_false_positive(self):
        with tempfile.TemporaryDirectory() as folder:
            citations = [
                {"raw": "第1页 / 片段0；第2页 / 片段1", "page": 1, "chunk_id": 0, "valid": True, "supported": True},
                {"raw": "第1页 / 片段0；第2页 / 片段1", "page": 1, "chunk_id": 1, "valid": False, "supported": True},
            ]
            rows = [result("q1", citations=citations)]
            ranking = write_ranking(folder, "ranking.jsonl")
            baseline = load_condition("full", write_result(folder, "full.json", rows), ranking)
            ablated = load_condition("off", write_result(folder, "off.json", rows), ranking)
            analysis = analyze_conditions([baseline, ablated], "full")
            self.assertEqual(baseline.metrics["citation_valid_rate"], 1.0)
            self.assertEqual(analysis["attribution"]["full"]["citation_invalid_questions"], 0)
            self.assertEqual(analysis["conditions"][0]["citation_validity_source"], "ranking log audit")

    def test_attribution_separates_retrieval_generation_citation_and_eval_errors(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = [
                result("retrieval", "wrong", recall=False, fault="retrieval"),
                result("generation", "partial", recall=True, fault="model"),
                result("citation", "correct", citations=[{"valid": False, "supported": False}]),
                result("unjudged-cite", "correct", citations=[{"valid": True, "supported": None}]),
                result("eval-error", "error", recall=None),
            ]
            a = load_condition("full", write_result(folder, "full.json", rows))
            b = load_condition("off", write_result(folder, "off.json", rows))
            analysis = analyze_conditions([a, b], "full")
            counts = analysis["attribution"]["full"]
            self.assertEqual(counts["primary_categories"], {"retrieval": 1, "generation": 1, "citation": 1})
            self.assertEqual(counts["citation_invalid_questions"], 1)
            self.assertEqual(counts["citation_unsupported_questions"], 1)
            self.assertEqual(counts["evaluation_errors"], 1)
            self.assertNotIn("No answer-level error samples were observed in this condition", render_markdown(analysis))

    def test_empty_citations_are_not_included_in_citation_metrics(self):
        with tempfile.TemporaryDirectory() as folder:
            a = load_condition("full", write_result(folder, "full.json", [result("q1")]))
            b = load_condition("off", write_result(folder, "off.json", [result("q1")]))
            analysis = analyze_conditions([a, b], "full")
            self.assertIsNone(analysis["conditions"][0]["metrics"]["citation_valid_rate"])
            self.assertIsNone(analysis["conditions"][0]["metrics"]["citation_support_rate"])

    def test_no_answer_level_errors_are_stated_explicitly(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = [result("q1", citations=[{"valid": True, "supported": False}])]
            a = load_condition("full", write_result(folder, "full.json", rows))
            b = load_condition("off", write_result(folder, "off.json", rows))
            report = render_markdown(analyze_conditions([a, b], "full"))
            self.assertIn("No answer-level error samples were observed in this condition.", report)

    def test_attribution_chart_is_svg_and_shows_counts(self):
        with tempfile.TemporaryDirectory() as folder:
            rows = [
                result("retrieval", "wrong", recall=False, fault="retrieval"),
                result("generation", "wrong", recall=True, fault="model"),
                result("citation", citations=[{"valid": False, "supported": True}]),
            ]
            a = load_condition("full", write_result(folder, "full.json", rows))
            b = load_condition("off", write_result(folder, "off.json", rows))
            svg = render_attribution_svg(analyze_conditions([a, b], "full"))
            self.assertIn("<svg", svg)
            self.assertIn("Retrieval · 1 (33.3%)", svg)
            self.assertIn("Citation · 1 (33.3%)", svg)


if __name__ == "__main__":
    unittest.main()
