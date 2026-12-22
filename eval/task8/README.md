# Task 8 result analysis

`scripts/analyze_task8.py` compares existing `results_*.json` files from the
evaluation runner. It makes no model or network calls. The input files must
come from the same test set and contain the same question IDs, question text,
and question types. A mismatch stops analysis so a comparison cannot silently
use different questions.

## Run

Pass one named file for each condition. The baseline should be the complete
system. Each ablated condition is compared with that baseline.

```powershell
python scripts/analyze_task8.py `
  --baseline full `
  --condition full=eval/reports/full/results_task7.json `
  --condition no-rewrite=eval/reports/no_rewrite/results_task7.json `
  --condition no-intent=eval/reports/no_intent/results_task7.json `
  --ranking full=eval/reports/full/ranking_task7.jsonl `
  --ranking no-rewrite=eval/reports/no_rewrite/ranking_task7.jsonl `
  --ranking no-intent=eval/reports/no_intent/ranking_task7.jsonl `
  --output-dir eval/task8_analysis
```

The output directory receives `task8_analysis.md`, `task8_analysis.json`,
`task8_ablation.csv`, and `task8_error_attribution.svg`.

## Interpretation

- Metrics are recomputed from per-question records using the evaluation
  runner's per-question citation aggregation. Deltas are condition minus
  baseline and are shown in percentage points.
- Paired changes count questions that improved, stayed unchanged, or regressed
  between the baseline and each condition.
- The primary attribution chart assigns at most one category per question.
  An incorrect answer with a missing gold page is attributed to retrieval. A
  remaining partial or wrong answer is attributed to generation. A correct
  answer with an invalid or unsupported citation is attributed to citation.
- Invalid citations and unsupported citations are also counted separately.
  Citation support marked `null` is unjudged and is not treated as a failure.
  Evaluation rows with verdict `error` are reported separately.
- Ranking logs let the analyzer verify each page/chunk pair in a grouped
  citation marker. If logs are omitted, it uses the validity status recorded
  by the evaluator and states that limitation in the report.
- If a condition has no partial or wrong answers, the report says that no
  answer-level error samples were observed. Citation risks can still be
  present.

Each test condition should be run with the same question set and scoring setup.
The report is descriptive. A single small run and a judge sharing a model
family with the answer generator do not establish statistical significance or
causality.
