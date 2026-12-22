"""Compare Task 8 ablation result JSON files and attribute observed errors.

Example:
    python scripts/analyze_task8.py --baseline full \
        --condition full=eval/reports/full.json \
        --condition no-rewrite=eval/reports/no-rewrite.json
"""

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from paperqa.task8_analysis import analyze_conditions, load_condition, write_analysis


def _condition_argument(value: str) -> tuple[str, str]:
    if "=" not in value:
        raise argparse.ArgumentTypeError("use NAME=PATH for each --condition")
    name, path = value.split("=", 1)
    if not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError("condition name and path must both be non-empty")
    return name.strip(), path.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="name of the full-system baseline condition")
    parser.add_argument(
        "--condition", action="append", type=_condition_argument, required=True,
        metavar="NAME=PATH", help="evaluation JSON file, repeated once per condition",
    )
    parser.add_argument(
        "--ranking", action="append", type=_condition_argument, default=[],
        metavar="NAME=PATH", help="optional per-condition ranking JSONL for citation-pair audit",
    )
    parser.add_argument("--output-dir", default="eval/task8_analysis", help="directory for Markdown, JSON, and CSV output")
    args = parser.parse_args()

    try:
        ranking_paths = dict(args.ranking)
        if len(ranking_paths) != len(args.ranking):
            parser.error("each condition may have at most one --ranking path")
        condition_names = {name for name, _ in args.condition}
        unknown_rankings = sorted(set(ranking_paths) - condition_names)
        if unknown_rankings:
            parser.error(f"ranking supplied for unknown conditions: {', '.join(unknown_rankings)}")
        conditions = [
            load_condition(name, path, ranking_paths.get(name))
            for name, path in args.condition
        ]
        analysis = analyze_conditions(conditions, args.baseline)
        outputs = write_analysis(analysis, args.output_dir)
    except ValueError as exc:
        parser.error(str(exc))
    for kind, path in outputs.items():
        print(f"{kind}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
