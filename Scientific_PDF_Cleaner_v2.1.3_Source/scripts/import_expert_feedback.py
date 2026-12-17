from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

from chiral_rag.expert_feedback import (
    merge_gold, read_feedback, read_feedback_workbook, write_jsonl,
)


ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "data" / "expert_review"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Import expert labels and create expert_gold.jsonl")
    parser.add_argument(
        "--workbook",
        default=str(REVIEW / "纳米科学专家评测表.xlsx"),
        help="Expert-entry workbook or adjudicated final-gold workbook",
    )
    return parser.parse_args()


def read_jsonl(path: Path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main() -> None:
    args = parse_args()
    feedback_paths = [REVIEW / f"expert_{name}.csv" for name in ("calibration", "disputes", "audit")]
    workbook_path = Path(args.workbook)
    feedback = read_feedback_workbook(workbook_path) if workbook_path.exists() else read_feedback(feedback_paths)
    cases = read_jsonl(REVIEW / "all_ai_evaluated_cases.jsonl")
    # Synthetic calibration controls live only in the calibration queue.
    cases.extend(read_jsonl(REVIEW / "expert_calibration.jsonl"))
    gold = merge_gold(cases, feedback)
    write_jsonl(REVIEW / "expert_gold.jsonl", gold)
    comparison = Counter()
    for item in gold:
        ai = str(item.get("ai_label") or "unclassified")
        expert = str(item["expert_final_label"])
        comparison[f"{ai}->{expert}"] += 1
    report = {
        "gold_case_count": len(gold),
        "expert_label_counts": dict(Counter(item["expert_final_label"] for item in gold)),
        "ai_to_expert": dict(comparison),
        "ready_for_prompt_optimization": True,
        "next_step": "运行 14_DSPy优化纳米提示词.cmd，并使用 expert_gold.jsonl 作为人工金标准。",
        "feedback_source": str(workbook_path if workbook_path.exists() else feedback_paths[0]),
    }
    (REVIEW / "expert_feedback_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
