from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
HISTORY = ROOT / "data/retrieval/answer_history.jsonl"
OUTPUT = ROOT / "data/prompt_optimization/synthesis/human_review_queue.jsonl"


def main() -> None:
    existing = set()
    if OUTPUT.exists():
        for line in OUTPUT.read_text(encoding="utf-8").splitlines():
            if line.strip():
                existing.add(str(json.loads(line).get("history_id") or ""))
    added = []
    if HISTORY.exists():
        for line in HISTORY.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            record = json.loads(line)
            answer = record.get("answer") or {}
            if answer.get("task_type") != "synthesis_conditions" or record.get("id") in existing:
                continue
            added.append({"history_id": record.get("id"), "created_at": record.get("created_at"),
                          "question": record.get("question"), "route": record.get("route"),
                          "prediction": answer.get("structured_response"), "evidence": record.get("evidence"),
                          "standard1": "", "standard2": "", "review_notes": "",
                          "split": "", "expected_answerability": "",
                          "expected_evidence_ids": [], "required_terms": [],
                          "expected_fact_values": [], "forbidden_terms": [],
                          "domain_label_reviewed": False})
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT.open("a", encoding="utf-8", newline="\n") as handle:
        for item in added:
            handle.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(json.dumps({"added": len(added), "review_queue": str(OUTPUT)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
