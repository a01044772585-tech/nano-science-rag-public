from __future__ import annotations

import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "expert_review" / "expert_gold.jsonl"
OUTPUT = ROOT / "data" / "prompt_optimization" / "nano_expert_gold_v1.jsonl"
MANIFEST = OUTPUT.with_suffix(".manifest.json")
SPLIT_TARGETS = {"train": 0.60, "dev": 0.20, "test": 0.20}


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()]


def assign_doi_splits(rows: list[dict]) -> dict[str, str]:
    """Create stable DOI-disjoint splits balanced by labels and answerability."""
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        groups[str(row.get("context_id") or row.get("doi") or row["case_id"])].append(row)
    total = len(rows)
    target_size = {name: total * ratio for name, ratio in SPLIT_TARGETS.items()}
    labels = sorted({str(row["expert_final_label"]) for row in rows})
    target_labels = {
        name: {label: sum(row["expert_final_label"] == label for row in rows) * ratio
               for label in labels}
        for name, ratio in SPLIT_TARGETS.items()
    }
    answerability = sorted({str(row["expected_answerability"]) for row in rows})
    target_answerability = {
        name: {status: sum(row["expected_answerability"] == status for row in rows) * ratio
               for status in answerability}
        for name, ratio in SPLIT_TARGETS.items()
    }
    contexts = sorted(groups, key=lambda value: hashlib.sha256(value.encode()).hexdigest())
    rng = random.Random(20260901)
    split_names = list(SPLIT_TARGETS)
    weights = list(SPLIT_TARGETS.values())
    best: tuple[float, dict[str, str]] | None = None
    for _ in range(60000):
        candidate = {context: rng.choices(split_names, weights=weights, k=1)[0]
                     for context in contexts}
        if set(candidate.values()) != set(split_names):
            continue
        sizes = Counter()
        label_counts = {name: Counter() for name in split_names}
        answer_counts = {name: Counter() for name in split_names}
        for context, items in groups.items():
            name = candidate[context]
            sizes[name] += len(items)
            label_counts[name].update(str(row["expert_final_label"]) for row in items)
            answer_counts[name].update(str(row["expected_answerability"]) for row in items)
        cost = 0.0
        for name in split_names:
            cost += 3.0 * ((sizes[name] - target_size[name]) / max(1, target_size[name])) ** 2
            cost += sum(((label_counts[name][label] - target_labels[name][label])
                         / max(1, target_labels[name][label])) ** 2 for label in labels)
            cost += 2.0 * sum(((answer_counts[name][status] - target_answerability[name][status])
                               / max(1, target_answerability[name][status])) ** 2
                              for status in answerability)
        if best is None or cost < best[0]:
            best = (cost, candidate)
    if best is None:
        raise RuntimeError("Unable to create non-empty DOI-disjoint splits")
    return best[1]


def main() -> None:
    rows = read_jsonl(SOURCE)
    if len(rows) != 100:
        raise ValueError(f"Expected 100 adjudicated cases, found {len(rows)}")
    assignment = assign_doi_splits(rows)
    output = []
    for row in rows:
        context_id = str(row.get("context_id") or row.get("doi") or row["case_id"])
        expected_ids = {str(value) for value in row.get("expected_evidence_ids") or []}
        # The expert adjudicated the evidence IDs shown in the workbook, not every
        # noisy Top-8 candidate. Use that exact evidence packet for prompt tuning.
        evidence = [item for item in (row.get("evidence") or [])
                    if str(item.get("evidence_id")) in expected_ids]
        if not evidence:
            raise ValueError(f"{row['case_id']}: adjudicated evidence packet is empty")
        allowed = [str(item.get("evidence_id")) for item in evidence if item.get("evidence_id")]
        supported = row["expected_answerability"] == "supported"
        correct = row["expert_correctness"] == "P"
        output.append({
            "case_id": row["case_id"],
            "split": assignment[context_id],
            "question": row["question"],
            "task_type": row.get("task_type") or "general_nano_qa",
            "expected_answerability": row["expected_answerability"],
            "expected_evidence_ids": sorted(expected_ids),
            "allowed_evidence_ids": allowed,
            "required_terms": row.get("required_terms", []) if supported and correct else [],
            "expected_fact_values": row.get("expected_fact_values", []) if supported and correct else [],
            "forbidden_terms": row.get("forbidden_terms") or [],
            "evidence": evidence,
            "source_context_ids": [context_id],
            "doi": row.get("doi"),
            "gold_label": row["expert_final_label"],
            "gold_grounding": row["expert_grounding"],
            "gold_correctness": row["expert_correctness"],
            "gold_answer": row.get("gold_answer"),
            "gold_error_severity": row.get("expert_error_severity"),
            "label_status": "human_final_gold",
        })
    split_contexts: dict[str, set[str]] = defaultdict(set)
    for row in output:
        split_contexts[row["split"]].update(row["source_context_ids"])
    overlap = {
        f"{a}-{b}": sorted(split_contexts[a] & split_contexts[b])
        for a in SPLIT_TARGETS for b in SPLIT_TARGETS if a < b and split_contexts[a] & split_contexts[b]
    }
    if overlap:
        raise ValueError(f"DOI/context leakage: {overlap}")
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in output),
                      encoding="utf-8")
    manifest = {
        "dataset_id": "nano-expert-final-gold-v1",
        "source": str(SOURCE.resolve()),
        "case_count": len(output),
        "doi_context_count": len(assignment),
        "split_counts": dict(Counter(row["split"] for row in output)),
        "split_label_counts": {
            split: dict(Counter(row["gold_label"] for row in output if row["split"] == split))
            for split in SPLIT_TARGETS
        },
        "split_answerability_counts": {
            split: dict(Counter(row["expected_answerability"] for row in output
                                if row["split"] == split))
            for split in SPLIT_TARGETS
        },
        "context_leakage": overlap,
        "test_policy": "frozen_doi_disjoint",
        "output": str(OUTPUT.resolve()),
    }
    MANIFEST.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
