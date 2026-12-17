from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data" / "prompt_optimization" / "nano_seedset_v0.1.jsonl"
TARGET_DIR = ROOT / "data" / "prompt_optimization" / "synthesis"
TARGET = TARGET_DIR / "synthesis_seedset_v0.1.jsonl"
FEEDBACK = TARGET_DIR / "human_review_queue.jsonl"


def main() -> None:
    if not SOURCE.exists():
        raise FileNotFoundError(f"请先构建通用种子集：{SOURCE}")
    records = []
    for raw in SOURCE.read_text(encoding="utf-8").splitlines():
        if not raw.strip():
            continue
        item = json.loads(raw)
        if item.get("task_type") != "synthesis_conditions":
            continue
        item["forbidden_characterization_terms"] = [
            "PXRD", "XRD", "NMR", "Raman", "FTIR", "UV-vis", "CD", "CPL",
            "photoluminescence", "TGA", "DSC", "TEM image", "SEM image", "g-factor",
        ]
        item["domain_label_reviewed"] = False
        records.append(item)
    if FEEDBACK.exists():
        for raw in FEEDBACK.read_text(encoding="utf-8").splitlines():
            if not raw.strip():
                continue
            feedback = json.loads(raw)
            if not feedback.get("domain_label_reviewed"):
                continue
            split = str(feedback.get("split") or "")
            if split not in {"train", "dev", "test"}:
                raise ValueError(f"已复核样本缺少合法 split：{feedback.get('history_id')}")
            if feedback.get("expected_answerability") not in {"supported", "insufficient", "conflicting"}:
                raise ValueError(f"已复核样本缺少 expected_answerability：{feedback.get('history_id')}")
            evidence = list(feedback.get("evidence") or [])
            for index, item in enumerate(evidence, 1):
                item["evidence_id"] = f"E{index}"
            records.append({
                "case_id": "feedback_" + str(feedback.get("history_id") or "unknown"),
                "split": split, "question": str(feedback.get("question") or ""),
                "task_type": "synthesis_conditions",
                "expected_answerability": feedback["expected_answerability"],
                "expected_evidence_ids": list(feedback.get("expected_evidence_ids") or []),
                "allowed_evidence_ids": [item["evidence_id"] for item in evidence],
                "required_terms": list(feedback.get("required_terms") or []),
                "expected_fact_values": list(feedback.get("expected_fact_values") or []),
                "forbidden_terms": list(feedback.get("forbidden_terms") or []),
                "forbidden_characterization_terms": [
                    "PXRD", "XRD", "NMR", "Raman", "FTIR", "UV-vis", "CD", "CPL",
                    "photoluminescence", "TGA", "DSC", "TEM image", "SEM image", "g-factor",
                ],
                "standard1": feedback.get("standard1"), "standard2": feedback.get("standard2"),
                "domain_label_reviewed": True, "evidence": evidence,
            })
    splits = {name: sum(item.get("split") == name for item in records) for name in ("train", "dev", "test")}
    if not all(splits.values()):
        raise ValueError(f"合成种子集必须包含 train/dev/test：{splits}")
    TARGET_DIR.mkdir(parents=True, exist_ok=True)
    TARGET.write_text("".join(json.dumps(item, ensure_ascii=False) + "\n" for item in records), encoding="utf-8")
    manifest = {"dataset_id": "synthesis-seedset-v0.1", "source": str(SOURCE),
                "output": str(TARGET), "case_count": len(records), "split_counts": splits,
                "promotion_ready": False,
                "note": "需扩充 DOI 隔离的人工复核集后方可自动晋升。"}
    (TARGET_DIR / "synthesis_seedset_v0.1.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
