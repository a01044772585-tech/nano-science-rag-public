from __future__ import annotations

import json
import sqlite3
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "retrieval" / "scientific_rag.sqlite"
OUTPUT_DIR = PROJECT_ROOT / "data" / "prompt_optimization"
OUTPUT_PATH = OUTPUT_DIR / "nano_seedset_v0.1.jsonl"


CASE_SPECS = [
    {
        "case_id": "train_helicoid_gfactor", "split": "train",
        "chunk_ids": ["chunk_f66ed5bdcb39ebf5"],
        "question": "432 helicoid III 纳米颗粒报告的 Kuhn 不对称因子是多少？",
        "task_type": "optical_property", "expected_answerability": "supported",
        "expected_evidence_ids": ["E1"], "required_terms": ["0.2", "432 helicoid III"],
        "expected_fact_values": ["0.2"], "forbidden_terms": ["0.44", "0.43"],
    },
    {
        "case_id": "train_helicoid_missing_quantum_yield", "split": "train",
        "chunk_ids": ["chunk_f66ed5bdcb39ebf5"],
        "question": "该 432 helicoid III 的荧光量子产率是多少？",
        "task_type": "optical_property", "expected_answerability": "insufficient",
        "expected_evidence_ids": ["E1"], "required_terms": ["量子产率"],
        "expected_fact_values": [], "forbidden_terms": ["%", "0.2%"],
    },
    {
        "case_id": "train_ml_sampling", "split": "train",
        "chunk_ids": ["chunk_ecca662d2b678410"],
        "question": "银纳米颗粒微流控平台在切换到 DNN 预测前使用了什么优化方法，并采样了多少个条件？",
        "task_type": "automation_ml", "expected_answerability": "supported",
        "expected_evidence_ids": ["E1"],
        "required_terms": ["Gaussian process", "Bayesian optimization", "120"],
        "expected_fact_values": ["120"], "forbidden_terms": ["200 conditions"],
    },
    {
        "case_id": "train_ml_missing_ph", "split": "train",
        "chunk_ids": ["chunk_ecca662d2b678410"],
        "question": "该银纳米颗粒优化实验使用的溶液 pH 精确值是多少？",
        "task_type": "synthesis_conditions", "expected_answerability": "insufficient",
        "expected_evidence_ids": ["E1"], "required_terms": ["pH"],
        "expected_fact_values": [], "forbidden_terms": ["pH 7", "pH=7"],
    },
    {
        "case_id": "dev_gold_nanorod_recipe", "split": "dev",
        "chunk_ids": ["chunk_06adfaffe7a96c1d"],
        "question": "文中台式金纳米棒生长液包含哪些主要试剂，反应温度是多少？",
        "task_type": "synthesis_conditions", "expected_answerability": "supported",
        "expected_evidence_ids": ["E1"],
        "required_terms": ["CTAB", "AgNO", "HAuCl", "ascorbic acid", "30"],
        "expected_fact_values": ["0.2 M", "0.004 M", "0.001 M", "30"],
        "forbidden_terms": ["60 °C"],
    },
    {
        "case_id": "dev_gold_nanorod_missing_zeta", "split": "dev",
        "chunk_ids": ["chunk_06adfaffe7a96c1d"],
        "question": "该批金纳米棒的 ζ 电位是多少？",
        "task_type": "structure_morphology", "expected_answerability": "insufficient",
        "expected_evidence_ids": ["E1"], "required_terms": ["ζ 电位"],
        "expected_fact_values": [], "forbidden_terms": ["mV"],
    },
    {
        "case_id": "test_chiral_np_gfactors", "split": "test",
        "chunk_ids": ["chunk_8f963a40727007df"],
        "question": "L-P+NPs 与 D-P−NPs 各自达到的 g-factor 是多少？",
        "task_type": "optical_property", "expected_answerability": "supported",
        "expected_evidence_ids": ["E1"], "required_terms": ["0.44", "0.43"],
        "expected_fact_values": ["0.44", "0.43"], "forbidden_terms": ["0.2"],
    },
    {
        "case_id": "test_chiral_np_missing_yield", "split": "test",
        "chunk_ids": ["chunk_8f963a40727007df"],
        "question": "L-P+NPs 的分离产率是多少？",
        "task_type": "synthesis_conditions", "expected_answerability": "insufficient",
        "expected_evidence_ids": ["E1"], "required_terms": ["产率"],
        "expected_fact_values": [], "forbidden_terms": ["94.5%", "100%"],
    },
]


def fetch_chunk(connection: sqlite3.Connection, chunk_id: str) -> dict:
    row = connection.execute(
        """SELECT c.chunk_id, c.text_clean, c.section_path_json, c.page_start, c.page_end,
                  d.title, d.doi, d.context_id, d.document_role
           FROM chunks AS c JOIN documents AS d ON d.document_id=c.document_id
           WHERE c.chunk_id=?""",
        (chunk_id,),
    ).fetchone()
    if row is None:
        raise KeyError(f"Chunk not found in current database: {chunk_id}")
    return {
        "chunk_id": row["chunk_id"], "title": row["title"], "doi": row["doi"],
        "context_id": row["context_id"], "document_role": row["document_role"],
        "section_path": json.loads(row["section_path_json"]),
        "page_start": row["page_start"], "page_end": row["page_end"],
        "text": row["text_clean"],
    }


def main() -> None:
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    records = []
    try:
        for spec in CASE_SPECS:
            record = dict(spec)
            evidence = []
            for index, chunk_id in enumerate(record.pop("chunk_ids"), start=1):
                item = fetch_chunk(connection, chunk_id)
                item["evidence_id"] = f"E{index}"
                evidence.append(item)
            record["evidence"] = evidence
            record["allowed_evidence_ids"] = [item["evidence_id"] for item in evidence]
            record["source_context_ids"] = sorted({item["context_id"] for item in evidence})
            records.append(record)
    finally:
        connection.close()

    context_splits: dict[str, set[str]] = {}
    for record in records:
        for context_id in record["source_context_ids"]:
            context_splits.setdefault(context_id, set()).add(record["split"])
    leaks = {key: sorted(value) for key, value in context_splits.items() if len(value) > 1}
    if leaks:
        raise ValueError(f"DOI/context leakage across splits: {leaks}")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    manifest = {
        "dataset_id": "nano-seedset-v0.1",
        "source_database": str(DB_PATH.resolve()),
        "case_count": len(records),
        "split_counts": {
            split: sum(record["split"] == split for record in records)
            for split in ("train", "dev", "test")
        },
        "context_leakage": leaks,
        "label_status": "seed_labels_require_domain_expert_review_before_publication",
        "output": str(OUTPUT_PATH.resolve()),
    }
    (OUTPUT_DIR / "nano_seedset_v0.1.manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
