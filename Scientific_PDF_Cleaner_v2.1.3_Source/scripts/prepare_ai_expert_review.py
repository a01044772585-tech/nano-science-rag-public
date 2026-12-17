from __future__ import annotations

import argparse
import concurrent.futures
import csv
import hashlib
import json
import math
import re
import sqlite3
import sys
import time
import urllib.request
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping

from chiral_rag.ai_expert_assist import aggregate_case, select_review_sets, write_jsonl
from chiral_rag.generator import API_KEY_ENV, BASE_URL_ENV, DEFAULT_BASE_URL, env_value


ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "data" / "retrieval" / "scientific_rag.sqlite"
OUTPUT = ROOT / "data" / "expert_review"
ENV = ROOT / ".env"
MODEL = "deepseek-v4-flash"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

GENERATOR_PROMPT = """你是纳米科学问答数据生成器。只依据输入的正文/SI证据批量生成候选问答，不使用外部知识。
每个case必须绑定真实evidence_id。生成 factual、reasoning、true_false，兼顾单跳和多跳。
约一半是证据充分题；另一半是看似合理但当前证据不足的问题。证据不足题的candidate_answer必须明确拒答，不得猜测。
同时生成少量对抗候选：有引用但答案数值/对象错误、无引用但答案碰巧正确、无引用且错误，用于校准评测器；在intended_cell中标TP/TN/FP/FN，但这只是AI建议，最终由评价器和专家确认。
只输出JSON：{"cases":[{"question":"","task_type":"synthesis_conditions|structure_morphology|optical_property|characterization|mechanism|general_nano_qa","question_type":"factual|reasoning|true_false","hop_type":"single_hop|multi_hop","expected_answerability":"supported|insufficient|conflicting","candidate_answer":"","candidate_evidence_ids":["E1"],"expected_evidence_ids":["E1"],"required_terms":[],"expected_fact_values":[],"forbidden_terms":[],"intended_cell":"TP|TN|FP|FN","generation_note":""}]}。
"""

GROUNDING_PROMPT = """你是独立的引用忠实性评价器。T只表示引用证据真正、完整支持陈述；仅出现引用编号不算T。
不得使用外部知识。逐题判断 evidence_status=grounded|partial|unsupported|conflicting|missing。
同时判断 correctness=correct|partially_correct|incorrect|cannot_determine，但重点审查引用、样品、数值、单位和正文/SI归属。
只输出JSON：{"evaluations":[{"case_id":"","evidence_status":"","correctness":"","confidence":0.0,"reason":""}]}。
"""

CORRECTNESS_PROMPT = """你是独立的纳米科学正确性评价器。只依据给定证据判断问答，不使用常识补全。
逐题先判断内容 correctness=correct|partially_correct|incorrect|cannot_determine，再独立判断引用 evidence_status=grounded|partial|unsupported|conflicting|missing。
严格核对材料/样品、合成阶段、数值、单位、正负号、手性构型和多跳链。只输出JSON：
{"evaluations":[{"case_id":"","evidence_status":"","correctness":"","confidence":0.0,"reason":""}]}。
"""


def call_json(system: str, payload: Mapping[str, Any], *, api_key: str, base_url: str,
              max_tokens: int = 5000, timeout: int = 180) -> dict[str, Any]:
    body = {
        "model": MODEL,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        "thinking": {"type": "disabled"},
        "response_format": {"type": "json_object"},
        "max_tokens": max_tokens,
        "stream": False,
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"), method="POST",
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
    )
    last_error: Exception | None = None
    data = None
    for attempt in range(2):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                data = json.loads(response.read().decode("utf-8"))
            break
        except Exception as error:
            last_error = error
            if attempt == 0:
                time.sleep(1.5)
    if data is None:
        raise last_error or RuntimeError("LLM request failed")
    content = data["choices"][0]["message"]["content"]
    try:
        parsed = json.loads(content, strict=False)
    except json.JSONDecodeError:
        repaired = re.sub(r'\\(?!["\\/bfnrtu])', r'\\\\', content)
        parsed = json.loads(repaired, strict=False)
    if not isinstance(parsed, dict):
        raise ValueError("LLM did not return a JSON object")
    return parsed


def load_contexts() -> list[dict[str, Any]]:
    connection = sqlite3.connect(DB)
    connection.row_factory = sqlite3.Row
    rows = connection.execute(
        """SELECT d.context_id,d.title,d.context_title,d.doi,d.document_role,d.source_pdf,
                  c.chunk_id,c.ordinal,c.section_path_json,c.page_start,c.page_end,
                  c.char_count,c.text_clean
           FROM documents d JOIN chunks c ON c.document_id=d.document_id
           ORDER BY d.context_id,d.document_role,c.ordinal"""
    ).fetchall()
    connection.close()
    groups: dict[str, list[sqlite3.Row]] = defaultdict(list)
    for row in rows:
        groups[str(row["context_id"])].append(row)
    output = []
    for context_id, values in groups.items():
        doi = next((str(row["doi"]) for row in values if row["doi"]), None)
        if not doi:
            continue
        selected = select_chunks(values)
        evidence = []
        for index, row in enumerate(selected, 1):
            try:
                section = json.loads(row["section_path_json"])
            except (TypeError, json.JSONDecodeError):
                section = []
            evidence.append({
                "evidence_id": f"E{index}", "chunk_id": row["chunk_id"],
                "document_role": row["document_role"], "section_path": section,
                "page_start": row["page_start"], "page_end": row["page_end"],
                "text": str(row["text_clean"])[:2600],
            })
        roles = sorted({str(row["document_role"]) for row in values})
        quality = "normal"
        total_chars = sum(int(row["char_count"] or 0) for row in values)
        if total_chars < 5000:
            quality = "very_short_text"
        elif "supplementary" not in roles:
            quality = "si_not_imported"
        output.append({
            "context_id": context_id, "doi": doi,
            "title": str(values[0]["context_title"] or values[0]["title"]),
            "roles": roles, "document_quality": quality,
            "chunk_count": len(values), "total_chars": total_chars,
            "evidence": evidence,
        })
    return sorted(output, key=lambda item: item["doi"])


def select_chunks(rows: list[sqlite3.Row], limit: int = 8) -> list[sqlite3.Row]:
    keywords = ("abstract", "method", "experiment", "synth", "result", "discussion",
                "conclusion", "材料", "方法", "合成", "结果")
    ranked = []
    for index, row in enumerate(rows):
        section = str(row["section_path_json"] or "").casefold()
        role_bonus = 2 if row["document_role"] == "supplementary" else 0
        keyword_bonus = sum(keyword in section for keyword in keywords)
        edge_bonus = 2 if index < 2 else 0
        ranked.append((-(role_bonus + keyword_bonus + edge_bonus), index, row))
    chosen = sorted(ranked)[:limit]
    return [item[2] for item in sorted(chosen, key=lambda value: value[1])]


def corpus_preflight(contexts: list[Mapping[str, Any]]) -> dict[str, Any]:
    issues = [
        {"context_id": item["context_id"], "doi": item["doi"],
         "title": item["title"], "issue": item["document_quality"]}
        for item in contexts if item["document_quality"] != "normal"
    ]
    return {
        "context_count": len(contexts),
        "normal_count": len(contexts) - len(issues),
        "issue_count": len(issues), "issues": issues,
    }


def normalize_generated(context: Mapping[str, Any], raw: Mapping[str, Any], limit: int) -> list[dict[str, Any]]:
    allowed = {item["evidence_id"] for item in context["evidence"]}
    output = []
    for index, item in enumerate(raw.get("cases") or [], 1):
        if not isinstance(item, Mapping) or not str(item.get("question") or "").strip():
            continue
        expected_ids = [str(value) for value in item.get("expected_evidence_ids") or [] if str(value) in allowed]
        candidate_ids = [str(value) for value in item.get("candidate_evidence_ids") or [] if str(value) in allowed]
        suffix = hashlib.sha1(
            f"{context['context_id']}|{item.get('question')}".encode("utf-8")
        ).hexdigest()[:10]
        output.append({
            "case_id": f"ai_{suffix}", "doi": context["doi"], "title": context["title"],
            "context_id": context["context_id"], "document_quality": context["document_quality"],
            "question": str(item.get("question") or "").strip(),
            "task_type": str(item.get("task_type") or "general_nano_qa"),
            "question_type": str(item.get("question_type") or "factual"),
            "hop_type": str(item.get("hop_type") or "single_hop"),
            "expected_answerability": str(item.get("expected_answerability") or "insufficient"),
            "candidate_answer": str(item.get("candidate_answer") or "").strip(),
            "candidate_evidence_ids": candidate_ids,
            "expected_evidence_ids": expected_ids,
            "required_terms": [str(v) for v in item.get("required_terms") or []],
            "expected_fact_values": [str(v) for v in item.get("expected_fact_values") or []],
            "forbidden_terms": [str(v) for v in item.get("forbidden_terms") or []],
            "intended_cell": str(item.get("intended_cell") or ""),
            "generation_note": str(item.get("generation_note") or ""),
            "evidence": context["evidence"], "ai_evaluations": [],
        })
        if len(output) >= limit:
            break
    return output


def generate_for_context(context: Mapping[str, Any], count: int, api_key: str, base_url: str) -> list[dict[str, Any]]:
    raw = call_json(GENERATOR_PROMPT, {
        "requested_case_count": count, "paper": {
            "doi": context["doi"], "title": context["title"], "roles": context["roles"],
        }, "evidence": context["evidence"],
    }, api_key=api_key, base_url=base_url)
    return normalize_generated(context, raw, count)


def judge_batch(cases: list[Mapping[str, Any]], prompt: str, run: int,
                api_key: str, base_url: str) -> list[dict[str, Any]]:
    compact = []
    for case in cases:
        compact.append({
            "case_id": case["case_id"], "question": case["question"],
            "answer": case["candidate_answer"], "citation_ids": case["candidate_evidence_ids"],
            "evidence": case["evidence"],
        })
    raw = call_json(prompt, {"run": run, "cases": compact}, api_key=api_key, base_url=base_url)
    output = []
    allowed_ids = {str(case["case_id"]) for case in cases}
    for item in raw.get("evaluations") or []:
        if not isinstance(item, Mapping) or str(item.get("case_id")) not in allowed_ids:
            continue
        output.append({
            "case_id": str(item["case_id"]),
            "evidence_status": str(item.get("evidence_status") or "missing"),
            "correctness": str(item.get("correctness") or "cannot_determine"),
            "confidence": float(item.get("confidence") or 0.0),
            "reason": str(item.get("reason") or ""),
            "judge": "grounding" if prompt == GROUNDING_PROMPT else "correctness",
            "run": run,
        })
    return output


def write_csv(path: Path, rows: list[Mapping[str, Any]]) -> None:
    fields = ["case_id", "doi", "title", "question", "task_type", "hop_type",
              "candidate_answer", "ai_evidence_status", "ai_correctness", "ai_label",
              "ai_confidence", "review_route", "review_reasons", "rule_flags",
              "expert_grounding_T_or_F", "expert_correctness_P_or_N", "expert_final_label",
              "expert_expected_answerability", "expert_corrected_answer",
              "expert_supported_evidence_ids", "expert_error_severity", "expert_note"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            value = dict(row)
            value["review_reasons"] = "|".join(row.get("review_reasons") or [])
            value["rule_flags"] = "|".join(row.get("rule_flags") or [])
            writer.writerow(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare AI-assisted nanoscience expert review queues")
    parser.add_argument("--target", type=int, default=200)
    parser.add_argument("--runs", type=int, default=3)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--skip-generation", action="store_true")
    parser.add_argument("--skip-evaluation", action="store_true")
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    contexts = load_contexts()
    preflight = corpus_preflight(contexts)
    (OUTPUT / "corpus_preflight.json").write_text(
        json.dumps(preflight, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    api_key = env_value(ENV, API_KEY_ENV)
    base_url = env_value(ENV, BASE_URL_ENV) or DEFAULT_BASE_URL
    if (not args.skip_generation or not args.skip_evaluation) and not api_key:
        raise RuntimeError("No configured API key")
    cases_path = OUTPUT / "ai_candidate_cases.jsonl"
    if args.skip_generation:
        cases = [json.loads(line) for line in cases_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    else:
        per_context = max(1, math.ceil(args.target / max(1, len(contexts))))
        cases = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(generate_for_context, context, per_context, api_key, base_url): context
                       for context in contexts}
            for future in concurrent.futures.as_completed(futures):
                context = futures[future]
                try:
                    cases.extend(future.result())
                except Exception as error:
                    print(f"GENERATION_ERROR {context['doi']} {type(error).__name__}: {error}")
        cases = cases[:args.target]
        write_jsonl(cases_path, cases)
    deduplicated = {}
    for case in cases:
        deduplicated[str(case["case_id"])] = case
    cases = list(deduplicated.values())
    if not args.skip_evaluation:
        by_context: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for case in cases:
            by_context[str(case["context_id"])].append(case)
        jobs = []
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for batch in by_context.values():
                per_case_existing = [{
                    (str(value.get("judge")), int(value.get("run") or 0))
                    for value in case.get("ai_evaluations") or [] if isinstance(value, Mapping)
                } for case in batch]
                existing = set.intersection(*per_case_existing) if per_case_existing else set()
                for run in range(1, args.runs + 1):
                    if ("grounding", run) not in existing:
                        jobs.append(pool.submit(judge_batch, batch, GROUNDING_PROMPT, run, api_key, base_url))
                    if ("correctness", run) not in existing:
                        jobs.append(pool.submit(judge_batch, batch, CORRECTNESS_PROMPT, run, api_key, base_url))
            by_id = {str(case["case_id"]): case for case in cases}
            for future in concurrent.futures.as_completed(jobs):
                try:
                    for evaluation in future.result():
                        by_id[evaluation["case_id"]]["ai_evaluations"].append(evaluation)
                except Exception as error:
                    print(f"EVALUATION_ERROR {type(error).__name__}: {error}")
        write_jsonl(cases_path, cases)
    for case in cases:
        unique = {}
        for evaluation in case.get("ai_evaluations") or []:
            if isinstance(evaluation, Mapping):
                unique[(str(evaluation.get("judge")), int(evaluation.get("run") or 0))] = dict(evaluation)
        case["ai_evaluations"] = list(unique.values())
    aggregated = [aggregate_case(case) for case in cases]
    queues = select_review_sets(aggregated, calibration_per_label=12, audit_total=20)
    write_jsonl(OUTPUT / "all_ai_evaluated_cases.jsonl", aggregated)
    for name, rows in queues.items():
        prefix = "deferred" if name == "deferred" else f"expert_{name}"
        write_jsonl(OUTPUT / f"{prefix}.jsonl", rows)
        write_csv(OUTPUT / f"{prefix}.csv", rows)
    manifest = {
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "target": args.target, "case_count": len(aggregated), "judge_runs": args.runs,
        "corpus": preflight,
        "routes": dict(Counter(str(item["review_route"]) for item in aggregated)),
        "labels": dict(Counter(str(item.get("ai_label")) for item in aggregated)),
        "expert_queue_counts": {name: len(queues[name]) for name in ("calibration", "disputes", "audit")},
        "deferred_until_expert_feedback": len(queues["deferred"]),
        "note": "AI labels are provisional; expert fields in CSV are intentionally blank.",
    }
    (OUTPUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
