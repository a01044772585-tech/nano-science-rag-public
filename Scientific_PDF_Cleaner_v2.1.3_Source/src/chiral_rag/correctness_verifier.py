"""Independent factual-correctness verifier used after answer generation."""
from __future__ import annotations
from .runtime_audit import deepseek_open

import json
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from .agentic_llm import _call_json
from .generator import DEFAULT_BASE_URL
from .content_quality import CONTENT_PROMPT, answer_inventory, normalize_content_review


CORRECTNESS_PROMPT_ID = "nano-post-answer-correctness-v0.1"
CORRECTNESS_PROMPT_PATH = Path("data/prompt_optimization/correctness_prompt/active.json")
CORRECTNESS_PROMPT = """你是纳米科学RAG的独立正确性终审器，不负责生成答案。
依据问题、最终候选答案以及同一检索上下文的正文/SI证据，判断答案的实质内容是否正确。
逐项核对材料/样品、数值、单位、范围、实验阶段、条件、列表完整性、比较关系和因果关系。
先确认问题所指的具体样品、平台、步骤和实验阶段；证据若只支持同论文中的另一对象/阶段，必须判 incorrect。
真假题必须核对开头结论与后文是否一致；问题要求列表或典型值时，遗漏、答成另一组数值或只给局部结果必须判 incorrect。
如果题干写“以下哪项/which of the following”却未提供选项，必须判 uncertain，不得自行补造选项。
不能因为答案流畅、常见或引用格式正确就判正确；证据不足以确认时必须判 uncertain。
完整性相对于用户明确要求和论文实际工艺判断。不要因用户未询问的产率、作者元数据、额外干燥或论文未设定的验收指标而降低 verdict；多个同 DOI/context 切块可以联合支持一个完整步骤。
evidence_role 只是召回来源标签；依据原文核对目标材料、样品与条件，不得因类比通道标签拒绝直接相关证据，也不得把 direct 标签当成事实已被证明。若答案把其他材料或场景的结果写成目标体系既定事实，必须判 incorrect。
如果答案错误或不确定，生成一个只针对缺失/错误核心事实的 repair_query。
confidence 表示你对 verdict 的把握，范围0到1；只有证据逐项直接明确、无冲突时才允许大于等于0.90。
不得使用模型记忆，不得输出内部推理。只输出JSON：
{"verdict":"correct|incorrect|uncertain","confidence":0.0,"reason":"简短、可审计理由","repair_query":"定向检索式或空字符串","prompt_id":"nano-post-answer-correctness-v0.1"}
"""


def load_correctness_prompt(project_root: str | Path | None) -> tuple[str, str]:
    if project_root is None:
        return CORRECTNESS_PROMPT_ID, CORRECTNESS_PROMPT
    path = Path(project_root) / CORRECTNESS_PROMPT_PATH
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            prompt_id = str(payload.get("prompt_id") or "").strip()
            prompt = str(payload.get("system_prompt") or "").strip()
            if prompt_id and prompt:
                return prompt_id, prompt
        except (OSError, ValueError, TypeError):
            pass
    return CORRECTNESS_PROMPT_ID, CORRECTNESS_PROMPT


def _input(question: str, generated: Mapping[str, Any], evidence: Sequence[Mapping[str, Any]]) -> str:
    structured = generated.get("structured_response") or {}
    evidence_rows = [{
        "evidence_id": f"E{index}", "doi": item.get("doi"),
        "document_role": item.get("document_role"), "section_path": item.get("section_path"),
        "evidence_role": item.get("evidence_role"),
        "retrieval_lanes": item.get("retrieval_lanes"),
        "text": item.get("text_clean") or item.get("text") or "",
    } for index, item in enumerate(evidence, 1)]
    return json.dumps({"question": question, "candidate_answer": generated.get("text") or structured.get("answer"),
                       "task_contract": generated.get('task_contract'),
                       **answer_inventory(question, generated),
                       "claims": structured.get("claims") or [], "evidence": evidence_rows}, ensure_ascii=False)


def verify_answer_correctness(
    question: str, generated: Mapping[str, Any], evidence: Sequence[Mapping[str, Any]], *,
    api_key: str, base_url: str = DEFAULT_BASE_URL, timeout: int = 120,
    opener=None, project_root: str | Path | None = None,
) -> dict[str, Any]:
    prompt_id, prompt = load_correctness_prompt(project_root)
    prompt += "\n补充执行规则：evidence_role 只表示检索来源，事实支持性须按原文核对材料、样品和条件，不能由通道标签决定。"
    prompt += CONTENT_PROMPT
    prompt += '\n凡 formula=incorrect，必须给 formula_conflict 对象，含 answer_quote（该答案单元连续原文）、source_quote（证据连续原文）、evidence_id、error_kind（numeric/unit/sample/definition/other）、answer_value、source_value。数值错误必须先统一单位比较，25 μL 与25 μL不能判数值不一致；同篇不同样品要按样品与阶段核对。缺少参数或公式解析不清只能 uncertain，不能直接称公式错误。任务约束以 task_contract.original_question 为准，待验证方案不因未保证成功而判事实错误。'
    kwargs = {"opener": opener or deepseek_open}
    parsed, meta = _call_json(prompt, _input(question, generated, evidence), api_key=api_key,
                              base_url=base_url, timeout=timeout, max_tokens=12000, **kwargs)
    content = normalize_content_review(parsed.get('content_review'), answer_inventory(question, generated), len(evidence), evidence=evidence)
    verdict = str(parsed.get("verdict") or "uncertain").lower()
    if verdict not in {"correct", "incorrect", "uncertain"}:
        verdict = "uncertain"
    if content['hard_errors']:
        verdict = 'incorrect'
    elif verdict == 'correct' and (not content['complete']
            or any(u[f] == 'uncertain' for u in content['units'] for f in ('mixing','formula'))
            or any(r['status'] != 'answered' for r in content['requirements'])):
        verdict = 'uncertain'
    try:
        confidence = min(1.0, max(0.0, float(parsed.get("confidence") or 0.0)))
    except (TypeError, ValueError):
        confidence = 0.0
    return {
        "verdict": verdict, "confidence": confidence,
        "reason": str(parsed.get("reason") or "").strip(),
        "repair_query": str(parsed.get("repair_query") or "").strip(),
        "prompt_id": prompt_id, "llm_called": True, **meta,
        "content_review": content,
    }
