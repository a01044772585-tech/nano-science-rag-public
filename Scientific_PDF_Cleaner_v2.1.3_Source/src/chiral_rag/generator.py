from __future__ import annotations
from .runtime_audit import deepseek_open

import json
import os
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from .nano_prompt import (
    HUMAN_PROMPT_ID, active_system_prompt, human_system_prompt, task_scope_for,
)
from .synthesis_extraction import synthesis_prompt_addendum
from .synthesis_design import design_completeness, design_prompt_addendum
from .question_taxonomy import infer_hop_type, infer_question_type
from .prompt_family import compose_prompt_family


DEFAULT_BASE_URL = "https://api.deepseek.com"
API_KEY_ENV = "DEEPSEEK_API_KEY"
BASE_URL_ENV = "DEEPSEEK_BASE_URL"


@dataclass(frozen=True)
class GenerationProfile:
    id: str
    label: str
    description: str
    model: str
    thinking: bool
    reasoning_effort: str | None
    max_tokens: int
    input_usd_per_million: float
    output_usd_per_million: float

    def public_dict(self) -> dict[str, Any]:
        value = asdict(self)
        value.pop("input_usd_per_million")
        value.pop("output_usd_per_million")
        return value


GENERATION_PROFILES: dict[str, GenerationProfile] = {
    "fast": GenerationProfile(
        id="fast", label="快速（默认）",
        description="V4 Flash 非思考；适合证据明确的常规问答，速度和成本最低。",
        model="deepseek-v4-flash", thinking=False, reasoning_effort=None,
        max_tokens=2400, input_usd_per_million=0.30, output_usd_per_million=1.20,
    ),
    "deep": GenerationProfile(
        id="deep", label="深入",
        description="V4 Flash 思考模式；适合多证据归纳、比较和机理分析。",
        model="deepseek-v4-flash", thinking=True, reasoning_effort="high",
        max_tokens=4200, input_usd_per_million=0.30, output_usd_per_million=1.20,
    ),
    "expert": GenerationProfile(
        id="expert", label="专家",
        description="V4 Pro 最大思考强度；用于最难的问题，耗时与费用更高。",
        model="deepseek-v4-pro", thinking=True, reasoning_effort="max",
        max_tokens=7000, input_usd_per_million=1.32, output_usd_per_million=3.96,
    ),
}


class DeepSeekError(RuntimeError):
    pass


RESEARCH_FINAL_PROMPT_ID = "nano-research-final-v2"
RESEARCH_FINAL_PROMPT = """你是科研方案成文者。只使用输入中修订后的候选和可追溯来源，输出至多3个机制不同的方案；不足3个不要凑数。
每个方案固定包含：1研究假说；2最近已有工作、具体差异、查新范围和状态；3原文依据、图谱关联、新推断分别列出；4其他可能原因；5最小验证方案（对照、预测、主要混淆、否定条件）；6执行条件与未核实缺口。
如果用户目标是合成、制备或种子生长，正文的核心必须是可讨论的合成路线，而不是把验证实验当作路线：先明确推荐种子/起始材料和选择理由，再按时间顺序给出成核或种子准备、生长液准备、加料与生长、终止、纯化和表征阶段；每阶段写操作、已有证据支持的关键参数、参数未知时的待核实项，以及观察到何种现象时继续、停机或改走备选路线。不得用“按某文献配方”代替步骤。minimum_validation只用于路线完成后的关键对照和成败判据。
外部查新未完成必须写“仅完成本地库核查/外部查新未完成”。修订后旧查新失效时写“修订后待查新”。不得编造数值，不得创建输入中不存在的ER_/RP_/HYP_编号。只输出JSON：
{"proposals":[{"hypothesis_id":"HYP_...","title":"","research_hypothesis":"","recommended_route":{"starting_material":"","selection_reason":"","route_summary":"","stages":[{"stage":"","operation":"","critical_parameters":[],"continue_if":"","stop_or_branch_if":""}],"critical_variables":[],"alternative_route":""},"existing_work_and_difference":{"closest_work":"","difference":"","search_scope":"","status":""},"evidence_and_inference":{"source_evidence_ids":[],"graph_path_ids":[],"new_inference":""},"competing_explanations":[],"minimum_validation":{"experiment_or_computation":"","controls":[],"predictions":[],"confounders":[],"falsification_conditions":[]},"execution_conditions":[],"unresolved_gaps":[],"priority_reason":""}],"global_status":{"external_prior_art":"","unexplored_scope":[],"degradation":{}},"prompt_id":"nano-research-final-v2"}
"""


def load_env(path: str | Path) -> None:
    source = Path(path)
    if not source.exists():
        return
    for raw in source.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip())


def env_value(path: str | Path, key: str) -> str:
    source = Path(path)
    if source.exists():
        for raw in source.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            current_key, value = line.split("=", 1)
            if current_key.strip() == key:
                return value.strip()
    return os.getenv(key, "").strip()


def save_env_value(path: str | Path, key: str, value: str) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    lines = target.read_text(encoding="utf-8-sig").splitlines() if target.exists() else []
    replacement = f"{key}={value}"
    output: list[str] = []
    replaced = False
    for line in lines:
        is_target = (
            not line.lstrip().startswith("#") and "=" in line
            and line.split("=", 1)[0].strip() == key
        )
        if is_target:
            if not replaced:
                output.append(replacement)
                replaced = True
        else:
            output.append(line)
    if not replaced:
        if output and output[-1].strip():
            output.append("")
        output.append(replacement)
    content = "\n".join(output).rstrip() + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", newline="\n", delete=False, dir=target.parent,
        prefix=f".{target.name}.", suffix=".tmp",
    ) as handle:
        handle.write(content)
        temporary = Path(handle.name)
    temporary.replace(target)
    os.environ[key] = value


def _field(item: Mapping[str, Any] | Any, name: str, default: Any = None) -> Any:
    if isinstance(item, Mapping):
        return item.get(name, default)
    return getattr(item, name, default)


def _compact_reviewer_feedback(value: Mapping[str, Any] | None) -> dict[str, Any]:
    """Remove prompt-sized diagnostic payloads before handing feedback to Answer.

    The evidence itself is already rendered below.  Repeating the auditor's full
    input (which contains the same evidence) can more than double the prompt and
    makes a provider token-limit failure look like a scientific answer failure.
    """
    feedback = dict(value or {})
    handoff = feedback.get("evidence_llm_handoff")
    if isinstance(handoff, Mapping):
        feedback["evidence_llm_handoff"] = {
            key: item for key, item in handoff.items()
            if key not in {"audit_input", "raw_evidence", "evidence"}
        }
    return feedback


def evidence_prompt(
    question: str, evidence: Sequence[Mapping[str, Any] | Any],
    reviewer_feedback: Mapping[str, Any] | None = None,
) -> str:
    from .graph_read_contract import provenance_for_prompt
    blocks: list[str] = []
    for index, item in enumerate(evidence, start=1):
        page_start = _field(item, "page_start")
        page_end = _field(item, "page_end")
        if page_start and page_end and page_start != page_end:
            page = f"pp.{page_start}-{page_end}"
        elif page_start:
            page = f"p.{page_start}"
        else:
            page = "page unknown"
        section_path = _field(item, "section_path", []) or []
        section = " > ".join(str(part) for part in section_path) or "Unsectioned"
        title = str(_field(item, "title", "Untitled source"))
        context_title = str(_field(item, "context_title", title))
        doi = str(_field(item, "doi", "unknown"))
        role = "SI" if _field(item, "document_role", "main") == "supplementary" else "MAIN"
        evidence_role = str(_field(item, "evidence_role", "direct_candidate"))
        query_provenance = _field(item, "query_provenance", []) or []
        transfer_note = "; ".join(
            str(source.get("transfer_basis") or source.get("purpose") or "").strip()
            for source in query_provenance if isinstance(source, Mapping)
            and str(source.get("lane") or "") in {"conceptual_bridge", "analogical"}
            and str(source.get("transfer_basis") or source.get("purpose") or "").strip()
        )
        text = str(_field(item, "text_clean", _field(item, "text", ""))).strip()
        blocks.append(
            f"[E{index}] CONTEXT_TITLE: {context_title}\nDOI: {doi}\nSOURCE_ROLE: {role}\n"
            f"EVIDENCE_ROLE: {evidence_role}\nTRANSFER_NOTE: {transfer_note or 'none'}\n"
            f"DOCUMENT_TITLE: {title}\nSECTION: {section}\nPAGE: {page}\nTEXT:\n{text}"
            + '\nSOURCE_BOUNDARY: ' + json.dumps({k:_field(item,k) for k in (
                'route_packet_id','source_branch_hint','branch_assignment','source_ordinal','packet_budget_omitted','source_quality_flags')}, ensure_ascii=False)
            + '\nGRAPH_PATHS (retrieval metadata, not evidence): ' + json.dumps(
                provenance_for_prompt(_field(item, 'graph_provenance', [])), ensure_ascii=False)
        )
    joined = "\n\n---\n\n".join(blocks)
    feedback_payload = _compact_reviewer_feedback(reviewer_feedback)
    contract = feedback_payload.get("task_contract") if isinstance(feedback_payload.get("task_contract"), Mapping) else {}
    inferred_task_type, task_scope = task_scope_for(question)
    task_type = str(contract.get("task_type") or inferred_task_type)
    question_type = str(contract.get("question_type") or infer_question_type(question))
    hop_type = str(contract.get("hop_type") or infer_hop_type(question))
    synthesis_addendum = (
        design_prompt_addendum() if task_type == "synthesis_design"
        else synthesis_prompt_addendum() if task_type == "synthesis_conditions" else ""
    )
    feedback = ""
    if feedback_payload:
        feedback = (
            "\n上一版草稿的独立核验反馈（只用于纠正内容或证据编号，不是新证据）：\n"
            + json.dumps(feedback_payload, ensure_ascii=False)
            + "\n必须针对这些问题重新核对证据后完整生成，不得照抄错误草稿。\n"
        )
    return f"""用户问题：{question}

自动识别任务类型：{task_type}
问题类型：{question_type}
推理跳数：{hop_type}
本题任务范围：{task_scope}
{synthesis_addendum}

以下证据来自 BM25 + 向量检索、RRF 融合、Cross Encoder 重排，以及必要时的同 DOI/context 实验章节补全。证据编号仅限 [E1] 到 [E{len(blocks)}]。
文献包不等于同一样品：正文与SI必须核对样品名、实验分支、步骤编号和表格注释。不得把同篇不同对照组或不同论文的计量拼接成原样配方。归属不清时分别列条件并说明歧义。候选路线并列呈现，不必强选唯一正确方案。packet_budget_omitted>0 表示本次输入被预算裁剪，不能据此断言文献或数据库没有缺失步骤。跨论文适配只能单列待验证假设。
source_quality_flags 非空，或遇到明显损坏的数学/OCR文本时，不得把异常符号解释成确定的正负号、温度、用量或上下限；相关字段标为原始PDF待核对，其他清楚的步骤仍可分别列出。

{joined}
{feedback}

任务：先判断证据是否足以回答，再以严格 JSON 输出最终结果。严格遵守：
1. 只能依据上述证据作答，不得用记忆补充事实，不得编造论文标题、作者、结论或参考文献。
2. 把答案拆成最小可验证 claim；每个 claim 必须列出直接支持它的 evidence_ids，如 ["E1"]。不得引用不存在的编号。
3. 保留原文中的数值、单位、正负号、化学式、材料形貌、实验与模拟的区别。
4. 只有问题要求的每个核心部分都有直接证据时，answerability 才能是 "supported"。部分可答仍须标为 "insufficient"，并把缺失项写入 missing_information。
4a. “核心部分”只能来自用户明确要求和文献实际采用的工艺。不得把用户未要求的产率、作者元数据、额外干燥步骤或论文未定义的形貌验收阈值擅自升级为核心部分。若论文以重分散结束或只规定某项验收指标，应按论文流程回答，不因不存在的额外环节判 insufficient。
5. 如果证据不足，answer 只能说明已有证据支持的部分和无法回答的部分，不得给出猜测值；若证据冲突，answerability 使用 "conflicting"。
6. DOI 相同的 MAIN 与 SI 属于同一论文上下文；可以联合引用，但不得把 SI 独有实验细节误称为正文内容。
7. 在纳米材料问题中核对材料、样品编号、形貌、尺寸、表面配体、手性构型、实验阶段和 DOI。不得拼接不同样品或不同论文的条件。
7a. EVIDENCE_ROLE 只是召回通道提示，不能当作事实支持等级；任何通道的段落都必须按原文核对材料、样品和条件，实际一致时才可直接支持目标事实。原文仅支持其他体系时，必须说明迁移依据、材料/场景差异和验证要求，不能把类比条件冒充目标体系的文献配方。TRANSFER_NOTE 是规划器的待验证检索假设，不是文献结论。
8. 合成问题区分种子、颗粒生长、手性诱导、纯化和表征；光学问题严格区分 CD、CPL、吸收、消光、g-factor 与 g_lum。
8a. 可用证据内全部操作数进行透明的单位换算或化学计量计算；必须展示公式并标注“由文献数值计算”，不得伪称原文值，也不得引入证据外常数或假设。
9. 默认使用中文，必要的英文术语可保留。
10. 不要输出推理过程，不要复述证据全文，不要输出 Markdown 代码块。
11. factual 只报告明确事实；reasoning 输出可审计 support_chain；true_false 的 truth_value 只能是 yes、no 或 insufficient。文中未提及不能判 no。
12. multi_hop 必须给出至少两个带证据的中间事实；无法形成完整证据链则 answerability=insufficient，不得伪造第二跳。
13. 只输出一个 JSON 对象，键必须符合下面模板；不得添加 JSON 外文本：
{{
  "task_type": "{task_type}",
  "question_type": "{question_type}",
  "hop_type": "{hop_type}",
  "truth_value": "yes | no | insufficient | null",
  "answerability": "supported | insufficient | conflicting",
  "answer": "面向用户的完整答案；复杂任务应详细、分层、可执行，不得无故简化",
  "claims": [
    {{"statement": "一条最小可验证结论", "evidence_ids": ["E1"]}}
  ],
  "chemical_facts": [
    {{
      "entity": "材料或样品",
      "property": "合成条件、结构、性质或表征项目",
      "value": "证据直接支持的值",
      "unit": "原文单位；没有则为 null",
      "conditions": "直接相关的限定条件；没有则为 null",
      "evidence_ids": ["E1"]
    }}
  ],
  "support_chain": [
    {{"hop": 1, "subquestion": "可审计子问题", "intermediate_fact": "证据直接支持的中间事实", "evidence_ids": ["E1"]}}
  ],
  "missing_information": ["证据中缺少的具体信息"],
  "warnings": ["必要的限定或冲突说明"]
  ,"synthesis_plan": {"{}" if task_type == "synthesis_design" else "null"}
}}

示例：若问题询问实验温度和产率，但证据只给出温度，则 answerability 必须是 "insufficient"；温度放入 claims 并引用证据，产率放入 missing_information，绝不能自行补出产率。
"""


def _safe_http_error(error: urllib.error.HTTPError) -> str:
    try:
        body = error.read(4096).decode("utf-8", errors="replace")
        parsed = json.loads(body)
        message = parsed.get("error", {}).get("message") or parsed.get("message")
        if message:
            return f"HTTP {error.code}: {message}"
    except (OSError, ValueError, AttributeError):
        pass
    return f"HTTP {error.code}: {error.reason}"


def _estimate_cost(profile: GenerationProfile, usage: Mapping[str, Any]) -> float | None:
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    if not isinstance(prompt_tokens, int) or not isinstance(completion_tokens, int):
        return None
    # Conservative upper estimate: all input tokens are charged at cache-miss price.
    return round(
        prompt_tokens * profile.input_usd_per_million / 1_000_000
        + completion_tokens * profile.output_usd_per_million / 1_000_000,
        6,
    )


def _parse_structured_answer(content: str, evidence_count: int) -> dict[str, Any]:
    try:
        text = str(content or "").strip()
        if text.startswith("```"):
            text = text.removeprefix("```json").removeprefix("```").strip()
        start = text.find("{")
        if start < 0:
            raise json.JSONDecodeError("no JSON object", text, 0)
        parsed, _ = json.JSONDecoder().raw_decode(text[start:])
    except json.JSONDecodeError as error:
        raise DeepSeekError(f"DeepSeek 未返回有效 JSON：{error}") from error
    if not isinstance(parsed, dict):
        raise DeepSeekError("DeepSeek 结构化回答不是 JSON 对象")

    answerability = str(parsed.get("answerability", "")).strip().lower()
    if answerability not in {"supported", "insufficient", "conflicting"}:
        raise DeepSeekError("DeepSeek 结构化回答缺少有效 answerability")
    answer_text = str(parsed.get("answer", "")).strip()
    if not answer_text:
        raise DeepSeekError("DeepSeek 结构化回答缺少 answer")
    raw_claims = parsed.get("claims", [])
    if not isinstance(raw_claims, list):
        raise DeepSeekError("DeepSeek 结构化回答中的 claims 不是数组")

    allowed_ids = {f"E{index}" for index in range(1, evidence_count + 1)}
    claims: list[dict[str, Any]] = []
    citation_ids: list[str] = []
    invalid_ids: list[str] = []
    validation_errors: list[str] = []
    for index, raw_claim in enumerate(raw_claims, start=1):
        if not isinstance(raw_claim, dict):
            validation_errors.append(f"claim {index} 不是对象")
            continue
        statement = str(raw_claim.get("statement", "")).strip()
        raw_ids = raw_claim.get("evidence_ids", [])
        evidence_ids = [str(item).strip() for item in raw_ids] if isinstance(raw_ids, list) else []
        if not statement:
            validation_errors.append(f"claim {index} 缺少 statement")
            continue
        if not evidence_ids:
            validation_errors.append(f"claim {index} 没有证据编号")
        for evidence_id in evidence_ids:
            if evidence_id not in allowed_ids:
                if evidence_id not in invalid_ids:
                    invalid_ids.append(evidence_id)
            elif evidence_id not in citation_ids:
                citation_ids.append(evidence_id)
        claims.append({"statement": statement, "evidence_ids": evidence_ids})
    if answerability == "supported" and not claims:
        validation_errors.append("supported 回答没有任何可验证 claim")
    task_type = str(parsed.get("task_type", "general_nano_qa")).strip() or "general_nano_qa"
    question_type = str(parsed.get("question_type", "factual")).strip().lower()
    hop_type = str(parsed.get("hop_type", "single_hop")).strip().lower()
    truth_value_raw = parsed.get("truth_value")
    truth_value = None if truth_value_raw is None else str(truth_value_raw).strip().lower()
    if question_type not in {"factual", "reasoning", "true_false"}:
        validation_errors.append("question_type 非法")
    if hop_type not in {"single_hop", "multi_hop"}:
        validation_errors.append("hop_type 非法")
    if question_type == "true_false" and truth_value not in {"yes", "no", "insufficient"}:
        validation_errors.append("是非题缺少合法 truth_value")
    raw_chain = parsed.get("support_chain", [])
    support_chain: list[dict[str, Any]] = []
    if not isinstance(raw_chain, list):
        validation_errors.append("support_chain 不是数组")
    else:
        for index, raw_step in enumerate(raw_chain, start=1):
            if not isinstance(raw_step, dict):
                validation_errors.append(f"support_chain {index} 不是对象")
                continue
            subquestion = str(raw_step.get("subquestion", "")).strip()
            intermediate_fact = str(raw_step.get("intermediate_fact", "")).strip()
            raw_step_ids = raw_step.get("evidence_ids", [])
            step_ids = [str(item).strip() for item in raw_step_ids] if isinstance(raw_step_ids, list) else []
            if not subquestion or not intermediate_fact or not step_ids:
                validation_errors.append(f"support_chain {index} 缺少子问题、中间事实或证据")
            for evidence_id in step_ids:
                if evidence_id not in allowed_ids:
                    if evidence_id not in invalid_ids:
                        invalid_ids.append(evidence_id)
                elif evidence_id not in citation_ids:
                    citation_ids.append(evidence_id)
            support_chain.append({"hop": index, "subquestion": subquestion,
                                  "intermediate_fact": intermediate_fact, "evidence_ids": step_ids})
    if answerability == "supported" and hop_type == "multi_hop" and len(support_chain) < 2:
        validation_errors.append("多跳 supported 回答缺少至少两个可审计中间事实")
    raw_facts = parsed.get("chemical_facts", [])
    chemical_facts: list[dict[str, Any]] = []
    if not isinstance(raw_facts, list):
        validation_errors.append("chemical_facts 不是数组")
    else:
        for index, raw_fact in enumerate(raw_facts, start=1):
            if not isinstance(raw_fact, dict):
                validation_errors.append(f"chemical_fact {index} 不是对象")
                continue
            entity = str(raw_fact.get("entity", "")).strip()
            prop = str(raw_fact.get("property", "")).strip()
            value = str(raw_fact.get("value", "")).strip()
            raw_fact_ids = raw_fact.get("evidence_ids", [])
            fact_ids = [str(item).strip() for item in raw_fact_ids] if isinstance(raw_fact_ids, list) else []
            if not entity or not prop or not value:
                validation_errors.append(f"chemical_fact {index} 缺少 entity/property/value")
            if not fact_ids:
                validation_errors.append(f"chemical_fact {index} 没有证据编号")
            for evidence_id in fact_ids:
                if evidence_id not in allowed_ids:
                    if evidence_id not in invalid_ids:
                        invalid_ids.append(evidence_id)
                elif evidence_id not in citation_ids:
                    citation_ids.append(evidence_id)
            chemical_facts.append({
                "entity": entity, "property": prop, "value": value,
                "unit": raw_fact.get("unit"), "conditions": raw_fact.get("conditions"),
                "evidence_ids": fact_ids,
            })
    if invalid_ids:
        validation_errors.append("包含不存在的证据编号：" + ", ".join(invalid_ids))

    missing = parsed.get("missing_information", [])
    warnings = parsed.get("warnings", [])
    missing_information = [str(item).strip() for item in missing if str(item).strip()] if isinstance(missing, list) else []
    warning_items = [str(item).strip() for item in warnings if str(item).strip()] if isinstance(warnings, list) else []
    if answerability == "insufficient" and not missing_information:
        validation_errors.append("insufficient 回答未说明缺失信息")
    synthesis_plan = parsed.get("synthesis_plan")
    if task_type == "synthesis_design":
        if not isinstance(synthesis_plan, dict):
            validation_errors.append("synthesis_design 缺少 synthesis_plan 对象")
            synthesis_plan = {}
        elif not synthesis_plan:
            validation_errors.append("synthesis_design 的 synthesis_plan 为空")
        completeness = design_completeness(synthesis_plan)
        if answerability == "supported" and completeness["score"] < 1.0:
            validation_errors.append("目标性质合成方案缺少关键章节：" + ", ".join(completeness["missing_sections"]))
    else:
        completeness = None

    grounding_valid = not validation_errors
    evidence_bounded_partial = bool(
        not grounding_valid and answer_text and claims and not invalid_ids
        and answerability in {"insufficient", "conflicting"}
    )
    if grounding_valid or evidence_bounded_partial:
        display_lines = [answer_text]
        if claims:
            display_lines.extend(["", "证据化结论："])
            for claim in claims:
                citations = "".join(f"[{item}]" for item in claim["evidence_ids"])
                display_lines.append(f"- {claim['statement']} {citations}".rstrip())
        if missing_information:
            display_lines.extend(["", "缺失信息："])
            display_lines.extend(f"- {item}" for item in missing_information)
        if warning_items:
            display_lines.extend(["", "限定说明："])
            display_lines.extend(f"- {item}" for item in warning_items)
        if validation_errors:
            display_lines.extend(["", "结构校验未通过（以下内容仅保留有引用的部分）："])
            display_lines.extend(f"- {item}" for item in validation_errors)
        display_text = "\n".join(display_lines)
    else:
        display_text = "模型输出未通过证据校验，系统已阻止展示可能误导的答案。\n" + "；".join(validation_errors)

    return {
        "task_type": task_type,
        "question_type": question_type, "hop_type": hop_type,
        "truth_value": truth_value, "support_chain": support_chain,
        "answerability": answerability if grounding_valid else "invalid",
        "answer": answer_text if (grounding_valid or evidence_bounded_partial) else "",
        "claims": claims if (grounding_valid or evidence_bounded_partial) else [],
        "chemical_facts": chemical_facts if grounding_valid else [],
        "missing_information": missing_information,
        "warnings": warning_items,
        "synthesis_plan": synthesis_plan,
        "design_completeness": completeness,
        "grounding_valid": grounding_valid,
        "partial_usable": evidence_bounded_partial,
        "validation_errors": validation_errors,
        "citation_ids": citation_ids if (grounding_valid or evidence_bounded_partial) else [],
        "invalid_citation_ids": invalid_ids,
        "display_text": display_text,
    }


def generate_answer(
    question: str,
    evidence: Sequence[Mapping[str, Any] | Any],
    profile_id: str,
    *,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    timeout: int = 240,
    opener=deepseek_open,
    project_root: str | Path | None = None,
    prompt_variant: str = "active",
    reviewer_feedback: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    question = question.strip()
    if not question:
        raise ValueError("问题不能为空")
    if not evidence:
        raise ValueError("没有可供回答的检索证据")
    if not api_key.strip():
        raise ValueError("尚未配置 DeepSeek API Key")
    try:
        profile = GENERATION_PROFILES[profile_id]
    except KeyError as error:
        raise ValueError(f"未知回答模式：{profile_id}") from error

    if prompt_variant == "human_v0":
        prompt_id, system_instruction = HUMAN_PROMPT_ID, human_system_prompt()
    elif prompt_variant == "active":
        prompt_id, system_instruction = active_system_prompt(project_root)
    else:
        raise ValueError(f"未知提示词版本：{prompt_variant}")
    prompt_family = compose_prompt_family(
        prompt_id, system_instruction, question, project_root=project_root,
    )
    system_instruction = prompt_family["system_prompt"]
    if any(_field(item, 'plot_id', '') for item in evidence):
        system_instruction += '\n谱图数值规则：spectrum_estimate 是单独编号的曲线估读证据。回答中必须纳入与问题直接相关的有效读数，标注约值、单位、PDF 页及 [E编号]，与正文报告值区分。先核对论文、样品和图例，不从颜色猜样品。区间最高点不一定是真实峰，未知或偏移纵轴不能比较绝对强度。若证据冲突或不足，说明差异或缺口，不能套用其他论文数值。'
    if any(_field(item, 'graph_provenance', []) for item in evidence):
        from .graph_read_contract import READ_PROMPT
        system_instruction += '\n' + READ_PROMPT
    system_instruction += '\n职责边界：你是 Answer，只生成候选答案。可回答性由前置 Evidence 审计，最终正确性由后置独立 Verifier 核验；不得自称通过核验。输入中的 evidence_llm_handoff 是证据覆盖、缺失和冲突交接，须结合原文使用，不得以它替代原文证据。你的 answerability 是候选描述，不是放行决定。'
    task_type, _ = task_scope_for(question)
    contract = (reviewer_feedback or {}).get('task_contract') or {}
    if contract.get('task_type') == 'synthesis_design':
        from .design_routing import DESIGN_POLICY
        if task_type != 'synthesis_design':
            system_instruction += '\n' + design_prompt_addendum()
        task_type = 'synthesis_design'
        system_instruction += '\n' + DESIGN_POLICY
        system_instruction += '\n输出组织规则：answer 只写约900字内的结论、候选差距与方案导读，完整配方与步骤只在 synthesis_plan 写一次，不在多个字段整段重复。保留全部有证据的关键操作和参数；claims 仅列核心可核验结论，chemical_facts 不重复抄写整套SOP。support_chain 只放有文献证据的科学中间事实，用户需求和暂定假设只放 target_specification，不得为了引用用户需求而编造证据ID。'
    # Complete experimental protocols are substantially longer than ordinary
    # factual answers.  A fixed 2400-token fast-profile cap truncated otherwise
    # valid JSON and then caused the repair call to truncate at the same point.
    task_max_tokens = profile.max_tokens
    if task_type == "synthesis_conditions":
        task_max_tokens = max(task_max_tokens, 8000)
    elif task_type == "synthesis_design":
        task_max_tokens = max(task_max_tokens, 16000)
    payload: dict[str, Any] = {
        "model": profile.model,
        "messages": [
            {
                "role": "system",
                "content": system_instruction,
            },
            {"role": "user", "content": evidence_prompt(question, evidence, reviewer_feedback)},
        ],
        "max_tokens": task_max_tokens,
        "stream": False,
        "thinking": {"type": "enabled" if profile.thinking else "disabled"},
        "response_format": {"type": "json_object"},
    }
    if profile.reasoning_effort:
        payload["reasoning_effort"] = profile.reasoning_effort

    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={
            "Authorization": f"Bearer {api_key.strip()}",
            "Content-Type": "application/json",
            "Accept": "application/json",
        },
    )
    started = time.perf_counter()
    try:
        with opener(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as error:
        raise DeepSeekError(f"DeepSeek 请求失败：{_safe_http_error(error)}") from error
    except urllib.error.URLError as error:
        raise DeepSeekError(f"无法连接 DeepSeek：{error.reason}") from error
    except (TimeoutError, json.JSONDecodeError) as error:
        raise DeepSeekError(f"DeepSeek 返回异常：{error}") from error

    try:
        answer_text = str(data["choices"][0]["message"]["content"] or "").strip()
    except (KeyError, IndexError, TypeError) as error:
        raise DeepSeekError("DeepSeek 响应中没有有效答案") from error
    initial_response_model = str(data.get("model") or profile.model)
    initial_finish_reason = str((data.get("choices") or [{}])[0].get("finish_reason") or "")
    empty_retry_attempted = False
    if not answer_text:
        empty_retry_attempted = True
        retry_payload = dict(payload)
        retry_payload["messages"] = [
            *payload["messages"],
            {"role": "user", "content": "上一次返回为空。请重新完成任务，只输出一个完整合法的JSON对象；不得省略必需字段。"},
        ]
        retry_request = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=json.dumps(retry_payload, ensure_ascii=False).encode("utf-8"), method="POST",
            headers={"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with opener(retry_request, timeout=timeout) as response:
                retry_data = json.loads(response.read().decode("utf-8"))
            answer_text = str(retry_data["choices"][0]["message"]["content"] or "").strip()
            if answer_text:
                first_usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                retry_usage = retry_data.get("usage") if isinstance(retry_data.get("usage"), dict) else {}
                data = retry_data
                data["usage"] = {
                    "prompt_tokens": int(first_usage.get("prompt_tokens") or 0) + int(retry_usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(first_usage.get("completion_tokens") or 0) + int(retry_usage.get("completion_tokens") or 0),
                    "total_tokens": int(first_usage.get("total_tokens") or 0) + int(retry_usage.get("total_tokens") or 0),
                }
        except (urllib.error.URLError, urllib.error.HTTPError, TimeoutError, KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise DeepSeekError(f"DeepSeek 空响应重试失败：{error}") from error
    if not answer_text:
        raise DeepSeekError("DeepSeek 连续两次返回空答案")

    repair_attempted = False
    try:
        structured = _parse_structured_answer(answer_text, len(evidence))
        # Valid JSON can still omit the required design object. Treat that as
        # one bounded schema-repair opportunity, not as scientific approval.
        if task_type == 'synthesis_design' and not isinstance(structured.get('synthesis_plan'), dict):
            raise DeepSeekError('synthesis_design 必须包含 synthesis_plan 对象；证据不足也需按给定schema列已知部分与缺口，不得省略对象。')
        if task_type == 'synthesis_design' and 'synthesis_design 缺少 synthesis_plan 对象' in structured.get('validation_errors', []):
            raise DeepSeekError('synthesis_design 必须包含 synthesis_plan 对象；证据不足也需按给定schema列已知部分与缺口，不得省略对象。')
    except DeepSeekError as first_error:
        repair_attempted = True
        # JSON repair is part of the selected answer profile.  Silently
        # downgrading an expert/pro response to a non-thinking flash model made
        # the recorded final answer look like model degradation and could alter
        # scientific content during what should be a structural repair.
        repair_payload = dict(payload)
        if str((data.get("choices") or [{}])[0].get("finish_reason")) == "length":
            # An identical cap cannot reliably repair a length-truncated JSON.
            # One bounded larger repair; never loop or silently change models.
            repair_payload["max_tokens"] = min(task_max_tokens * 2, 16000)
        repair_payload["messages"] = [
            *payload["messages"],
            {"role": "assistant", "content": answer_text},
            {"role": "user", "content": (
                "上一个JSON未通过机器解析或结构校验。请保持每条科学陈述、数值、单位和证据编号不变，"
                "只修复JSON语法和必需字段；"
                "不要解释，不要使用Markdown，只返回一个完整、合法的JSON对象。校验错误：" + str(first_error)
            )},
        ]
        repair_request = urllib.request.Request(
            f"{base_url.rstrip('/')}/chat/completions",
            data=json.dumps(repair_payload, ensure_ascii=False).encode("utf-8"), method="POST",
            headers={"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json", "Accept": "application/json"},
        )
        try:
            with opener(repair_request, timeout=timeout) as response:
                repaired_data = json.loads(response.read().decode("utf-8"))
            answer_text = str(repaired_data["choices"][0]["message"]["content"] or "").strip()
            structured = _parse_structured_answer(answer_text, len(evidence))
            first_usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
            second_usage = repaired_data.get("usage") if isinstance(repaired_data.get("usage"), dict) else {}
            data = repaired_data
            data["usage"] = {
                "prompt_tokens": int(first_usage.get("prompt_tokens") or 0) + int(second_usage.get("prompt_tokens") or 0),
                "completion_tokens": int(first_usage.get("completion_tokens") or 0) + int(second_usage.get("completion_tokens") or 0),
                "total_tokens": int(first_usage.get("total_tokens") or 0) + int(second_usage.get("total_tokens") or 0),
            }
        except urllib.error.HTTPError as error:
            raise DeepSeekError(f"DeepSeek JSON修复请求失败：{_safe_http_error(error)}") from error
        except DeepSeekError as error:
            error.diagnostics = {
                "stage": "generation_json_repair", "api_calls": 2 + int(empty_retry_attempted),
                "initial_finish_reason": initial_finish_reason,
                "repair_finish_reason": str((repaired_data.get("choices") or [{}])[0].get("finish_reason") or ""),
                "initial_max_tokens": task_max_tokens, "repair_max_tokens": repair_payload["max_tokens"],
                "initial_usage": data.get("usage"), "repair_usage": repaired_data.get("usage"),
                "received_characters": len(answer_text),
                "latency_ms": round((time.perf_counter() - started) * 1000),
            }
            raise
        except (urllib.error.URLError, TimeoutError, KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
            raise DeepSeekError(f"DeepSeek JSON修复返回异常：{error}") from error
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    return {
        "text": structured["display_text"],
        "answerability": structured["answerability"],
        "insufficient_evidence": structured["answerability"] != "supported",
        "grounding_valid": structured["grounding_valid"],
        "partial_usable": structured.get("partial_usable", False),
        "citation_ids": structured["citation_ids"],
        "invalid_citation_ids": structured["invalid_citation_ids"],
        "structured_response": {
            key: structured[key] for key in (
                "task_type", "question_type", "hop_type", "truth_value", "support_chain",
                "answerability", "answer", "claims", "chemical_facts",
                "missing_information", "warnings", "synthesis_plan", "design_completeness",
                "grounding_valid", "partial_usable", "validation_errors",
            )
        },
        "prompt_id": prompt_id,
        "prompt_family": {key: prompt_family[key] for key in (
            "mother_prompt_id", "children", "question_type", "hop_type",
        )},
        "task_type": task_type,
        "model": str(data.get("model") or profile.model),
        "requested_model": profile.model,
        "initial_response_model": initial_response_model,
        "final_response_model": str(data.get("model") or profile.model),
        "initial_finish_reason": initial_finish_reason,
        "final_finish_reason": str((data.get("choices") or [{}])[0].get("finish_reason") or ""),
        "profile": profile.public_dict(),
        "task_max_tokens": task_max_tokens,
        "usage": usage,
        "estimated_cost_usd": _estimate_cost(profile, usage),
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        "json_repair_attempted": repair_attempted,
        "api_calls": 1 + int(repair_attempted) + int(empty_retry_attempted),
        "empty_retry_attempted": empty_retry_attempted,
    }


def _is_synthesis_goal(goal: str) -> bool:
    lowered = goal.casefold()
    return any(token in lowered for token in ("合成", "制备", "生长", "种子", "路线", "synthesis", "growth", "seed"))


def render_research_cards(proposals: Sequence[Mapping[str, Any]], global_status: Mapping[str, Any] | None = None, *, goal: str = "") -> str:
    """Render validated structured cards without another model call."""
    sections = []
    for index, proposal in enumerate(proposals, 1):
        prior = proposal.get("existing_work_and_difference") or {}
        support = proposal.get("evidence_and_inference") or {}
        validation = proposal.get("minimum_validation") or {}
        synthesis = _is_synthesis_goal(goal)
        route = proposal.get("recommended_route") or {}
        route_lines = []
        if synthesis and isinstance(route, Mapping):
            start = str(route.get("starting_material") or "").strip()
            reason = str(route.get("selection_reason") or "").strip()
            summary = str(route.get("route_summary") or "").strip()
            if start or reason or summary:
                route_lines.append("推荐路线：" + "；".join(filter(None, [start, reason, summary])))
            for stage_index, stage in enumerate(route.get("stages") or [], 1):
                if not isinstance(stage, Mapping):
                    continue
                operation = str(stage.get("operation") or "").strip()
                parameters = "、".join(str(value).strip() for value in stage.get("critical_parameters") or [] if str(value).strip())
                decision = "；".join(filter(None, [
                    ("继续条件：" + str(stage.get("continue_if")).strip()) if stage.get("continue_if") else "",
                    ("停机或转支：" + str(stage.get("stop_or_branch_if")).strip()) if stage.get("stop_or_branch_if") else "",
                ]))
                route_lines.append(f"步骤 {stage_index}｜{stage.get('stage') or '未命名阶段'}：" + "；".join(filter(None, [operation, ("关键参数：" + parameters) if parameters else "", decision])))
            variables = "；".join(str(value).strip() for value in route.get("critical_variables") or [] if str(value).strip())
            if variables:
                route_lines.append("关键变量：" + variables)
            alternative = str(route.get("alternative_route") or "").strip()
            if alternative:
                route_lines.append("备选路线：" + alternative)
        prior_text = "；".join(filter(None, [str(prior.get("closest_work") or ""), str(prior.get("difference") or "")]))
        inference = str(support.get("new_inference") or "").strip()
        visible_gaps = [str(value) for value in proposal.get("unresolved_gaps") or []
                        if not any(token in str(value) for token in ("查新", "旧版本", "已有工作核查"))]
        validation_title = "路线确认与关键对照" if synthesis else "判别实验"
        card = [
            f"方案 {index}：{proposal.get('title') or proposal.get('hypothesis_id') or '未命名方向'}",
            *route_lines,
            f"研究假说：{proposal.get('research_hypothesis') or ''}",
            ("已有工作与差异：" + prior_text) if prior_text else "",
            ("推断依据：" + inference) if inference else "",
            "其他可能原因：" + "；".join(str(v) for v in proposal.get("competing_explanations") or []),
            validation_title + "：" + str(validation.get("experiment_or_computation") or "")
            + "；对照 " + "；".join(str(v) for v in validation.get("controls") or [])
            + "；预测 " + "；".join(str(v) for v in validation.get("predictions") or [])
            + "；混淆 " + "；".join(str(v) for v in validation.get("confounders") or [])
            + "；否定条件 " + "；".join(str(v) for v in validation.get("falsification_conditions") or []),
            "执行条件与缺口：" + "；".join(
                [*(str(v) for v in proposal.get("execution_conditions") or []),
                 *visible_gaps]
            ),
            "",
        ]
        sections.extend(value for value in card if value != "")
    return "\n".join(sections).strip()


def generate_research_answer(
    context: Mapping[str, Any], *, api_key: str, base_url: str = DEFAULT_BASE_URL,
    timeout: int = 180, opener=deepseek_open,
) -> dict[str, Any]:
    """Fourth and final generative call for research-design mode."""
    # Import lazily because agentic_llm imports this module for shared errors.
    from .agentic_llm import _call_json
    generation_failure = ""
    try:
        parsed, meta = _call_json(
            RESEARCH_FINAL_PROMPT, json.dumps(dict(context), ensure_ascii=False, default=str),
            api_key=api_key, base_url=base_url, timeout=timeout, opener=opener,
            max_tokens=9000, allow_model_repair=False, salvage_array_key="proposals",
        )
    except DeepSeekError as error:
        generation_failure = str(error)
        fallback_proposals = []
        for row in context.get("hypotheses") or []:
            if not isinstance(row, Mapping):
                continue
            intervention = str(row.get("intervention") or "未明确干预")
            mechanism = str(row.get("expected_mechanism") or "机制待核实")
            outcome = str(row.get("expected_outcome") or "结果待测")
            fallback_proposals.append({
                "hypothesis_id": str(row.get("hypothesis_id") or ""),
                "title": str(row.get("target") or "候选研究假说"),
                "research_hypothesis": f"{intervention}，可能通过{mechanism}影响{outcome}。",
                "existing_work_and_difference": {
                    "closest_work": "最终成文模型失败；仅保留候选记录中已绑定的查新状态与来源。",
                    "difference": str(row.get("new_inference") or "差异尚待整理"),
                },
                "evidence_and_inference": {
                    "source_evidence_ids": list(row.get("premise_ids") or []),
                    "graph_path_ids": list(row.get("relation_path_ids") or []),
                    "new_inference": str(row.get("new_inference") or ""),
                },
                "competing_explanations": list(row.get("competing_explanations") or []),
                "minimum_validation": {
                    "experiment_or_computation": "",
                    "controls": [],
                    "predictions": list(row.get("discriminating_predictions") or []),
                    "confounders": [],
                    "falsification_conditions": list(row.get("falsification_conditions") or []),
                },
                "execution_conditions": [],
                "unresolved_gaps": [*list(row.get("execution_gaps") or []),
                                    "最终成文模型结构化输出失败，方案卡由候选记录降级渲染。"],
                "priority_reason": str(row.get("selection_reason") or ""),
            })
            if len(fallback_proposals) >= 3:
                break
        parsed = {
            "proposals": fallback_proposals,
            "global_status": {"generation": "degraded_structured_render"},
        }
        meta = {"api_calls": 1, "usage": {}, "latency_ms": 0.0,
                "deterministic_json_salvage": False}
    allowed_hypotheses = set(context.get("allowed_hypothesis_ids") or [])
    allowed_evidence = set(context.get("allowed_evidence_ids") or [])
    allowed_paths = set(context.get("allowed_relation_path_ids") or [])
    hypotheses_by_id = {
        str(row.get("hypothesis_id")): row for row in context.get("hypotheses") or []
        if isinstance(row, Mapping)
    }
    prior_status_labels = {
        "not_checked": "尚未核查已有工作",
        "local_only": "仅完成本地库核查/外部查新未完成",
        "external_checked": "已完成所记录范围内的外部核查，不代表全球新颖性证明",
        "stale_after_revision": "修订后待查新，旧版本结论已失效",
        "failed": "已有工作核查失败/未完成",
    }
    proposals = []
    invalid_hypothesis_ids = []
    discarded_model_source_ids = []
    discarded_model_unbound_source_ids = []
    mechanisms = set()
    for raw in parsed.get("proposals") or []:
        if not isinstance(raw, Mapping):
            continue
        hypothesis_id = str(raw.get("hypothesis_id") or "")
        if hypothesis_id not in allowed_hypotheses:
            invalid_hypothesis_ids.append(hypothesis_id); continue
        support = dict(raw.get("evidence_and_inference") or {})
        model_evidence_ids = []
        for value in support.get("source_evidence_ids") or []:
            value = str(value)
            (model_evidence_ids if value in allowed_evidence else discarded_model_source_ids).append(value)
        model_path_ids = []
        for value in support.get("graph_path_ids") or []:
            value = str(value)
            (model_path_ids if value in allowed_paths else discarded_model_source_ids).append(value)
        mechanism_key = str(raw.get("research_hypothesis") or "").casefold().strip()
        if mechanism_key in mechanisms:
            continue
        mechanisms.add(mechanism_key)
        proposal = dict(raw)
        proposal["hypothesis_id"] = hypothesis_id
        hypothesis = hypotheses_by_id.get(hypothesis_id, {})
        # Stable citations are part of the selected hypothesis record. The
        # prose writer may order or omit them, but cannot introduce a new source
        # relationship during final rendering.
        evidence_ids = [str(value) for value in hypothesis.get("premise_ids") or []
                        if str(value) in allowed_evidence]
        path_ids = [str(value) for value in hypothesis.get("relation_path_ids") or []
                    if str(value) in allowed_paths]
        discarded_model_unbound_source_ids.extend(
            value for value in [*model_evidence_ids, *model_path_ids]
            if value not in set(evidence_ids) | set(path_ids)
        )
        proposal["evidence_and_inference"] = {
            **support, "source_evidence_ids": evidence_ids, "graph_path_ids": path_ids,
        }
        if _is_synthesis_goal(str(context.get("goal") or "")):
            raw_route = proposal.get("recommended_route")
            route = dict(raw_route) if isinstance(raw_route, Mapping) else {}
            route["starting_material"] = str(route.get("starting_material") or "").strip()
            route["selection_reason"] = str(route.get("selection_reason") or "").strip()
            route["route_summary"] = str(route.get("route_summary") or "").strip()
            normalized_stages = []
            for raw_stage in route.get("stages") or []:
                if not isinstance(raw_stage, Mapping):
                    continue
                normalized_stages.append({
                    "stage": str(raw_stage.get("stage") or "").strip(),
                    "operation": str(raw_stage.get("operation") or "").strip(),
                    "critical_parameters": [str(v).strip() for v in raw_stage.get("critical_parameters") or [] if str(v).strip()],
                    "continue_if": str(raw_stage.get("continue_if") or "").strip(),
                    "stop_or_branch_if": str(raw_stage.get("stop_or_branch_if") or "").strip(),
                })
            route["stages"] = normalized_stages
            route["critical_variables"] = [str(v).strip() for v in route.get("critical_variables") or [] if str(v).strip()]
            route["alternative_route"] = str(route.get("alternative_route") or "").strip()
            route_missing = []
            if not route["starting_material"]: route_missing.append("起始材料或种子")
            if not route["selection_reason"]: route_missing.append("选择理由")
            if not route["route_summary"]: route_missing.append("路线摘要")
            if not route["stages"]: route_missing.append("按顺序的合成步骤")
            route["completeness"] = "incomplete" if route_missing else "fields_present_not_experimentally_validated"
            route["missing_fields"] = route_missing
            proposal["recommended_route"] = route
        prior = dict(proposal.get("existing_work_and_difference") or {})
        status_code = str(hypothesis.get("prior_art_status") or "not_checked")
        if status_code not in prior_status_labels:
            status_code = "not_checked"
        prior["status_code"] = status_code
        prior["status"] = prior_status_labels[status_code]
        prior["search_scope"] = str(hypothesis.get("prior_art_scope") or "未记录本版本有效查新范围")
        proposal["existing_work_and_difference"] = prior
        validation_raw = proposal.get("minimum_validation")
        validation = dict(validation_raw) if isinstance(validation_raw, Mapping) else {}
        missing = []
        description = validation.get("experiment_or_computation")
        validation["experiment_or_computation"] = description.strip() if isinstance(description, str) else ""
        if not validation["experiment_or_computation"]:
            missing.append("实验或计算步骤")
        for field, label in (("controls", "对照"), ("predictions", "可判别预测"),
                             ("confounders", "混淆因素"), ("falsification_conditions", "否定条件")):
            values = validation.get(field)
            validation[field] = [value.strip() for value in values
                                 if isinstance(value, str) and value.strip()] if isinstance(values, list) else []
            if not validation[field]:
                missing.append(label)
        validation["completeness"] = "incomplete" if missing else "fields_present_not_scientifically_validated"
        validation["missing_fields"] = missing
        proposal["minimum_validation"] = validation
        gaps = proposal.get("unresolved_gaps")
        gaps = [str(value) for value in gaps] if isinstance(gaps, list) else []
        if _is_synthesis_goal(str(context.get("goal") or "")) and proposal.get("recommended_route", {}).get("missing_fields"):
            gaps.append("合成路线不完整，待补充：" + "、".join(proposal["recommended_route"]["missing_fields"]))
        if missing:
            gaps.append("验证方案不完整，待补充：" + "、".join(missing))
        if hypothesis.get("prior_art_gap"):
            gaps.append(str(hypothesis["prior_art_gap"]))
        proposal["unresolved_gaps"] = list(dict.fromkeys(gaps))
        proposals.append(proposal)
        if len(proposals) >= 3:
            break
    global_status = dict(parsed.get("global_status") or {})
    global_status["external_prior_art"] = "；".join(
        f"{proposal['hypothesis_id']}：{proposal['existing_work_and_difference']['status']}"
        for proposal in proposals
    ) or "无可发布候选；未确认有效查新状态"
    result = {
        "schema_version": "research-answer-v1",
        "proposals": proposals,
        "global_status": global_status,
        "invalid_source_ids": [],
        "discarded_model_source_ids": list(dict.fromkeys(discarded_model_source_ids)),
        "discarded_model_unbound_source_ids": list(dict.fromkeys(discarded_model_unbound_source_ids)),
        "invalid_hypothesis_ids": list(dict.fromkeys(invalid_hypothesis_ids)),
        "text": render_research_cards(proposals, global_status, goal=str(context.get("goal") or "")),
        "prompt_id": RESEARCH_FINAL_PROMPT_ID,
        "llm_called": True,
        **meta,
    }
    if generation_failure:
        result["generation_failure"] = generation_failure
        result["output_status"] = "degraded_structured_render"
    return result


def evidence_only_answer(
    question: str, evidence: Sequence[Mapping[str, Any] | Any],
) -> str:
    lines = [f"问题：{question}", "", "尚未配置 DeepSeek，以下为检索到的可核验证据："]
    for index, item in enumerate(evidence, start=1):
        section_path = _field(item, "section_path", []) or []
        section = " > ".join(str(part) for part in section_path) or "未识别章节"
        page_start = _field(item, "page_start")
        page = f"第{page_start}页" if page_start else "页码未知"
        doi = _field(item, "doi", "未识别")
        role = "SI" if _field(item, "document_role", "main") == "supplementary" else "正文"
        text = str(_field(item, "text_clean", _field(item, "text", ""))).strip()
        snippet = text if len(text) <= 700 else text[:700].rstrip() + "…"
        lines.extend([
            "", f"[E{index}] {_field(item, 'context_title', _field(item, 'title', '未命名文献'))}｜{role}｜DOI {doi}｜{section}｜{page}", snippet,
        ])
    return "\n".join(lines)


def answer(question: str, evidence: Sequence[Mapping[str, Any] | Any]) -> str:
    """Backward-compatible CLI entry point; the web app uses generate_answer directly."""
    env_path = Path.cwd() / ".env"
    api_key = env_value(env_path, API_KEY_ENV)
    if not api_key:
        return evidence_only_answer(question, evidence)
    result = generate_answer(
        question, evidence, "fast", api_key=api_key,
        base_url=env_value(env_path, BASE_URL_ENV) or DEFAULT_BASE_URL,
    )
    return str(result["text"])
