from __future__ import annotations
from .runtime_audit import deepseek_open

import json
import hashlib
import http.client
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from .adaptive_multihop import extract_question_entities
from .generator import DEFAULT_BASE_URL, DeepSeekError
from .question_taxonomy import HOP_TYPES, QUESTION_TYPES, infer_hop_type, infer_question_type
from .nano_prompt import infer_nano_task
from .synthesis_design import design_query_facets
from .request_reuse import input_key, cached_audit, remember_audit


PLANNER_PROMPT_ID = "nano-agent-planner-v0.4"
AUDITOR_PROMPT_ID = "nano-evidence-auditor-v0.1"
RESEARCH_PLANNER_PROMPT_ID = "nano-research-planner-v1"
RESEARCH_DRAFT_PROMPT_ID = "nano-research-hypothesis-draft-v1"
RESEARCH_CRITIC_PROMPT_ID = "nano-research-critic-v1"
AGENT_PROMPT_PATH = Path("data/prompt_optimization/agent_prompts/active.json")
_COMPLEX = re.compile(
    r"比较|对比|分别|共同|跨论文|跨章节|正文.{0,5}SI|SI.{0,5}正文|汇总|总结|推导|关系|关联|影响|机制|为何|为什么|异同|and|versus|compare|relationship|mechanism",
    re.IGNORECASE,
)


DEFAULT_PLANNER_PROMPT = """你是纳米科研 RAG 的查询规划器，只分析用户问题，不回答问题。
识别材料、样品、属性、DOI、年份和实验约束；把口语、缩写和中文表达改写为文献中可能出现的中英文术语。
核心目标不是词面改写，而是找到对解决问题有用的证据。必须把问题拆成三条检索通道：
1. direct：目标材料/对象与目标性质直接重合的证据；
2. conceptual_bridge：抽掉目标专名，按功能角色、控制变量、结构-性质关系、物理/化学机制或操作目的检索；
3. analogical：材料体系或研究场景可以不同，但方法模块、约束条件或因果关系可迁移的证据。
例如用户问某材料如何提高可见区手性响应，bridge 应检索“几何手性/耦合/形貌参数→可见区不对称因子”的关系，analogical 可检索在其他等离激元形貌中实现同一功能的调控与验证方法；不能只把尺寸改成一个范围。
数值目标仍需区分硬边界与近似目标，但数值容差只是 semantic transfer 的一种，不是全部。
不得凭模型记忆断言某个类比体系有效；这里只生成检索假设。类比证据必须在最终答案中标记迁移依据和不可直接照搬的边界。
判断问题是否需要多个独立事实、跨材料/论文、比较/汇总/推导。
不要使用模型记忆补充问题中没有的实体。只输出 JSON，不输出推理过程。
输出格式：
先独立标注 question_type=factual|reasoning|true_false 和 hop_type=single_hop|multi_hop。多跳必须至少需要两个独立事实及其关系，不能仅因信息来自不同页面而判多跳。是非题允许证据不足，不能把“未提及”当作“否”。
{"requires_agent":true,"question_type":"factual|reasoning|true_false","hop_type":"single_hop|multi_hop","condition_codes":["multiple_independent_facts|cross_material_or_paper|comparison_summary_derivation"],"entities":["原问题实体"],"constraints":{"doi":[],"year":[],"property":[],"hard":[],"soft":[],"other":[]},"transfer_dimensions":["可迁移的功能角色/机制/操作模块及原因"],"subquestions":[{"id":"Q1","question":"可独立检索的子问题"}],"retrieval_lanes":[{"lane":"direct","query":"目标体系的英文文献检索式","purpose":"直接回答"},{"lane":"conceptual_bridge","query":"去掉目标专名后的机制/功能/结构性质检索式","purpose":"寻找解决原问题的关系证据"},{"lane":"analogical","query":"可不同材料或场景的可迁移方法检索式","purpose":"寻找待验证的类比方案","transfer_basis":"可以迁移的模块与不可直接外推之处"}],"initial_queries":["与 retrieval_lanes 相同顺序的查询"],"prompt_id":"nano-agent-planner-v0.4"}
除明显单事实题外，三条 lane 至少各一条；每条查询应能独立送入文献检索，不写解释性长句。
只有确实符合 condition_codes 中至少一项时 requires_agent 才能为 true。"""

DEFAULT_AUDITOR_PROMPT = """你是纳米科研 RAG 的证据审计器，不生成最终答案。
读取规划、问题和 Cross-Encoder 重排后的少量编号证据，逐个判断子问题覆盖情况、缺失信息和证据冲突。
审计的是全部证据的并集：同一 DOI/context 的连续切块可以共同覆盖一个步骤或表格，不能因为信息分散在 E1/E2 就要求某一个切块独自包含整套协议。
完整性相对于用户问题和文献实际工艺判断。用户未要求的产率、作者元数据、干燥步骤或额外表征标准，不能被臆定为必需缺口；若文献工艺以重分散结束，则无需虚构干燥。
evidence_role 只是召回通道的候选标签，不是科学证据等级。逐条按原文核对目标材料/样品/条件；从类比通道召回但实际直接支持目标事实的段落也可覆盖目标子问题，不能因检索标签拒绝有效证据。原文只支持其他体系时，应保留为迁移参考并说明边界，不能证明目标体系已有同样结果。
每项覆盖或冲突判断必须绑定输入中真实存在的 evidence_id。不得使用模型记忆，不得创建证据编号。
只输出 JSON，不输出推理过程。
输出格式：
{"covered_subquestions":[{"id":"Q1","status":"covered|partial|missing","evidence_ids":["E1"]}],"missing_information":["具体缺失项"],"conflicts":[{"statement":"冲突描述","evidence_ids":["E1","E2"]}],"evidence_sufficient":false,"continue_retrieval":true,"next_queries":["下一轮检索式"],"auditor_codes":["incomplete|conflict|sufficient"],"prompt_id":"nano-evidence-auditor-v0.1"}
只有所有必要子问题都有直接证据且没有未解决冲突时 evidence_sufficient 才能为 true。"""


def _first_json_object(content: str) -> dict[str, Any]:
    """Parse one complete JSON object while tolerating fences or trailing prose."""
    text = str(content or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
        text = re.sub(r"\s*```\s*$", "", text)
    start = text.find("{")
    if start < 0:
        raise json.JSONDecodeError("no JSON object", text, 0)
    parsed, _ = json.JSONDecoder().raw_decode(text[start:])
    if not isinstance(parsed, dict):
        raise TypeError("first JSON value is not an object")
    return parsed


def _complete_array_objects(content: str, key: str) -> list[dict[str, Any]]:
    """Recover fully closed objects from a truncated top-level JSON array."""
    text = str(content or "")
    match = re.search(r'"' + re.escape(key) + r'"\s*:\s*\[', text)
    if not match:
        return []
    output: list[dict[str, Any]] = []
    start = None
    depth = 0
    in_string = False
    escaped = False
    for index in range(match.end(), len(text)):
        char = text[index]
        if in_string:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == '"':
                in_string = False
            continue
        if char == '"':
            in_string = True
        elif char == "{":
            if depth == 0:
                start = index
            depth += 1
        elif char == "}" and depth:
            depth -= 1
            if depth == 0 and start is not None:
                try:
                    item = json.loads(text[start:index + 1], strict=False)
                except (json.JSONDecodeError, TypeError):
                    item = None
                if isinstance(item, dict):
                    output.append(item)
                start = None
        elif char == "]" and depth == 0:
            break
    return output


def obvious_single_hop(question: str) -> bool:
    # Entity extractors may split one scientific name into several surface
    # forms (for example "432 helicoid III nanoparticles"). Complexity is
    # therefore gated by explicit relational/task language, not raw entity count.
    return not _COMPLEX.search(question) and question.count("？") + question.count("?") <= 1


def needs_semantic_planner(question: str) -> bool:
    """Use the existing short planner where literal retrieval is likely brittle."""
    has_cjk = bool(re.search(r"[\u3400-\u9fff]", question))
    task = infer_nano_task(question)
    return has_cjk or task in {
        "synthesis_design", "synthesis_conditions", "comparison_mechanism",
    } or not obvious_single_hop(question)


def load_agent_prompts(project_root: str | Path | None) -> dict[str, str]:
    prompts = {"planner": DEFAULT_PLANNER_PROMPT, "auditor": DEFAULT_AUDITOR_PROMPT}
    if project_root is None:
        return prompts
    path = Path(project_root) / AGENT_PROMPT_PATH
    if not path.exists():
        return prompts
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return prompts
    for role in prompts:
        value = raw.get(role)
        if isinstance(value, dict):
            value = value.get("system_prompt")
        if isinstance(value, str) and value.strip():
            prompts[role] = value.strip()
    return prompts


def _call_json(
    system: str, user: str, *, api_key: str, base_url: str, timeout: int, opener,
    max_tokens: int = 1600, allow_model_repair: bool = True,
    salvage_array_key: str = "",
) -> tuple[dict, dict]:
    payload = {
        "model": "deepseek-v4-flash", "messages": [
            {"role": "system", "content": system}, {"role": "user", "content": user},
        ],
        "thinking": {"type": "disabled"}, "response_format": {"type": "json_object"},
        "max_tokens": max_tokens, "stream": False,
    }
    request = urllib.request.Request(
        f"{base_url.rstrip('/')}/chat/completions",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"), method="POST",
        headers={"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"},
    )
    started = time.perf_counter()
    api_calls = 1
    deterministic_salvage = False
    try:
        with opener(request, timeout=timeout) as response:
            data = json.loads(response.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]
        try:
            parsed = _first_json_object(content)
        except (json.JSONDecodeError, TypeError):
            recovered = _complete_array_objects(content, salvage_array_key) if salvage_array_key else []
            if recovered:
                parsed = {salvage_array_key: recovered, "deterministic_json_salvage": True}
                if salvage_array_key == "hypotheses":
                    parsed["selected_candidate_keys"] = [
                        str(row.get("candidate_key") or f"C{index}")
                        for index, row in enumerate(recovered[:4], 1)
                    ]
                deterministic_salvage = True
            elif not allow_model_repair:
                reason = str(data.get("choices", [{}])[0].get("finish_reason") or "unknown")
                digest = hashlib.sha256(str(content).encode("utf-8")).hexdigest()[:12]
                raise DeepSeekError(
                    "研究流程JSON无效；四次生成调用预算禁止追加修复调用"
                    f"（finish_reason={reason}, chars={len(str(content))}, sha256={digest}）"
                )
            else:
                api_calls += 1
                repair_payload = dict(payload)
                repair_payload["messages"] = [
                    *payload["messages"], {"role": "assistant", "content": str(content)},
                    {"role": "user", "content": "上一个JSON存在语法错误。只修复JSON语法并保留原有字段和值；只返回一个合法JSON对象。"},
                ]
                repair_request = urllib.request.Request(
                    f"{base_url.rstrip('/')}/chat/completions",
                    data=json.dumps(repair_payload, ensure_ascii=False).encode("utf-8"), method="POST",
                    headers={"Authorization": f"Bearer {api_key.strip()}", "Content-Type": "application/json"},
                )
                with opener(repair_request, timeout=timeout) as response:
                    repair_data = json.loads(response.read().decode("utf-8"))
                repaired_content = repair_data["choices"][0]["message"]["content"]
                parsed = _first_json_object(repaired_content)
                first_usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
                second_usage = repair_data.get("usage") if isinstance(repair_data.get("usage"), dict) else {}
                data = repair_data
                data["usage"] = {
                    "prompt_tokens": int(first_usage.get("prompt_tokens") or 0) + int(second_usage.get("prompt_tokens") or 0),
                    "completion_tokens": int(first_usage.get("completion_tokens") or 0) + int(second_usage.get("completion_tokens") or 0),
                    "total_tokens": int(first_usage.get("total_tokens") or 0) + int(second_usage.get("total_tokens") or 0),
                }
    except (urllib.error.URLError, urllib.error.HTTPError, http.client.IncompleteRead,
            TimeoutError, KeyError, IndexError, TypeError, json.JSONDecodeError) as error:
        raise DeepSeekError(f"Agent LLM 返回异常：{error}") from error
    if not isinstance(parsed, dict):
        raise DeepSeekError("Agent LLM 没有返回 JSON 对象")
    meta = {
        "api_calls": api_calls,
        "model": str(data.get("model") or "deepseek-v4-flash"),
        "usage": data.get("usage") if isinstance(data.get("usage"), dict) else {},
        "latency_ms": round((time.perf_counter() - started) * 1000, 3),
        "deterministic_json_salvage": deterministic_salvage,
    }
    return parsed, meta


def deterministic_single_plan(question: str) -> dict[str, Any]:
    return {
        "requires_agent": False, "condition_codes": [],
        "question_type": infer_question_type(question), "hop_type": "single_hop",
        "entities": extract_question_entities(question),
        "constraints": {"doi": [], "year": [], "property": [], "other": []},
        "subquestions": [{"id": "Q1", "question": question}],
        "initial_queries": [question],
        "retrieval_lanes": [{"lane": "direct", "query": question, "purpose": "direct answer"}],
        "transfer_dimensions": [], "prompt_id": "deterministic-obvious-single-v0.1",
        "llm_called": False, "grounding_valid": True, "usage": {}, "latency_ms": 0.0,
    }


def plan_question(
    question: str, *, api_key: str, base_url: str = DEFAULT_BASE_URL,
    project_root: str | Path | None = None, timeout: int = 90,
    opener=deepseek_open,
) -> dict[str, Any]:
    task_type = infer_nano_task(question)
    if obvious_single_hop(question) and not needs_semantic_planner(question):
        return deterministic_single_plan(question)
    from .design_routing import PLANNER_CONTRACT
    parsed, meta = _call_json(
        load_agent_prompts(project_root)["planner"] + PLANNER_CONTRACT, f"用户问题：{question}",
        api_key=api_key, base_url=base_url, timeout=timeout, opener=opener,
    )
    allowed = {"multiple_independent_facts", "cross_material_or_paper", "comparison_summary_derivation", "property_synthesis_design"}
    if parsed.get('task_type') == 'synthesis_design':
        task_type = 'synthesis_design'
    codes = [str(value) for value in parsed.get("condition_codes", []) if str(value) in allowed]
    subquestions = [
        {"id": str(item.get("id") or f"Q{index}"), "question": str(item.get("question") or "").strip()}
        for index, item in enumerate(parsed.get("subquestions") or [], 1) if isinstance(item, Mapping)
    ]
    subquestions = [item for item in subquestions if item["question"]]
    if task_type == "synthesis_design" and not subquestions:
        existing = {item["question"] for item in subquestions}
        for facet in design_query_facets(question):
            if facet not in existing:
                subquestions.append({"id": f"Q{len(subquestions) + 1}", "question": facet})
                existing.add(facet)
    valid = bool(subquestions)
    question_type = str(parsed.get("question_type") or infer_question_type(question))
    hop_type = str(parsed.get("hop_type") or infer_hop_type(question))
    if question_type not in QUESTION_TYPES:
        question_type = infer_question_type(question)
    if hop_type not in HOP_TYPES:
        hop_type = infer_hop_type(question)
    allowed_lanes = {"direct", "conceptual_bridge", "analogical"}
    lanes: list[dict[str, str]] = []
    for raw in parsed.get("retrieval_lanes") or []:
        if not isinstance(raw, Mapping):
            continue
        lane = str(raw.get("lane") or "").strip()
        query = str(raw.get("query") or "").strip()
        if lane not in allowed_lanes or not query:
            continue
        lanes.append({
            "lane": lane, "query": query,
            "purpose": str(raw.get("purpose") or "").strip(),
            "transfer_basis": str(raw.get("transfer_basis") or "").strip(),
        })
    initial_queries = [str(v).strip() for v in parsed.get("initial_queries") or [] if str(v).strip()]
    if not lanes:
        lanes = [{"lane": "direct", "query": value, "purpose": "direct answer", "transfer_basis": ""}
                 for value in initial_queries[:3]]
    semantic_transfer_needed = bool(
        task_type in {"synthesis_design", "synthesis_conditions", "comparison_mechanism"}
        or "cross_material_or_paper" in codes
        or parsed.get("transfer_dimensions")
        or hop_type == "multi_hop"
    )
    if semantic_transfer_needed:
        present = {item["lane"] for item in lanes}
        fallback = {
            "direct": question,
            "conceptual_bridge": f"{question} underlying mechanism functional role control variable structure property relationship",
            "analogical": f"{question} analogous material transferable method boundary minimum validation experiment",
        }
        for lane in ("direct", "conceptual_bridge", "analogical"):
            if lane not in present:
                lanes.append({"lane": lane, "query": fallback[lane],
                              "purpose": "fallback semantic transfer lane", "transfer_basis": "requires evidence validation"})
    lane_queries = [item["query"] for item in lanes]
    combined_queries = list(dict.fromkeys([*lane_queries, *initial_queries]))[:6] or [question]
    if task_type == "synthesis_design" and "property_synthesis_design" not in codes:
        codes.append("property_synthesis_design")
    return {
        "task_type": task_type,
        "design_contract": parsed.get('design_contract') if isinstance(parsed.get('design_contract'),dict) else {},
        "requires_agent": bool((parsed.get("requires_agent") and codes and valid) or task_type == "synthesis_design"),
        "question_type": question_type, "hop_type": hop_type,
        "condition_codes": codes, "entities": [str(v) for v in parsed.get("entities") or []],
        "constraints": parsed.get("constraints") if isinstance(parsed.get("constraints"), dict) else {},
        "subquestions": subquestions or [{"id": "Q1", "question": question}],
        "retrieval_lanes": lanes, "initial_queries": combined_queries,
        "transfer_dimensions": [str(v).strip() for v in parsed.get("transfer_dimensions") or [] if str(v).strip()][:8],
        "prompt_id": PLANNER_PROMPT_ID, "llm_called": True, "grounding_valid": valid,
        **meta,
    }


def _audit_user_prompt(question: str, plan: Mapping[str, Any], evidence: Sequence[Mapping[str, Any]]) -> str:
    blocks = []
    for index, item in enumerate(evidence, 1):
        blocks.append(json.dumps({
            "evidence_id": f"E{index}", "doi": item.get("doi"),
            "document_role": item.get("document_role"), "section_path": item.get("section_path"),
            "evidence_role": item.get("evidence_role"),
            "retrieval_lanes": item.get("retrieval_lanes"),
            "source_boundary": {key:item.get(key) for key in ('route_packet_id','source_branch_hint','branch_assignment','packet_budget_omitted')},
            "text": item.get("text_clean") or item.get("text") or "",
        }, ensure_ascii=False))
    return "\n".join([
        f"问题：{question}",
        '各文献包须分别审计；同篇不同样品和对照组不能合并条件。预算裁剪不代表全文无相关步骤。补全某条原样基线用其 DOI 或样品与阶段；寻找其他候选路线或控制机制时使用全库语义检索，不锁定已有 DOI。不能用另一篇论文的步骤填补原样基线。',
        "规划：" + json.dumps({
            "task_contract": plan.get('task_contract'),
            "subquestions": plan.get("subquestions"), "constraints": plan.get("constraints"),
            "retrieval_lanes": plan.get("retrieval_lanes"),
            "transfer_dimensions": plan.get("transfer_dimensions"),
        }, ensure_ascii=False),
        "证据：", *blocks,
    ])


def audit_evidence(
    question: str, plan: Mapping[str, Any], evidence: Sequence[Mapping[str, Any]], *,
    api_key: str, base_url: str = DEFAULT_BASE_URL, project_root: str | Path | None = None,
    timeout: int = 120, opener=deepseek_open,
) -> dict[str, Any]:
    audit_input = _audit_user_prompt(question, plan, evidence)
    system_prompt = load_agent_prompts(project_root)["auditor"]
    reuse_key = input_key(system_prompt, audit_input, base_url, api_key, id(opener), timeout)
    reused = cached_audit(reuse_key)
    if reused is not None:
        return reused
    try:
        parsed, meta = _call_json(
            system_prompt, audit_input,
            api_key=api_key, base_url=base_url, timeout=timeout, opener=opener,
            max_tokens=2600,
        )
    except DeepSeekError as error:
        return {
            "covered_subquestions": [],
            "missing_information": ["Evidence Auditor结构化输出失败，不能确认当前证据充分"],
            "conflicts": [], "evidence_sufficient": False,
            "continue_retrieval": False, "next_queries": [],
            "auditor_codes": ["auditor_format_failure", "incomplete"],
            "invalid_citation_ids": [], "grounding_valid": False,
            "prompt_id": AUDITOR_PROMPT_ID, "llm_error": str(error),
            "audit_input": audit_input,
            "model": None, "usage": {}, "latency_ms": 0.0,
        }
    allowed_ids = {f"E{index}" for index in range(1, len(evidence) + 1)}
    invalid_ids: list[str] = []
    for group in (parsed.get("covered_subquestions") or [], parsed.get("conflicts") or []):
        for item in group if isinstance(group, list) else []:
            if not isinstance(item, Mapping):
                continue
            for evidence_id in item.get("evidence_ids") or []:
                if str(evidence_id) not in allowed_ids and str(evidence_id) not in invalid_ids:
                    invalid_ids.append(str(evidence_id))
    missing = [str(v).strip() for v in parsed.get("missing_information") or [] if str(v).strip()]
    conflicts = [v for v in parsed.get("conflicts") or [] if isinstance(v, Mapping)]
    sufficient = bool(parsed.get("evidence_sufficient")) and not missing and not conflicts and not invalid_ids
    next_queries = [str(v).strip() for v in parsed.get("next_queries") or [] if str(v).strip()][:3]
    result = {
        "covered_subquestions": parsed.get("covered_subquestions") or [],
        "missing_information": missing, "conflicts": conflicts,
        "evidence_sufficient": sufficient,
        "continue_retrieval": bool(parsed.get("continue_retrieval") and not sufficient and next_queries),
        "next_queries": next_queries, "auditor_codes": [str(v) for v in parsed.get("auditor_codes") or []],
        "invalid_citation_ids": invalid_ids, "grounding_valid": not invalid_ids,
        "prompt_id": AUDITOR_PROMPT_ID, "llm_called": True, "audit_input": audit_input, **meta,
    }
    remember_audit(reuse_key, result)
    return result


RESEARCH_PLANNER_PROMPT = """你是科研构思流程的统一规划器，只规划，不回答问题。
从用户目标中提取研究目标、硬约束、未知约束和可控变量。安排最多4个文本探索子问题，分别覆盖：目标体系基线、机制、异常/反例、可迁移思路；同时安排四个图谱算子：target_backchain、cross_paper_bridge、mechanism_analogy、conflict_comparison。
未提供的材料、设备或数值必须标为 unknown，不能用模型记忆补齐。只输出JSON：
{"task_type":"research_design","goal":"","hard_constraints":[],"unknown_constraints":[],"controllable_variables":[],"text_subquestions":[{"purpose":"baseline|mechanism|anomaly_counterexample|transfer","query":""}],"graph_tasks":[{"operator":"target_backchain|cross_paper_bridge|mechanism_analogy|conflict_comparison","query":""}],"prompt_id":"nano-research-planner-v1"}
"""

RESEARCH_DRAFT_PROMPT = """你是科研假说生成者。输入只包含可追溯原文证据、图谱关系路径、条件、反例和缺口。
形成最多12个机制不同的假说草案，并选出最多4个值得深入的候选。没有论文直接给出结论不是淘汰理由；但必须分别写清前提证据、迁移条件、新推断、独特预测和否定条件。
保持紧凑：每个文本字段最多160个汉字，每个列表最多3项；宁可少于12个完整候选，也不要截断JSON。
严禁把系统假说写成文献事实，严禁创建输入中不存在的ER_/RP_编号。只输出JSON：
{"hypotheses":[{"candidate_key":"C1","target":"","intervention":"","expected_mechanism":"","expected_outcome":"","premise_ids":["ER_..."],"relation_path_ids":["RP_..."],"new_inference":"","competing_explanations":[],"discriminating_predictions":[],"falsification_conditions":[],"execution_gaps":[],"mechanism_key":"","selection_reason":""}],"selected_candidate_keys":["C1"],"eliminated":[{"candidate_key":"","reason":""}],"prompt_id":"nano-research-hypothesis-draft-v1"}
"""

RESEARCH_CRITIC_PROMPT = """你是独立科研批评者。只做一次集中批评与修订，不发起检索。
对每个深入候选检查：最强竞争解释、适用边界、混淆因素、判别实验、否定条件、前提是否可靠。缺少直接论文支持不能单独判死；若实质改变干预、机制或结果，设置substantive_change=true并说明旧查新结论失效。只输出JSON：
{"revisions":[{"hypothesis_id":"HYP_...","substantive_change":false,"target":"","intervention":"","expected_mechanism":"","expected_outcome":"","competing_explanations":[],"discriminating_predictions":[],"falsification_conditions":[],"confounders":[],"unresolved_gaps":[],"critique":""}],"prompt_id":"nano-research-critic-v1"}
"""


def plan_research_question(
    question: str, *, api_key: str, base_url: str = DEFAULT_BASE_URL,
    timeout: int = 90, opener=deepseek_open,
) -> dict[str, Any]:
    try:
        parsed, meta = _call_json(
            RESEARCH_PLANNER_PROMPT, f"用户研究目标：{question}", api_key=api_key,
            base_url=base_url, timeout=timeout, opener=opener, max_tokens=2200,
            allow_model_repair=False,
        )
    except DeepSeekError as error:
        suffixes = {
            "baseline": "目标体系 基线 实验 条件",
            "mechanism": "机制 因果 解释",
            "anomaly_counterexample": "异常 失败 局限 反例 冲突",
            "transfer": "类似体系 可迁移机制 适用边界",
        }
        graph_suffixes = {
            "target_backchain": "目标性质 反推 可控变量 前提",
            "cross_paper_bridge": "跨论文 桥接 中间机制",
            "mechanism_analogy": "机制类比 迁移条件 边界",
            "conflict_comparison": "相反趋势 条件差异 反例",
        }
        return {
            "task_type": "research_design", "goal": question,
            "hard_constraints": [question],
            "unknown_constraints": ["未由用户提供的材料、设备和数值条件均为 unknown"],
            "controllable_variables": [],
            "text_subquestions": [{"purpose": key, "query": f"{question} {value}"}
                                  for key, value in suffixes.items()],
            "graph_tasks": [{"operator": key, "query": f"{question} {value}"}
                            for key, value in graph_suffixes.items()],
            "prompt_id": RESEARCH_PLANNER_PROMPT_ID,
            "llm_called": True, "api_calls": 1, "usage": {}, "latency_ms": 0.0,
            "generation_failure": str(error),
            "planner_status": "deterministic_fallback_without_scientific_inference",
        }
    allowed_purposes = ("baseline", "mechanism", "anomaly_counterexample", "transfer")
    allowed_operators = ("target_backchain", "cross_paper_bridge", "mechanism_analogy", "conflict_comparison")
    text_subquestions = []
    for purpose in allowed_purposes:
        raw = next((row for row in parsed.get("text_subquestions") or []
                    if isinstance(row, Mapping) and row.get("purpose") == purpose), None)
        if raw and str(raw.get("query") or "").strip():
            text_subquestions.append({"purpose": purpose, "query": str(raw["query"]).strip()})
    graph_tasks = []
    for operator in allowed_operators:
        raw = next((row for row in parsed.get("graph_tasks") or []
                    if isinstance(row, Mapping) and row.get("operator") == operator), None)
        if raw and str(raw.get("query") or "").strip():
            graph_tasks.append({"operator": operator, "query": str(raw["query"]).strip()})
    return {
        "task_type": "research_design",
        "goal": str(parsed.get("goal") or question).strip(),
        "hard_constraints": [str(v) for v in parsed.get("hard_constraints") or []][:16],
        "unknown_constraints": [str(v) for v in parsed.get("unknown_constraints") or []][:16],
        "controllable_variables": [str(v) for v in parsed.get("controllable_variables") or []][:16],
        "text_subquestions": text_subquestions,
        "graph_tasks": graph_tasks,
        "prompt_id": RESEARCH_PLANNER_PROMPT_ID,
        "llm_called": True,
        **meta,
    }


def draft_research_hypotheses(
    question: str, context: Mapping[str, Any], *, api_key: str,
    base_url: str = DEFAULT_BASE_URL, timeout: int = 150, opener=deepseek_open,
) -> dict[str, Any]:
    user = json.dumps({"question": question, **dict(context)}, ensure_ascii=False, default=str)
    try:
        parsed, meta = _call_json(
            RESEARCH_DRAFT_PROMPT, user, api_key=api_key, base_url=base_url,
            timeout=timeout, opener=opener, max_tokens=9000, allow_model_repair=False,
            salvage_array_key="hypotheses",
        )
    except DeepSeekError as error:
        return {
            "hypotheses": [], "selected_candidate_keys": [], "eliminated": [],
            "invalid_source_ids": [], "prompt_id": RESEARCH_DRAFT_PROMPT_ID,
            "llm_called": True, "api_calls": 1, "usage": {}, "latency_ms": 0.0,
            "generation_failure": str(error),
            "output_status": "evidence_only_no_hypothesis_draft",
        }
    allowed_evidence = set(context.get("allowed_evidence_ids") or [])
    allowed_paths = set(context.get("allowed_relation_path_ids") or [])
    hypotheses = []
    invalid_ids = []
    seen_mechanisms = set()
    for index, raw in enumerate(parsed.get("hypotheses") or [], 1):
        if not isinstance(raw, Mapping):
            continue
        mechanism = str(raw.get("mechanism_key") or raw.get("expected_mechanism") or "").strip().casefold()
        if not mechanism or mechanism in seen_mechanisms:
            continue
        seen_mechanisms.add(mechanism)
        premises = []
        for value in raw.get("premise_ids") or []:
            value = str(value)
            if value in allowed_evidence:
                premises.append(value)
            else:
                invalid_ids.append(value)
        paths = []
        for value in raw.get("relation_path_ids") or []:
            value = str(value)
            if value in allowed_paths:
                paths.append(value)
            else:
                invalid_ids.append(value)
        hypotheses.append({
            "candidate_key": str(raw.get("candidate_key") or f"C{index}"),
            "target": str(raw.get("target") or ""),
            "intervention": str(raw.get("intervention") or ""),
            "expected_mechanism": str(raw.get("expected_mechanism") or ""),
            "expected_outcome": str(raw.get("expected_outcome") or ""),
            "premise_ids": premises, "relation_path_ids": paths,
            "new_inference": str(raw.get("new_inference") or ""),
            "competing_explanations": [str(v) for v in raw.get("competing_explanations") or []][:6],
            "discriminating_predictions": [str(v) for v in raw.get("discriminating_predictions") or []][:8],
            "falsification_conditions": [str(v) for v in raw.get("falsification_conditions") or []][:6],
            "execution_gaps": [str(v) for v in raw.get("execution_gaps") or []][:8],
            "mechanism_key": mechanism,
            "selection_reason": str(raw.get("selection_reason") or ""),
        })
        if len(hypotheses) >= 12:
            break
    valid_keys = {row["candidate_key"] for row in hypotheses}
    selected = [str(value) for value in parsed.get("selected_candidate_keys") or []
                if str(value) in valid_keys][:4]
    return {
        "hypotheses": hypotheses, "selected_candidate_keys": selected,
        "eliminated": [dict(row) for row in parsed.get("eliminated") or [] if isinstance(row, Mapping)],
        "invalid_source_ids": list(dict.fromkeys(invalid_ids)),
        "prompt_id": RESEARCH_DRAFT_PROMPT_ID, "llm_called": True, **meta,
    }


def critique_research_hypotheses(
    context: Mapping[str, Any], *, api_key: str, base_url: str = DEFAULT_BASE_URL,
    timeout: int = 150, opener=deepseek_open,
) -> dict[str, Any]:
    try:
        parsed, meta = _call_json(
            RESEARCH_CRITIC_PROMPT, json.dumps(dict(context), ensure_ascii=False, default=str),
            api_key=api_key, base_url=base_url, timeout=timeout, opener=opener,
            max_tokens=6500, allow_model_repair=False, salvage_array_key="revisions",
        )
    except DeepSeekError as error:
        return {
            "revisions": [], "prompt_id": RESEARCH_CRITIC_PROMPT_ID,
            "llm_called": True, "api_calls": 1, "usage": {}, "latency_ms": 0.0,
            "generation_failure": str(error),
            "output_status": "unrevised_candidates_released_with_gap",
        }
    allowed = set(context.get("allowed_hypothesis_ids") or [])
    revisions = []
    for raw in parsed.get("revisions") or []:
        if not isinstance(raw, Mapping) or str(raw.get("hypothesis_id") or "") not in allowed:
            continue
        revisions.append({
            key: raw.get(key) for key in (
                "hypothesis_id", "substantive_change", "target", "intervention",
                "expected_mechanism", "expected_outcome", "competing_explanations",
                "discriminating_predictions", "falsification_conditions", "confounders",
                "unresolved_gaps", "critique",
            )
        })
    return {"revisions": revisions, "prompt_id": RESEARCH_CRITIC_PROMPT_ID,
            "llm_called": True, **meta}


def prompt_manifest() -> dict[str, Any]:
    return {
        "planner_prompt_id": PLANNER_PROMPT_ID, "auditor_prompt_id": AUDITOR_PROMPT_ID,
        "research_planner_prompt_id": RESEARCH_PLANNER_PROMPT_ID,
        "research_draft_prompt_id": RESEARCH_DRAFT_PROMPT_ID,
        "research_critic_prompt_id": RESEARCH_CRITIC_PROMPT_ID,
        "active_override": str(AGENT_PROMPT_PATH),
        "roles_are_independently_versioned": True,
    }
