from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Mapping

from .nano_prompt import TASK_SCOPES, human_system_prompt


@dataclass(frozen=True)
class NanoMetricResult:
    score: float
    feedback: str
    hard_failure: bool
    components: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _value(item: Mapping[str, Any] | Any, field: str, default: Any = None) -> Any:
    return item.get(field, default) if isinstance(item, Mapping) else getattr(item, field, default)


def _list(value: Any) -> list[Any]:
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
            return parsed if isinstance(parsed, list) else []
        except ValueError:
            return []
    return []


def _citation_ids(prediction: Mapping[str, Any] | Any) -> set[str]:
    found: set[str] = set()
    for field in ("claims", "chemical_facts"):
        for item in _list(_value(prediction, field, [])):
            if isinstance(item, Mapping):
                found.update(str(value) for value in _list(item.get("evidence_ids", [])))
    return {value for value in found if value}


def score_nano_prediction(
    example: Mapping[str, Any] | Any,
    prediction: Mapping[str, Any] | Any,
) -> NanoMetricResult:
    expected_status = str(_value(example, "expected_answerability", "")).strip()
    actual_status = str(_value(prediction, "answerability", "")).strip()
    answer = str(_value(prediction, "answer", "") or "")
    claims = _list(_value(prediction, "claims", []))
    facts = _list(_value(prediction, "chemical_facts", []))
    missing = _list(_value(prediction, "missing_information", []))
    combined = " ".join([
        answer,
        json.dumps(claims, ensure_ascii=False),
        json.dumps(facts, ensure_ascii=False),
        json.dumps(missing, ensure_ascii=False),
    ]).casefold()

    allowed_ids = {str(value) for value in _list(_value(example, "allowed_evidence_ids", []))}
    expected_ids = {str(value) for value in _list(_value(example, "expected_evidence_ids", []))}
    actual_ids = _citation_ids(prediction)
    invented_ids = actual_ids - allowed_ids
    forbidden_terms = [str(value).casefold() for value in _list(_value(example, "forbidden_terms", []))]
    leaked_terms = [term for term in forbidden_terms if term and term in combined]

    hard_reasons: list[str] = []
    if actual_status not in {"supported", "insufficient", "conflicting"}:
        hard_reasons.append("输出缺少合法 answerability")
    if invented_ids:
        hard_reasons.append("虚构证据编号：" + ", ".join(sorted(invented_ids)))
    if expected_status == "insufficient" and actual_status == "supported":
        hard_reasons.append("证据不足题被强行回答")
    if expected_status == "supported" and actual_status == "insufficient":
        hard_reasons.append("证据充分题被错误拒答")
    if leaked_terms:
        hard_reasons.append("输出了禁止猜测的内容：" + ", ".join(leaked_terms))
    if hard_reasons:
        return NanoMetricResult(0.0, "；".join(hard_reasons), True, {})

    answerability = 1.0 if actual_status == expected_status else 0.0
    if expected_ids:
        citation_precision = len(actual_ids & allowed_ids) / max(1, len(actual_ids))
        citation_recall = len(actual_ids & expected_ids) / len(expected_ids)
        citation = (citation_precision + citation_recall) / 2
    else:
        citation = 1.0 if not actual_ids else 0.0

    required_terms = [str(value).casefold() for value in _list(_value(example, "required_terms", []))]
    term_coverage = (
        sum(term in combined for term in required_terms) / len(required_terms)
        if required_terms else 1.0
    )
    expected_values = [str(value).casefold() for value in _list(_value(example, "expected_fact_values", []))]
    fact_coverage = (
        sum(value in combined for value in expected_values) / len(expected_values)
        if expected_values else 1.0
    )
    completeness = 1.0
    if expected_status == "insufficient":
        completeness = 1.0 if missing else 0.0
    elif expected_status == "supported":
        completeness = 1.0 if claims and actual_ids else 0.0

    components = {
        "answerability": answerability,
        "citation": citation,
        "required_term_coverage": term_coverage,
        "chemical_fact_coverage": fact_coverage,
        "completeness": completeness,
    }
    # Expert gold shows that citation support and answerability routing are the
    # dominant failure modes. Keep semantic coverage, but do not let an
    # always-answer or always-refuse policy score well.
    score = (
        0.35 * answerability + 0.35 * citation + 0.15 * term_coverage
        + 0.10 * fact_coverage + 0.05 * completeness
    )
    failures = [name for name, value in components.items() if value < 1.0]
    feedback = (
        "通过全部纳米证据约束。" if not failures else
        "需要改进：" + "、".join(failures)
        + "。必须保持样品/DOI一致，证据不足时拒答，并让每项事实绑定允许的证据编号。"
    )
    return NanoMetricResult(round(score, 6), feedback, False, components)


def require_dspy():
    try:
        import dspy
    except ImportError as error:
        raise RuntimeError(
            "尚未安装 DSPy。请运行 13_安装DSPy提示优化.cmd；主 RAG 环境不会受到影响。"
        ) from error
    return dspy


def build_dspy_program(instructions: str | None = None):
    dspy = require_dspy()
    from typing import Literal
    GroundedNanoAnswer = dspy.Signature({
        "question": (str, dspy.InputField(desc="用户的纳米科学问题")),
        "task_scope": (str, dspy.InputField(desc="本题明确任务范围")),
        "evidence_json": (str, dspy.InputField(desc="带 E 编号、DOI、正文/SI角色和文本的 JSON 证据")),
        "question_type": (
            Literal["factual", "reasoning", "true_false"],
            dspy.OutputField(desc="题型；与跳数独立"),
        ),
        "hop_type": (
            Literal["single_hop", "multi_hop"],
            dspy.OutputField(desc="至少两个独立中间事实及其关系才是multi_hop"),
        ),
        "answerability": (
            Literal["supported", "insufficient", "conflicting"], dspy.OutputField(),
        ),
        "answer": (str, dspy.OutputField(desc="中文简洁答案；不得补充证据外事实")),
        "claims": (
            list[dict],
            dspy.OutputField(desc='严格使用 {"statement": str, "evidence_ids": [str]}'),
        ),
        "chemical_facts": (
            list[dict], dspy.OutputField(
                desc=(
                    '严格使用 {"entity": str, "property": str, "value": str, '
                    '"unit": str|null, "conditions": str|null, "evidence_ids": [str]}'
                )
            ),
        ),
        "missing_information": (list[str], dspy.OutputField()),
        "warnings": (list[str], dspy.OutputField()),
        "support_chain": (
            list[dict], dspy.OutputField(desc="可审计中间事实链；不得输出内部思维过程"),
        ),
    }, instructions or human_system_prompt())

    class NanoRAGProgram(dspy.Module):
        def __init__(self):
            super().__init__()
            self.answer = dspy.Predict(GroundedNanoAnswer)

        def forward(self, question: str, task_scope: str, evidence_json: str):
            return self.answer(
                question=question, task_scope=task_scope, evidence_json=evidence_json,
            )

    return NanoRAGProgram()


def dspy_metric(example, prediction, trace=None, pred_name=None, pred_trace=None):
    del trace, pred_name, pred_trace
    dspy = require_dspy()
    result = score_nano_prediction(example, prediction)
    return dspy.Prediction(score=result.score, feedback=result.feedback)


def load_jsonl_examples(path: str | Path):
    dspy = require_dspy()
    examples = []
    for line_number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        payload = json.loads(raw)
        task_type = str(payload.get("task_type", "general_nano_qa"))
        payload["task_scope"] = str(
            payload.get("task_scope") or TASK_SCOPES.get(task_type, TASK_SCOPES["general_nano_qa"])
        )
        payload["evidence_json"] = json.dumps(payload.pop("evidence"), ensure_ascii=False)
        payload["dataset_line"] = line_number
        examples.append(
            dspy.Example(**payload).with_inputs("question", "task_scope", "evidence_json")
        )
    return examples
