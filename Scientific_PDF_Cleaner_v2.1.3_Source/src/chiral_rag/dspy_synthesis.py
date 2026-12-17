"""DSPy program and gold-label metric for synthesis prompt optimization."""
from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from typing import Any, Mapping

from .dspy_nano import _list, _value, require_dspy
from .synthesis_extraction import SYNTHESIS_INSTRUCTIONS


DEFAULT_CHARACTERIZATION_TERMS = (
    "pxrd", "xrd", "nmr", "raman", "infrared", "ftir", "uv-vis", "uv–vis",
    "circular dichroism", "cpl", "photoluminescence", "tga", "dsc",
    "mass spectrum", "tem image", "sem image", "lattice parameter", "g-factor",
)


@dataclass(frozen=True)
class SynthesisMetricResult:
    score: float
    obedience: float
    feedback: str
    hard_failure: bool
    components: dict[str, float]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _evidence_ids(value: Any) -> set[str]:
    found: set[str] = set()
    if isinstance(value, Mapping):
        for key, child in value.items():
            if key == "evidence_ids":
                found.update(str(item) for item in _list(child))
            else:
                found.update(_evidence_ids(child))
    elif isinstance(value, (list, tuple)):
        for child in value:
            found.update(_evidence_ids(child))
    return {item for item in found if item}


def score_synthesis_prediction(example: Mapping[str, Any] | Any, prediction: Mapping[str, Any] | Any) -> SynthesisMetricResult:
    expected_status = str(_value(example, "expected_answerability", "")).strip()
    actual_status = str(_value(prediction, "answerability", "")).strip()
    materials = _list(_value(prediction, "materials", []))
    answer = str(_value(prediction, "answer", "") or "")
    missing = _list(_value(prediction, "missing_information", []))
    condition_text = json.dumps(materials, ensure_ascii=False).casefold()
    evaluation_text = (answer + " " + condition_text).casefold()
    allowed_ids = {str(v) for v in _list(_value(example, "allowed_evidence_ids", []))}
    expected_ids = {str(v) for v in _list(_value(example, "expected_evidence_ids", []))}
    actual_ids = _evidence_ids(materials)
    invented = actual_ids - allowed_ids
    char_terms = [str(v).casefold() for v in _list(_value(example, "forbidden_characterization_terms", []))]
    char_terms = char_terms or list(DEFAULT_CHARACTERIZATION_TERMS)
    contamination = [term for term in char_terms if term and term in condition_text]
    forbidden = [str(v).casefold() for v in _list(_value(example, "forbidden_terms", []))]
    leaked = [term for term in forbidden if term and term in evaluation_text]
    hard = []
    if actual_status not in {"supported", "insufficient", "conflicting"}:
        hard.append("answerability 非法")
    if invented:
        hard.append("虚构证据编号：" + ", ".join(sorted(invented)))
    if expected_status == "insufficient" and actual_status == "supported":
        hard.append("证据不足题被强行回答")
    if contamination:
        hard.append("合成字段混入表征数据：" + ", ".join(contamination))
    if leaked:
        hard.append("输出禁止内容：" + ", ".join(leaked))
    if hard:
        return SynthesisMetricResult(0.0, 0.0, "；".join(hard), True, {})
    required = [str(v).casefold() for v in _list(_value(example, "required_terms", []))]
    values = [str(v).casefold() for v in _list(_value(example, "expected_fact_values", []))]
    expected_terms = required + [v for v in values if v not in required]
    completeness = (sum(v in evaluation_text for v in expected_terms) / len(expected_terms)) if expected_terms else 1.0
    if expected_status == "insufficient":
        completeness = 1.0 if actual_status == "insufficient" and missing else 0.0
    characterization_free = 1.0
    obedience = completeness * characterization_free
    answerability = 1.0 if actual_status == expected_status else 0.0
    if expected_ids:
        precision = len(actual_ids & allowed_ids) / max(1, len(actual_ids))
        recall = len(actual_ids & expected_ids) / len(expected_ids)
        citation = (precision + recall) / 2
    else:
        citation = 1.0 if not actual_ids else 0.0
    components = {"completeness": completeness, "characterization_free": characterization_free,
                  "obedience": obedience, "answerability": answerability, "citation": citation}
    score = 0.60 * obedience + 0.25 * citation + 0.15 * answerability
    failures = [name for name, value in components.items() if value < 1.0]
    feedback = "通过全部合成条件约束。" if not failures else "需要改进：" + "、".join(failures)
    return SynthesisMetricResult(round(score, 6), round(obedience, 6), feedback, False, components)


def build_synthesis_dspy_program():
    dspy = require_dspy()
    from typing import Literal
    signature = dspy.Signature({
        "question": (str, dspy.InputField()),
        "evidence_json": (str, dspy.InputField(desc="同一 DOI 的正文和 SI 编号证据")),
        "answerability": (Literal["supported", "insufficient", "conflicting"], dspy.OutputField()),
        "answer": (str, dspy.OutputField()),
        "materials": (list[dict], dspy.OutputField(desc="动态材料数组；每种材料包含有序 synthesis_steps 和 evidence_ids")),
        "missing_information": (list[str], dspy.OutputField()),
        "warnings": (list[str], dspy.OutputField()),
    }, SYNTHESIS_INSTRUCTIONS)

    class SynthesisProgram(dspy.Module):
        def __init__(self):
            super().__init__()
            self.extract = dspy.Predict(signature)

        def forward(self, question: str, evidence_json: str):
            return self.extract(question=question, evidence_json=evidence_json)
    return SynthesisProgram()


def synthesis_dspy_metric(example, prediction, trace=None, pred_name=None, pred_trace=None):
    del trace, pred_name, pred_trace
    dspy = require_dspy()
    result = score_synthesis_prediction(example, prediction)
    return dspy.Prediction(score=result.score, feedback=result.feedback)


def load_synthesis_examples(path):
    dspy = require_dspy()
    examples = []
    for line_number, raw in enumerate(open(path, encoding="utf-8"), 1):
        if not raw.strip():
            continue
        payload = json.loads(raw)
        payload["evidence_json"] = json.dumps(payload.pop("evidence"), ensure_ascii=False)
        payload["dataset_line"] = line_number
        examples.append(dspy.Example(**payload).with_inputs("question", "evidence_json"))
    return examples
