"""Property-driven, literature-grounded synthesis design instructions."""
from __future__ import annotations

from typing import Any, Mapping, Sequence


DESIGN_PROMPT_ID = "nano-property-driven-synthesis-design-v0.3"

DESIGN_INSTRUCTIONS = """目标性质驱动合成设计专用规则：
1. 先把用户目标拆成材料类别、目标性质与定量阈值、尺寸/形貌/晶相/表面化学约束、规模和设备约束；没有给出的约束必须列为待确认项。
2. 先检索并列出文献中真正达到或最接近目标性质的候选样品；每个候选必须引用其性质、测量条件和样品身份，不能只凭标题或摘要选路线。
3. 选择主文献路线后，只能从同一 DOI/context 的正文与 SI 恢复“文献原样基线方案”。基线方案必须完整覆盖：试剂与规格、储备液、浓度/用量/摩尔比、容器与设备、加料顺序和速率、混合方式、温度、时间、气氛、老化、分离、洗涤、干燥/重分散、保存。
4. 输出逐步 SOP。每一步写清操作、关键参数、观察到的终点/现象、直接证据ID；不允许把表征条件混进合成步骤。
5. 单列“目标性质调控依据”：只报告文献直接支持的变量→结构→性质关系。相关性不得升级为确定因果。
6. 如需跨文献借鉴，只能放进“待验证适配建议”，逐条写明来源 DOI、改变的变量、保持不变的变量、风险和最小验证实验。不得把跨文献拼接后的方案称为文献原样方案。
6a. conceptual_bridge/analogical 证据即使来自不同材料体系或研究场景，也应提取其中可迁移的功能角色、控制变量、结构-性质关系、操作模块或验证方法；同时明确哪些部分因材料、反应机理、尺度或边界条件不同而不能直接外推。
7. 给出质量控制与验收表：中间体检查、最终形貌/尺寸/晶相/表面、目标性质的测量方法与文献阈值，并绑定证据。
8. 给出失败模式、排查顺序、安全与放大注意事项；只有文献证据支持时才写具体结论，否则明确标为缺失或一般性实验室风险提醒。
9. 任一关键槽位（核心前驱体用量、关键步骤顺序、关键温度/时间、纯化方法、目标性质验收方法）缺证据时，answerability 必须为 insufficient，不得宣称“可直接照做”。但仍应完整呈现已证实部分和精确缺口。
10. 关键操作和参数必须完整、事实可追溯；叙述导读与结构化方案分工，不重复抄写同一套配方，缺失集中列出，不能用篇幅换取臆测。"""

CONFIDENCE_INSTRUCTIONS = """路线置信度规则：
- 对每条候选路线分别给 evidence_role=direct|conceptual_bridge|analogical、evidence_confidence=high|medium|low 和 confidence_basis；它表示证据链完整度，不是成功率，禁止捏造百分比。
- high：同一 DOI/context 同时直接支持目标性质、样品身份和完整关键步骤；medium：性质与主要步骤有直接证据但存在明确缺口；low：仅支持概念、相近材料、模拟关系或跨文献适配。
- conceptual_bridge/analogical 路线必须填写 transferable_elements、nontransferable_differences 和 minimum_transfer_validation；缺少这三项时不得进入基线配方，只能作为待验证候选。
- “更好方法”必须分成 proposed_optimized_route，清楚标记为新设计假设，不得冒充论文原样配方。逐个说明继承的基线、只改变的变量、预期依据、风险、最小对照组与判废标准。
- 若无法证明它更好，使用“有待验证的候选优化”，不能写成确定优于现有路线。"""


DESIGN_OUTPUT_SCHEMA = """额外输出 synthesis_plan 对象：
{
  "design_status":"literature_exact|literature_adapted_needs_validation|insufficient",
  "target_specification":{"material":"","property":"","target_value":"","constraints":[],"unresolved_constraints":[]},
  "candidate_literature_routes":[{"sample":"","doi":"","achieved_property":"","measurement_conditions":"","selection_reason":"","evidence_role":"direct|conceptual_bridge|analogical","transferable_elements":[],"nontransferable_differences":[],"minimum_transfer_validation":[],"evidence_confidence":"high|medium|low","confidence_basis":"","evidence_ids":[]}],
  "selected_baseline":{"sample":"","doi":"","why_selected":"","evidence_role":"direct","evidence_confidence":"high|medium|low","confidence_basis":"","evidence_ids":[]},
  "reagents_and_stock_solutions":[{"name":"","role":"","purity_or_specification":null,"concentration":null,"amount":null,"evidence_ids":[]}],
  "equipment_and_setup":[{"item":"","specification":null,"evidence_ids":[]}],
  "stepwise_sop":[{"step":1,"stage":"","operation":"","critical_parameters":[],"endpoint_or_observation":null,"evidence_ids":[]}],
  "purification_and_storage":[{"operation":"","parameters":[],"evidence_ids":[]}],
  "property_control_map":[{"variable":"","structural_effect":"","property_effect":"","evidence_strength":"direct|correlative|hypothesis","evidence_ids":[]}],
  "quality_control":[{"checkpoint":"","method":"","acceptance_criterion":"","evidence_ids":[]}],
  "adaptations_to_validate":[{"change":"","literature_basis":"","risk":"","minimum_validation":"","evidence_ids":[]}],
  "proposed_optimized_route":{"status":"new_design_hypothesis","baseline_doi":"","controlled_changes":[],"expected_benefit_basis":[],"risks":[],"minimum_factorial_experiment":[],"rejection_criteria":[],"evidence_confidence":"low","evidence_ids":[]},
  "failure_modes":[{"symptom":"","probable_cause":"","corrective_action":"","evidence_ids":[]}],
  "safety_and_scale_up":[],
  "critical_missing_information":[]
}"""


def design_prompt_addendum() -> str:
    return f"\n\n本题使用提示版本：{DESIGN_PROMPT_ID}\n{DESIGN_INSTRUCTIONS}\n{CONFIDENCE_INSTRUCTIONS}\n\n{DESIGN_OUTPUT_SCHEMA}"


def design_query_facets(question: str) -> list[str]:
    """Generate deterministic retrieval facets; the LLM planner may refine them."""
    return [
        f"{question} target property achieved sample quantitative performance measurement conditions",
        f"{question} experimental section synthesis procedure precursor concentration amount temperature time",
        f"{question} supporting information purification washing centrifugation drying storage",
        f"{question} morphology structure property relationship optimization parameter",
        f"{question} characterization quality control acceptance criterion troubleshooting",
    ]


def design_completeness(plan: Mapping[str, Any] | None) -> dict[str, Any]:
    value = dict(plan or {})
    def records(name: str) -> list[Mapping[str, Any]]:
        return [item for item in value.get(name) or [] if isinstance(item, Mapping)]

    def cited(item: Mapping[str, Any]) -> bool:
        return bool(item.get("evidence_ids"))

    routes = [item for item in value.get("candidate_literature_routes") or [] if isinstance(item, Mapping)]
    route_confidence = bool(routes) and all(
        str(item.get("evidence_confidence") or "") in {"high", "medium", "low"}
        and bool(str(item.get("confidence_basis") or "").strip())
        and str(item.get("evidence_role") or "") in {"direct", "conceptual_bridge", "analogical"}
        for item in routes
    )
    transfer_boundaries = all(
        bool(item.get("transferable_elements"))
        and bool(item.get("nontransferable_differences"))
        and bool(item.get("minimum_transfer_validation"))
        for item in routes
        if str(item.get("evidence_role") or "") in {"conceptual_bridge", "analogical"}
    )
    baseline = value.get("selected_baseline") if isinstance(value.get("selected_baseline"), Mapping) else {}
    baseline_confidence = bool(baseline) and (
        str(baseline.get("evidence_role") or "") == "direct"
        and
        str(baseline.get("evidence_confidence") or "") in {"high", "medium", "low"}
        and bool(str(baseline.get("confidence_basis") or "").strip())
        and cited(baseline)
    )
    reagent_rows = records("reagents_and_stock_solutions")
    reagent_slots = bool(reagent_rows) and all(
        bool(str(item.get("name") or "").strip())
        and bool(str(item.get("role") or "").strip())
        and any(item.get(field) not in (None, "", []) for field in (
            "purity_or_specification", "concentration", "amount", "molar_ratio",
        ))
        and cited(item) for item in reagent_rows
    )
    sop_rows = records("stepwise_sop")
    sop_slots = bool(sop_rows) and all(
        bool(str(item.get("operation") or "").strip())
        and bool(item.get("critical_parameters")) and cited(item) for item in sop_rows
    )
    purification_rows = records("purification_and_storage")
    purification_slots = bool(purification_rows) and all(
        bool(str(item.get("operation") or "").strip())
        and bool(item.get("parameters")) and cited(item) for item in purification_rows
    )
    quality_rows = records("quality_control")
    quality_slots = bool(quality_rows) and all(
        bool(str(item.get("checkpoint") or "").strip())
        and bool(str(item.get("method") or "").strip())
        and bool(str(item.get("acceptance_criterion") or "").strip())
        and cited(item) for item in quality_rows
    )
    optimized = value.get("proposed_optimized_route")
    optimized_route_validation = not optimized or (isinstance(optimized, Mapping) and all((
        str(optimized.get("status") or "") == "new_design_hypothesis",
        bool(optimized.get("controlled_changes")),
        bool(optimized.get("expected_benefit_basis")),
        bool(optimized.get("risks")),
        bool(optimized.get("minimum_factorial_experiment")),
        bool(optimized.get("rejection_criteria")),
        str(optimized.get("evidence_confidence") or "") == "low",
        cited(optimized),
    )))
    required = {
        "target_specification": bool(value.get("target_specification")),
        "candidate_literature_routes": bool(value.get("candidate_literature_routes")),
        "selected_baseline": bool(value.get("selected_baseline")),
        "reagents_and_stock_solutions": reagent_slots,
        "stepwise_sop": sop_slots,
        "purification_and_storage": purification_slots,
        "quality_control": quality_slots,
        "route_confidence_and_role": route_confidence,
        "selected_baseline_confidence": baseline_confidence,
        "transfer_boundaries": transfer_boundaries,
        "optimized_route_validation": optimized_route_validation,
    }
    score = sum(required.values()) / len(required)
    return {"score": round(score, 6), "checks": required,
            "missing_sections": [name for name, present in required.items() if not present]}
