"""Prompt and scoring helpers for synthesis-condition extraction."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping, Sequence


SYNTHESIS_PROMPT_ID = "nano-synthesis-conditions-v0.2"
ACTIVE_SYNTHESIS_PROMPT_PATH = Path("data/prompt_optimization/synthesis/active_prompt.json")

SYNTHESIS_INSTRUCTIONS = """合成条件专用规则：
1. 先枚举证据中明确出现的每一种目标材料或样品；材料数量不设上限，禁止合并不同样品、对照组、对映体、形貌、批次或 DOI。
2. 对每种材料单独提取全部合成步骤；按实际顺序区分种子制备、颗粒生长、手性诱导、老化、纯化、洗涤和干燥。
3. 可提取前驱体、试剂、配体/表面活性剂、溶剂、用量/浓度、温度、时间、气氛、pH、加料顺序、设备、后处理、洗涤、干燥和产率；其它字段只能放入 other_conditions。
4. 严禁把实验表征或性质数据作为合成条件，包括但不限于 XRD/PXRD、NMR、IR、Raman、UV-vis、CD、CPL、PL、TGA/DSC、质谱、元素分析、显微镜、粒径、晶格参数、光谱峰、寿命、g-factor 和性能测试。
5. 不得把配体、有机中间体或校准物自身的合成条件当成目标纳米材料的条件，除非用户明确要求。
6. 原文没有给出的信息必须为 null 或空数组；不得凭空推断或补全。允许用证据中直接给出的全部操作数进行透明换算或计算，但必须展示公式并标注为“由文献数值计算”，不得伪称原文直接值。每个步骤都必须绑定 evidence_ids。
7. 完整性必须相对于用户要求和该文献实际工艺判断。若工艺以重分散结束，就不能因没有干燥步骤而判不完整；用户没有询问产率时，缺少产率不能单独导致 insufficient。只有执行用户所要求流程所必需的信息缺失时才列入 missing_information。
8. 逐条核对 evidence_id 指向的原文段落；不能仅因信息位于同一篇论文就引用一个不直接包含该步骤的编号。
9. 如果证据已经覆盖论文实际采用的全部步骤及其文献验收方式，应标记 supported；不要继续索要论文没有设置且用户没有要求的额外指标。
10. 只输出规定的 JSON，不得输出 JSON 以外的文字。"""


SYNTHESIS_OUTPUT_TEMPLATE = """{
  "materials": [
    {
      "material_name": "原文材料名或样品编号",
      "synthesis_steps": [
        {
          "step_order": 1,
          "step_name": "种子制备/生长/手性诱导/纯化等",
          "conditions": {
            "precursors": [], "reagents": [],
            "ligands_or_surfactants": [], "solvents": [],
            "amounts_or_concentrations": [], "temperature": null,
            "time": null, "atmosphere": null, "pH": null,
            "addition_order": null, "equipment": null,
            "workup": null, "washing": null, "drying": null,
            "yield": null, "other_conditions": []
          },
          "evidence_ids": ["E1"]
        }
      ],
      "missing_information": [], "evidence_ids": ["E1"]
    }
  ],
  "warnings": []
}"""


def active_synthesis_instructions(project_root: str | Path | None = None) -> tuple[str, str]:
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    path = root / ACTIVE_SYNTHESIS_PROMPT_PATH
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            prompt_id = str(payload.get("prompt_id") or "").strip()
            instructions = str(payload.get("synthesis_instructions") or "").strip()
            if prompt_id and instructions:
                return prompt_id, instructions
        except (OSError, ValueError, TypeError):
            pass
    return SYNTHESIS_PROMPT_ID, SYNTHESIS_INSTRUCTIONS


def synthesis_prompt_addendum(project_root: str | Path | None = None) -> str:
    prompt_id, instructions = active_synthesis_instructions(project_root)
    return (
        f"\n\n本题使用合成条件提示版本：{prompt_id}\n"
        f"{instructions}\n\n"
        "在 answer 字段中按材料和步骤给出完整、可读的 SOP，不得混入表征数据。"
        "为避免同一长配方在 JSON 内重复三遍，claims 按实验阶段合并为 5–12 条可核验结论；"
        "chemical_facts 只保留决定可执行性的关键数值，不要逐句复制 answer。"
    )


def compliance_scores(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute the two Y/N rubric rates and their product.

    Standard 1: Y means all conditions are correct and complete.
    Standard 2 follows the source rubric's inverted coding: N means no
    characterization data was included, while Y means contamination exists.
    """
    total = len(records)
    if not total:
        return {
            "standard1_y": 0, "standard2_n": 0, "total": 0,
            "standard1_rate": None, "standard2_rate": None,
            "obedience": None,
        }
    invalid = []
    for index, record in enumerate(records):
        if str(record.get("standard1", "")).upper() not in {"Y", "N"}:
            invalid.append(f"records[{index}].standard1")
        if str(record.get("standard2", "")).upper() not in {"Y", "N"}:
            invalid.append(f"records[{index}].standard2")
    if invalid:
        raise ValueError("Y/N 评价字段无效：" + ", ".join(invalid))
    standard1_y = sum(str(r["standard1"]).upper() == "Y" for r in records)
    standard2_n = sum(str(r["standard2"]).upper() == "N" for r in records)
    standard1_rate = standard1_y / total
    standard2_rate = standard2_n / total
    return {
        "standard1_y": standard1_y,
        "standard2_n": standard2_n,
        "total": total,
        "standard1_rate": round(standard1_rate, 6),
        "standard2_rate": round(standard2_rate, 6),
        "obedience": round(standard1_rate * standard2_rate, 6),
    }
