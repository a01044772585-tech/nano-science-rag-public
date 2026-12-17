"""Stable mother prompt plus independently versioned task children."""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .nano_prompt import infer_nano_task
from .question_taxonomy import infer_hop_type, infer_question_type
from .synthesis_extraction import active_synthesis_instructions


FAMILY_ROOT = Path("data/prompt_optimization/prompt_family")

DEFAULT_CHILDREN = {
    "factual": {
        "prompt_id": "nano-child-factual-v0.1",
        "instructions": "事实题只提取证据明确陈述的事实；保留原始数值、单位、样品和限定条件。不得解释证据未陈述的原因。",
    },
    "reasoning": {
        "prompt_id": "nano-child-reasoning-v0.1",
        "instructions": "推理题先构造可审计support_chain，再给结论。只允许组合证据直接支持的中间事实；相关性不得升级为因果。",
    },
    "true_false": {
        "prompt_id": "nano-child-true-false-v0.1",
        "instructions": "是非题的truth_value只能为yes、no或insufficient。只有证据明确反驳才能答no；未提及必须答insufficient。",
    },
    "single_hop": {
        "prompt_id": "nano-child-single-hop-v0.1",
        "instructions": "单跳题使用一个直接证据单元或一次推理操作作答，不为增加复杂度而启动额外检索。",
    },
    "multi_hop": {
        "prompt_id": "nano-child-multi-hop-v0.1",
        "instructions": "多跳题必须包含至少两个独立中间事实及其关系，每一跳绑定证据；任一步缺失则拒绝完整作答。",
    },
}

PROMOTION_CHECKS = (
    "all_labels_domain_reviewed",
    "minimum_frozen_test_cases",
    "no_hard_failures",
    "macro_score_not_lower",
    "no_six_cell_regression",
    "hallucination_rate_not_higher",
    "citation_accuracy_not_lower",
)


def _safe_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "_", value).strip("._") or "prompt"


def _load_active_child(project_root: Path, slot: str) -> dict[str, str]:
    path = project_root / FAMILY_ROOT / "active" / f"{slot}.json"
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            prompt_id = str(payload.get("prompt_id") or "").strip()
            instructions = str(payload.get("instructions") or "").strip()
            if payload.get("slot") == slot and prompt_id and instructions:
                return {"slot": slot, "prompt_id": prompt_id, "instructions": instructions,
                        "source": "promoted_child", "parent_prompt_id": str(payload.get("parent_prompt_id") or "")}
        except (OSError, ValueError, TypeError):
            pass
    default = DEFAULT_CHILDREN[slot]
    return {"slot": slot, **default, "source": "built_in_baseline", "parent_prompt_id": ""}


def compose_prompt_family(mother_prompt_id: str, mother_instructions: str, question: str,
                          project_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    question_type, hop_type = infer_question_type(question), infer_hop_type(question)
    slots = [question_type, hop_type]
    children = [_load_active_child(root, slot) for slot in slots]
    if infer_nano_task(question) == "synthesis_conditions":
        synthesis_id, synthesis_instructions = active_synthesis_instructions(root)
        children.insert(0, {"slot": "synthesis", "prompt_id": synthesis_id,
                            "instructions": synthesis_instructions, "source": "synthesis_child",
                            "parent_prompt_id": mother_prompt_id})
    child_block = "\n\n".join(
        f"子提示[{child['slot']}|{child['prompt_id']}]：\n{child['instructions']}" for child in children
    )
    return {"mother_prompt_id": mother_prompt_id, "children": children,
            "question_type": question_type, "hop_type": hop_type,
            "system_prompt": mother_instructions + "\n\n以下任务子提示不得覆盖母提示的证据、安全、拒答和结构化输出规则：\n" + child_block}


def prompt_family_manifest(project_root: str | Path | None = None) -> dict[str, Any]:
    root = Path(project_root) if project_root else Path(__file__).resolve().parents[2]
    active = {slot: _load_active_child(root, slot) for slot in DEFAULT_CHILDREN}
    synthesis_id, _ = active_synthesis_instructions(root)
    return {"architecture": "stable_mother_versioned_children", "active_children": active,
            "synthesis_child_id": synthesis_id, "promotion_checks": list(PROMOTION_CHECKS),
            "mother_rules_override_children": True, "rollback_supported": True}


def promote_child_candidate(candidate_path: str | Path, project_root: str | Path) -> dict[str, Any]:
    root, source = Path(project_root), Path(candidate_path)
    candidate = json.loads(source.read_text(encoding="utf-8"))
    slot = str(candidate.get("slot") or "")
    if slot not in DEFAULT_CHILDREN:
        raise ValueError(f"未知子提示槽位：{slot}")
    checks = candidate.get("promotion_checks")
    if not isinstance(checks, dict):
        raise ValueError("候选缺少 promotion_checks")
    failed = [name for name in PROMOTION_CHECKS if checks.get(name) is not True]
    if failed:
        raise ValueError("候选未通过晋升门槛：" + ", ".join(failed))
    prompt_id = str(candidate.get("prompt_id") or "").strip()
    instructions = str(candidate.get("instructions") or "").strip()
    if not prompt_id or not instructions:
        raise ValueError("候选缺少 prompt_id 或 instructions")
    active_dir = root / FAMILY_ROOT / "active"
    history_dir = root / FAMILY_ROOT / "history" / slot
    active_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)
    active_path = active_dir / f"{slot}.json"
    if active_path.exists():
        previous = json.loads(active_path.read_text(encoding="utf-8"))
    else:
        previous = {"slot": slot, **DEFAULT_CHILDREN[slot], "source": "built_in_baseline"}
    parent_id = str(candidate.get("parent_prompt_id") or "")
    if parent_id and parent_id != str(previous.get("prompt_id") or ""):
        raise ValueError("候选父版本与当前线上子提示不一致，拒绝覆盖")
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    history_path = history_dir / f"{timestamp}_{_safe_name(str(previous.get('prompt_id')))}.json"
    history_path.write_text(json.dumps(previous, ensure_ascii=False, indent=2), encoding="utf-8")
    promoted = {**candidate, "slot": slot, "promoted_at": datetime.now(timezone.utc).isoformat(),
                "promotion_source": str(source.resolve()), "previous_prompt_id": previous.get("prompt_id")}
    temporary = active_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(promoted, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(active_path)
    return {"promoted": True, "slot": slot, "prompt_id": prompt_id,
            "previous_prompt_id": previous.get("prompt_id"), "active_path": str(active_path),
            "rollback_snapshot": str(history_path)}


def rollback_child(slot: str, snapshot_path: str | Path, project_root: str | Path) -> dict[str, Any]:
    if slot not in DEFAULT_CHILDREN:
        raise ValueError(f"未知子提示槽位：{slot}")
    root, snapshot = Path(project_root), Path(snapshot_path)
    history_root = (root / FAMILY_ROOT / "history" / slot).resolve()
    resolved = snapshot.resolve()
    if history_root not in resolved.parents:
        raise ValueError("回滚快照不属于该子提示的历史目录")
    payload = json.loads(resolved.read_text(encoding="utf-8"))
    if payload.get("slot") != slot:
        raise ValueError("回滚快照槽位不匹配")
    active_path = root / FAMILY_ROOT / "active" / f"{slot}.json"
    active_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = active_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(active_path)
    return {"rolled_back": True, "slot": slot, "prompt_id": payload.get("prompt_id"),
            "active_path": str(active_path)}
