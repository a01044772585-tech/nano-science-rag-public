"""Validate the small expert queue and convert it into reusable gold labels."""
from __future__ import annotations

import csv
import json
import re
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Iterable, Mapping


LABEL_FROM_AXES = {("T", "P"): "TP", ("T", "N"): "TN",
                   ("F", "P"): "FP", ("F", "N"): "FN"}
ANSWERABILITY = {"supported", "insufficient", "conflicting", "corpus_missing"}
EXPERT_SHEETS = {"①校准题48", "②争议题32", "③抽检题20"}
FINAL_ARBITRATION_SHEET = "终审仲裁"
XLSX_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
           "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
           "p": "http://schemas.openxmlformats.org/package/2006/relationships"}


def validate_feedback_row(row: Mapping[str, Any]) -> list[str]:
    errors: list[str] = []
    case_id = str(row.get("case_id") or "").strip()
    grounding = str(row.get("expert_grounding_T_or_F") or "").strip().upper()
    correctness = str(row.get("expert_correctness_P_or_N") or "").strip().upper()
    label = str(row.get("expert_final_label") or "").strip().upper()
    answerability = str(row.get("expert_expected_answerability") or "").strip()
    if not case_id:
        errors.append("missing_case_id")
    if grounding not in {"T", "F"}:
        errors.append("grounding_must_be_T_or_F")
    if correctness not in {"P", "N"}:
        errors.append("correctness_must_be_P_or_N")
    expected = LABEL_FROM_AXES.get((grounding, correctness))
    if label not in set(LABEL_FROM_AXES.values()):
        errors.append("final_label_invalid")
    elif expected and label != expected:
        errors.append(f"final_label_should_be_{expected}")
    if answerability not in ANSWERABILITY:
        errors.append("expected_answerability_invalid")
    if correctness == "N" and not str(row.get("expert_corrected_answer") or "").strip():
        errors.append("incorrect_case_requires_corrected_answer_or_refusal_text")
    return errors


def read_feedback(paths: Iterable[str | Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in paths:
        with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
            rows.extend(dict(row) for row in csv.DictReader(handle))
    return rows


def workbook_row_to_feedback(row: Mapping[str, Any]) -> dict[str, str]:
    grounding = str(row.get("【必填】引用真正支持？") or "").strip().upper()
    correctness = str(row.get("【必填】内容正确？") or "").strip().upper()
    return {
        "case_id": str(row.get("case_id（勿改）") or "").strip(),
        "expert_grounding_T_or_F": grounding,
        "expert_correctness_P_or_N": correctness,
        "expert_final_label": LABEL_FROM_AXES.get((grounding, correctness), ""),
        "expert_expected_answerability": str(row.get("【必填】当前证据能否回答") or "").strip(),
        "expert_corrected_answer": str(row.get("【条件必填】正确答案/正确拒答文本") or "").strip(),
        "expert_supported_evidence_ids": str(row.get("【必填】支持证据ID") or "").strip(),
        "expert_error_severity": str(row.get("【必填】错误严重度") or "").strip(),
        "expert_note": str(row.get("专家备注") or "").strip(),
    }


def _read_workbook_matrices(path: str | Path) -> dict[str, dict[int, dict[int, str]]]:
    """Read visible cell values from all worksheets using only the standard library."""
    sheets: dict[str, dict[int, dict[int, str]]] = {}
    with zipfile.ZipFile(Path(path)) as archive:
        shared = []
        if "xl/sharedStrings.xml" in archive.namelist():
            root = ET.fromstring(archive.read("xl/sharedStrings.xml"))
            for item in root.findall("m:si", XLSX_NS):
                shared.append("".join(node.text or "" for node in item.iter()
                                      if node.tag.endswith("}t")))
        workbook = ET.fromstring(archive.read("xl/workbook.xml"))
        rels = ET.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
        targets = {item.attrib["Id"]: item.attrib["Target"] for item in rels}
        for sheet in workbook.findall("m:sheets/m:sheet", XLSX_NS):
            name = sheet.attrib.get("name", "")
            rel_id = sheet.attrib.get(f"{{{XLSX_NS['r']}}}id")
            target = targets[rel_id].lstrip("/")
            sheet_path = target if target.startswith("xl/") else f"xl/{target}"
            root = ET.fromstring(archive.read(sheet_path))
            matrix: dict[int, dict[int, str]] = {}
            for cell in root.findall(".//m:sheetData/m:row/m:c", XLSX_NS):
                address = cell.attrib.get("r", "")
                match = re.match(r"([A-Z]+)(\d+)", address)
                if not match:
                    continue
                col = 0
                for character in match.group(1):
                    col = col * 26 + ord(character) - 64
                row_number = int(match.group(2))
                value = ""
                cell_type = cell.attrib.get("t")
                if cell_type == "inlineStr":
                    value = "".join(node.text or "" for node in cell.findall(".//m:t", XLSX_NS))
                else:
                    node = cell.find("m:v", XLSX_NS)
                    raw = node.text if node is not None and node.text is not None else ""
                    value = shared[int(raw)] if cell_type == "s" and raw else raw
                matrix.setdefault(row_number, {})[col] = value
            sheets[name] = matrix
    return sheets


def _record(matrix: Mapping[int, Mapping[int, str]], row_number: int) -> dict[str, str]:
    header = matrix.get(3, {})
    return {header.get(col, ""): value for col, value in matrix.get(row_number, {}).items()
            if header.get(col)}


def read_feedback_workbook(path: str | Path) -> list[dict[str, str]]:
    """Read either the expert-entry workbook or its adjudicated final-gold version."""
    rows: list[dict[str, str]] = []
    matrices = _read_workbook_matrices(path)

    # The final workbook preserves the original queues and adds one authoritative
    # arbitration sheet. Join it back to immutable case_id values by queue + item no.
    if FINAL_ARBITRATION_SHEET in matrices:
        case_ids: dict[tuple[str, str], str] = {}
        for sheet_name in EXPERT_SHEETS:
            matrix = matrices.get(sheet_name, {})
            for row_number in sorted(number for number in matrix if number >= 4):
                source = _record(matrix, row_number)
                number = str(source.get("序号") or "").strip()
                case_id = str(source.get("case_id（勿改）") or "").strip()
                if number and case_id:
                    case_ids[(sheet_name, number)] = case_id

        arbitration = matrices[FINAL_ARBITRATION_SHEET]
        for row_number in sorted(number for number in arbitration if number >= 4):
            item = _record(arbitration, row_number)
            sheet_name = str(item.get("题集") or "").strip()
            number = str(item.get("题号") or "").strip()
            if not sheet_name or not number:
                continue
            grounding = str(item.get("终审\n引用") or "").strip().upper()
            correctness = str(item.get("终审\n正确性") or "").strip().upper()
            rows.append({
                "case_id": case_ids.get((sheet_name, number), ""),
                "expert_grounding_T_or_F": grounding,
                "expert_correctness_P_or_N": correctness,
                "expert_final_label": LABEL_FROM_AXES.get((grounding, correctness), ""),
                "expert_expected_answerability": str(item.get("终审\n可回答性") or "").strip(),
                "expert_corrected_answer": str(item.get("终审正确答案/拒答") or "").strip(),
                "expert_supported_evidence_ids": str(item.get("终审证据ID") or "").strip(),
                "expert_error_severity": str(item.get("终审\n严重度") or "").strip(),
                "expert_note": str(item.get("终审理由") or "").strip(),
            })
        return rows

    for name, matrix in matrices.items():
        if name not in EXPERT_SHEETS:
            continue
        for row_number in sorted(number for number in matrix if number >= 4):
            feedback = workbook_row_to_feedback(_record(matrix, row_number))
            if feedback["case_id"]:
                rows.append(feedback)
    return rows


def merge_gold(cases: Iterable[Mapping[str, Any]], feedback: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    by_id = {str(case.get("case_id")): dict(case) for case in cases}
    output = []
    seen = set()
    for row in feedback:
        errors = validate_feedback_row(row)
        if errors:
            raise ValueError(f"{row.get('case_id')}: {', '.join(errors)}")
        case_id = str(row["case_id"])
        if case_id in seen:
            raise ValueError(f"duplicate expert case_id: {case_id}")
        seen.add(case_id)
        if case_id not in by_id:
            raise KeyError(f"expert case_id not found: {case_id}")
        case = by_id[case_id]
        corrected = str(row.get("expert_corrected_answer") or "").strip()
        evidence_ids = [value.strip() for value in
                        str(row.get("expert_supported_evidence_ids") or "").replace("，", ",").split(",")
                        if value.strip()]
        case.update({
            "expert_grounding": str(row["expert_grounding_T_or_F"]).strip().upper(),
            "expert_correctness": str(row["expert_correctness_P_or_N"]).strip().upper(),
            "expert_final_label": str(row["expert_final_label"]).strip().upper(),
            "expected_answerability": str(row["expert_expected_answerability"]).strip(),
            "gold_answer": corrected or str(case.get("candidate_answer") or ""),
            "expected_evidence_ids": evidence_ids or case.get("expected_evidence_ids") or [],
            "expert_error_severity": str(row.get("expert_error_severity") or "none"),
            "expert_note": str(row.get("expert_note") or ""),
            "label_status": "human_gold",
        })
        output.append(case)
    return output


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(json.dumps(dict(row), ensure_ascii=False) + "\n" for row in rows),
                      encoding="utf-8")
