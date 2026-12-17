from __future__ import annotations

import argparse
import json
from pathlib import Path


def _caption(item: dict, key: str) -> str:
    value = item.get(key) or []
    if isinstance(value, str):
        return value.strip()
    return " ".join(str(part).strip() for part in value if str(part).strip())


def _render_item(item: dict) -> str:
    kind = str(item.get("type") or "")
    if kind in {"aside_text", "page_number"}:
        return ""
    if kind in {"text", "header"}:
        text = str(item.get("text") or "").strip()
        if not text:
            return ""
        level = item.get("text_level")
        if kind == "header" and not level:
            level = 2
        if isinstance(level, int) and level > 0:
            return f"{'#' * min(level, 6)} {text}"
        return text
    if kind in {"image", "chart"}:
        caption = _caption(item, f"{kind}_caption")
        return f"## {caption}" if caption else ""
    if kind == "table":
        caption = _caption(item, "table_caption")
        body = str(item.get("table_body") or "").strip()
        parts = [f"## {caption}" if caption else "", body]
        return "\n\n".join(part for part in parts if part)
    if kind == "equation":
        return str(item.get("text") or "").strip()
    if kind == "code":
        caption = _caption(item, "code_caption")
        body = str(item.get("code_body") or "").strip()
        parts = [f"## {caption}" if caption else "", body]
        return "\n\n".join(part for part in parts if part)
    if kind == "list":
        return "\n".join(
            f"- {str(value).strip()}" for value in (item.get("list_items") or [])
            if str(value).strip()
        )
    return str(item.get("text") or item.get("content") or "").strip()


def merge_segment_content_lists(
    manifest_path: str | Path,
    output_markdown: str | Path,
    output_content_list: str | Path,
) -> dict:
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(manifest, list) or not manifest:
        raise ValueError("segment manifest must be a non-empty list")
    markdown_parts: list[str] = []
    merged_items: list[dict] = []
    last_page: int | None = None
    for segment in sorted(manifest, key=lambda value: int(value["start_page"])):
        start_page = int(segment["start_page"])
        items = json.loads(Path(segment["content_list"]).read_text(encoding="utf-8"))
        if not isinstance(items, list):
            raise ValueError(f"content list is not an array: {segment['content_list']}")
        for source_item in items:
            item = dict(source_item)
            absolute_page = start_page + int(item.get("page_idx") or 0)
            item["page_idx"] = absolute_page - 1
            rendered = _render_item(item)
            if not rendered:
                continue
            if absolute_page != last_page:
                markdown_parts.append(f"<!-- page: {absolute_page} -->")
                last_page = absolute_page
            markdown_parts.append(rendered)
            merged_items.append(item)
    markdown_path = Path(output_markdown)
    content_path = Path(output_content_list)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    content_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text("\n\n".join(markdown_parts) + "\n", encoding="utf-8")
    content_path.write_text(json.dumps(merged_items, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "page_count": last_page or 0,
        "content_item_count": len(merged_items),
        "markdown": str(markdown_path),
        "content_list": str(content_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output-md", required=True)
    parser.add_argument("--output-content-list", required=True)
    args = parser.parse_args()
    print(json.dumps(merge_segment_content_lists(
        args.manifest, args.output_md, args.output_content_list,
    ), ensure_ascii=False))


if __name__ == "__main__":
    main()
