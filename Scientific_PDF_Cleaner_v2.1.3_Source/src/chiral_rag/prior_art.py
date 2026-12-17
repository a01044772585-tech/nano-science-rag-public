"""Bounded external prior-art metadata lookup with explicit evidence limits."""
from __future__ import annotations

import json
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from typing import Any


CROSSREF_ENDPOINT = "https://api.crossref.org/works"


def _year(item: dict[str, Any]) -> int | None:
    for key in ("published-print", "published-online", "issued"):
        parts = ((item.get(key) or {}).get("date-parts") or [])
        if parts and parts[0]:
            try:
                return int(parts[0][0])
            except (TypeError, ValueError):
                pass
    return None


def check_external_prior_art(
    query: str, *, rows: int = 5, timeout: int = 20,
    opener=urllib.request.urlopen,
) -> dict[str, Any]:
    """Search Crossref metadata; returned records are leads, not claim evidence."""
    rows = max(1, min(10, int(rows)))
    parameters = urllib.parse.urlencode({
        "query": str(query), "rows": rows,
        "select": "DOI,title,author,published,published-print,published-online,issued,URL,type,container-title",
    })
    request = urllib.request.Request(
        f"{CROSSREF_ENDPOINT}?{parameters}",
        headers={"Accept":"application/json",
                 "User-Agent":"ChiralResearchRAG/1.0 (bounded prior-art metadata lookup)"},
    )
    try:
        with opener(request, timeout=timeout) as response:
            payload = json.loads(response.read().decode("utf-8"))
        items = ((payload.get("message") or {}).get("items") or [])[:rows]
        matches = []
        for item in items:
            titles = item.get("title") or []
            containers = item.get("container-title") or []
            authors = []
            for author in (item.get("author") or [])[:6]:
                name = " ".join(filter(None, [author.get("given"), author.get("family")])).strip()
                if name:
                    authors.append(name)
            matches.append({
                "source":"Crossref", "doi":str(item.get("DOI") or ""),
                "title":str(titles[0] if titles else ""), "authors":authors,
                "year":_year(item), "venue":str(containers[0] if containers else ""),
                "url":str(item.get("URL") or ""), "record_type":str(item.get("type") or ""),
                "evidence_status":"metadata_lead_only",
            })
        return {
            "status":"external_checked", "provider":"Crossref",
            "scope":f"Crossref metadata query at {datetime.now(timezone.utc).isoformat()}",
            "query":str(query), "matches":matches,
            "gap":"外部结果仅用于查新线索；未读取全文，不能作为机制或实验事实证据。",
        }
    except Exception as error:
        return {
            "status":"local_only", "provider":"Crossref",
            "scope":"external metadata lookup unavailable",
            "query":str(query), "matches":[],
            "gap":"外部查新未完成；仅完成本地库核查。",
            "error":type(error).__name__,
        }
