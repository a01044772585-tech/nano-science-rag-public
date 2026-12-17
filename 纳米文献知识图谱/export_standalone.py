"""Export the normalized local graph to the desktop standalone HTML viewer."""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

from candidate_graph import project


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--db", type=Path, default=Path("data/current_candidate.sqlite"))
    parser.add_argument("--template", type=Path, default=Path("static/index.html"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    con = sqlite3.connect(args.db)
    con.row_factory = sqlite3.Row
    try:
        graph = project(con, args.db.resolve())
    finally:
        con.close()
    html = args.template.read_text(encoding="utf-8")
    marker = "<script>"
    embedded = '<script id="embeddedGraph" type="application/json">' + json.dumps(graph, ensure_ascii=False).replace("</", "<\\/") + "</script>\n"
    html = html.replace(marker, embedded + marker, 1)
    fetch_start = "fetch(new URLSearchParams(location.search).get('job') ? '/api/jobs/'+encodeURIComponent(new URLSearchParams(location.search).get('job'))+'/graph' : '/api/full-graph').then(r=>r.json()).then(data=>{"
    replacement = "Promise.resolve(JSON.parse(document.getElementById('embeddedGraph').textContent)).then(data=>{"
    if fetch_start not in html:
        raise RuntimeError("Viewer fetch marker changed; standalone export stopped safely")
    html = html.replace(fetch_start, replacement, 1)
    args.output.write_text(html, encoding="utf-8")
    print(json.dumps({"output": str(args.output.resolve()), "nodes": len(graph["nodes"]), "edges": len(graph["edges"])}, ensure_ascii=False))


if __name__ == "__main__":
    main()
