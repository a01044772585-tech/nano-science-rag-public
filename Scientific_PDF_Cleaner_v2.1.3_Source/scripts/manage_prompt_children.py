from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from chiral_rag.prompt_family import (  # noqa: E402
    prompt_family_manifest, promote_child_candidate, rollback_child,
)


def main() -> int:
    parser = argparse.ArgumentParser(description="管理母提示下的任务子提示")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list")
    promote = sub.add_parser("promote")
    promote.add_argument("candidate")
    rollback = sub.add_parser("rollback")
    rollback.add_argument("slot")
    rollback.add_argument("snapshot")
    args = parser.parse_args()
    if args.command == "list":
        result = prompt_family_manifest(ROOT)
    elif args.command == "promote":
        result = promote_child_candidate(args.candidate, ROOT)
    else:
        result = rollback_child(args.slot, args.snapshot, ROOT)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
