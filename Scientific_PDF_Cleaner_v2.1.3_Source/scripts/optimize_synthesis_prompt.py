from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("DSPY_CACHEDIR", str(ROOT / "data/prompt_optimization/cache"))

from chiral_rag.dspy_synthesis import (  # noqa: E402
    build_synthesis_dspy_program, load_synthesis_examples, require_dspy,
    score_synthesis_prediction, synthesis_dspy_metric,
)
from chiral_rag.generator import API_KEY_ENV, BASE_URL_ENV, DEFAULT_BASE_URL, env_value  # noqa: E402
from chiral_rag.synthesis_extraction import SYNTHESIS_PROMPT_ID, SYNTHESIS_INSTRUCTIONS  # noqa: E402


def args_parser():
    parser = argparse.ArgumentParser(description="DSPy GEPA 合成条件提示词闭环优化")
    parser.add_argument("--dataset", default=str(ROOT / "data/prompt_optimization/synthesis/synthesis_seedset_v0.1.jsonl"))
    parser.add_argument("--max-metric-calls", type=int, default=24)
    parser.add_argument("--task-model", default="deepseek-v4-flash")
    parser.add_argument("--reflection-model", default="deepseek-v4-pro")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--auto-promote", action="store_true")
    return parser.parse_args()


def prediction_dict(prediction):
    return {key: getattr(prediction, key, None) for key in (
        "answerability", "answer", "materials", "missing_information", "warnings")}


def evaluate(program, examples):
    rows = []
    for example in examples:
        prediction = program(**example.inputs())
        metric = score_synthesis_prediction(example, prediction)
        rows.append({"case_id": getattr(example, "case_id", ""),
                     "prediction": prediction_dict(prediction), "metric": metric.to_dict()})
    scores = [row["metric"]["score"] for row in rows]
    obedience = [row["metric"]["obedience"] for row in rows]
    return {"mean_score": statistics.fmean(scores) if scores else 0.0,
            "mean_obedience": statistics.fmean(obedience) if obedience else 0.0,
            "hard_failures": sum(row["metric"]["hard_failure"] for row in rows), "cases": rows}


def main() -> int:
    args = args_parser()
    dataset_path = Path(args.dataset)
    dspy = require_dspy()
    examples = load_synthesis_examples(dataset_path)
    splits = {name: [e for e in examples if getattr(e, "split", "") == name]
              for name in ("train", "dev", "test")}
    if not all(splits.values()):
        raise ValueError("合成数据集必须有 DOI 隔离且非空的 train/dev/test")
    if args.dry_run:
        print(json.dumps({"status": "valid", "dataset": str(dataset_path),
                          "counts": {k: len(v) for k, v in splits.items()},
                          "prompt_seed": SYNTHESIS_PROMPT_ID}, ensure_ascii=False, indent=2))
        return 0
    api_key = env_value(ROOT / ".env", API_KEY_ENV) or os.getenv(API_KEY_ENV, "")
    if not api_key:
        raise ValueError("工作台 .env 尚未配置 DEEPSEEK_API_KEY")
    base_url = env_value(ROOT / ".env", BASE_URL_ENV) or DEFAULT_BASE_URL
    task_lm = dspy.LM(f"openai/{args.task_model}", api_key=api_key, api_base=base_url, max_tokens=5000)
    reflection_lm = dspy.LM(f"openai/{args.reflection_model}", api_key=api_key, api_base=base_url, max_tokens=6000)
    dspy.configure(lm=task_lm, adapter=dspy.ChatAdapter())
    baseline = build_synthesis_dspy_program()
    baseline_dev, baseline_test = evaluate(baseline, splits["dev"]), evaluate(baseline, splits["test"])
    optimizer = dspy.GEPA(metric=synthesis_dspy_metric, reflection_lm=reflection_lm,
                          track_stats=True, use_merge=True,
                          max_metric_calls=max(8, args.max_metric_calls))
    optimized = optimizer.compile(baseline, trainset=splits["train"], valset=splits["dev"])
    optimized_dev, optimized_test = evaluate(optimized, splits["dev"]), evaluate(optimized, splits["test"])
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = ROOT / "data/prompt_optimization/synthesis/runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    optimized.save(run_dir / "optimized_program.json")
    instruction = str(optimized.extract.signature.instructions).strip()
    raw_records = [json.loads(line) for line in dataset_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    all_reviewed = all(bool(item.get("domain_label_reviewed")) for item in raw_records)
    promotion_checks = {
        "all_labels_domain_reviewed": all_reviewed,
        "minimum_frozen_test_cases_6": len(splits["test"]) >= 6,
        "no_test_hard_failures": optimized_test["hard_failures"] == 0,
        "test_score_not_lower": optimized_test["mean_score"] >= baseline_test["mean_score"],
        "test_obedience_not_lower": optimized_test["mean_obedience"] >= baseline_test["mean_obedience"],
    }
    promotable = all(promotion_checks.values())
    candidate = {"prompt_id": f"nano-synthesis-gepa-{run_id}",
                 "parent_prompt_id": SYNTHESIS_PROMPT_ID,
                 "synthesis_instructions": SYNTHESIS_INSTRUCTIONS + "\n\nDSPy优化补充：\n" + instruction,
                 "optimizer": "DSPy GEPA", "created_at": datetime.now(timezone.utc).isoformat(),
                 "promotion_checks": promotion_checks,
                 "promotion_status": "eligible" if promotable else "blocked"}
    candidate_path = run_dir / "candidate_prompt.json"
    candidate_path.write_text(json.dumps(candidate, ensure_ascii=False, indent=2), encoding="utf-8")
    promoted = False
    if args.auto_promote and promotable:
        active_path = ROOT / "data/prompt_optimization/synthesis/active_prompt.json"
        active_path.write_text(json.dumps(candidate, ensure_ascii=False, indent=2), encoding="utf-8")
        promoted = True
    report = {"run_id": run_id, "dataset": str(dataset_path.resolve()),
              "split_counts": {k: len(v) for k, v in splits.items()},
              "baseline_dev": baseline_dev, "baseline_test": baseline_test,
              "optimized_dev": optimized_dev, "optimized_test": optimized_test,
              "promotion_checks": promotion_checks, "promoted": promoted,
              "candidate_prompt": str(candidate_path.resolve())}
    (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"baseline_test": baseline_test["mean_score"],
                      "optimized_test": optimized_test["mean_score"],
                      "baseline_obedience": baseline_test["mean_obedience"],
                      "optimized_obedience": optimized_test["mean_obedience"],
                      "promotion_checks": promotion_checks, "promoted": promoted,
                      "report": str(run_dir / "report.json")}, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
