from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))
os.environ.setdefault("DSPY_CACHEDIR", str(PROJECT_ROOT / "data" / "prompt_optimization" / "cache"))

from chiral_rag.dspy_nano import (  # noqa: E402
    build_dspy_program, dspy_metric, load_jsonl_examples, require_dspy,
    score_nano_prediction,
)
from chiral_rag.generator import API_KEY_ENV, BASE_URL_ENV, DEFAULT_BASE_URL, env_value  # noqa: E402
from chiral_rag.nano_prompt import HUMAN_PROMPT_ID, human_system_prompt  # noqa: E402
from render_nano_prompt_report import render as render_human_report  # noqa: E402


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize the nanoscience RAG prompt with DSPy GEPA")
    parser.add_argument("--dataset", default=str(PROJECT_ROOT / "data" / "prompt_optimization" / "nano_seedset_v0.1.jsonl"))
    parser.add_argument("--output", default=str(PROJECT_ROOT / "data" / "prompt_optimization" / "runs"))
    parser.add_argument("--task-model", default="deepseek-v4-flash")
    parser.add_argument("--reflection-model", default="deepseek-v4-pro")
    budget = parser.add_mutually_exclusive_group()
    budget.add_argument("--budget", choices=("light", "medium", "heavy"), default=None)
    budget.add_argument("--max-metric-calls", type=int, default=24)
    parser.add_argument("--dry-run", action="store_true", help="Validate dataset and metric without API calls")
    return parser.parse_args()


def prediction_dict(prediction) -> dict:
    return {
        field: getattr(prediction, field, None) for field in (
            "question_type", "hop_type", "support_chain",
            "answerability", "answer", "claims", "chemical_facts",
            "missing_information", "warnings",
        )
    }


def evaluate(program, examples) -> dict:
    rows = []
    for example in examples:
        prediction = program(**example.inputs())
        score = score_nano_prediction(example, prediction)
        rows.append({
            "case_id": getattr(example, "case_id", ""),
            "score": score.to_dict(),
            "prediction": prediction_dict(prediction),
        })
    values = [row["score"]["score"] for row in rows]
    return {"mean_score": statistics.fmean(values) if values else 0.0, "cases": rows}


def main() -> int:
    args = parse_args()
    dspy = require_dspy()
    examples = load_jsonl_examples(args.dataset)
    splits = {
        name: [example for example in examples if getattr(example, "split", "") == name]
        for name in ("train", "dev", "test")
    }
    if not all(splits.values()):
        raise ValueError("Dataset must contain non-empty train, dev, and test DOI-disjoint splits")
    if args.dry_run:
        print(json.dumps({
            "status": "valid", "dataset": args.dataset,
            "counts": {name: len(values) for name, values in splits.items()},
            "prompt_seed": HUMAN_PROMPT_ID,
        }, ensure_ascii=False, indent=2))
        return 0

    env_path = PROJECT_ROOT / ".env"
    api_key = env_value(env_path, API_KEY_ENV) or os.getenv(API_KEY_ENV, "")
    if not api_key:
        raise ValueError("DEEPSEEK_API_KEY is not configured in the workbench .env")
    base_url = env_value(env_path, BASE_URL_ENV) or DEFAULT_BASE_URL
    task_lm = dspy.LM(
        f"openai/{args.task_model}", api_key=api_key, api_base=base_url,
        max_tokens=6000,
    )
    reflection_lm = dspy.LM(
        f"openai/{args.reflection_model}", api_key=api_key, api_base=base_url,
        max_tokens=6000,
    )
    # DeepSeek Chat Completions guarantees json_object but not full OpenAI
    # json_schema. ChatAdapter keeps the DSPy typed-field protocol portable;
    # the production generator independently enforces strict JSON validation.
    dspy.configure(lm=task_lm, adapter=dspy.ChatAdapter())
    baseline = build_dspy_program()
    baseline_dev = evaluate(baseline, splits["dev"])
    baseline_test = evaluate(baseline, splits["test"])

    budget_kwargs = (
        {"auto": args.budget} if args.budget
        else {"max_metric_calls": max(8, args.max_metric_calls)}
    )
    optimizer = dspy.GEPA(
        metric=dspy_metric, reflection_lm=reflection_lm,
        track_stats=True, use_merge=True, **budget_kwargs,
    )
    optimized = optimizer.compile(
        baseline, trainset=splits["train"], valset=splits["dev"],
    )
    optimized_dev = evaluate(optimized, splits["dev"])
    optimized_test = evaluate(optimized, splits["test"])

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = Path(args.output) / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    program_path = run_dir / "optimized_program.json"
    optimized.save(program_path)
    optimized_instruction = str(optimized.answer.signature.instructions).strip()
    test_delta = optimized_test["mean_score"] - baseline_test["mean_score"]
    candidate = {
        "prompt_id": f"nano-rag-gepa-{run_id}",
        "parent_prompt_id": HUMAN_PROMPT_ID,
        "optimizer": "DSPy GEPA",
        "task_model": args.task_model,
        "reflection_model": args.reflection_model,
        "system_prompt": human_system_prompt() + "\n\nDSPy优化补充指令：\n" + optimized_instruction,
        "program_path": str(program_path.resolve()),
        "created_at": datetime.now(timezone.utc).isoformat(),
        "promotion_status": "blocked_pending_domain_expert_review",
        "test_score_delta": round(test_delta, 6),
    }
    (run_dir / "candidate_prompt.json").write_text(
        json.dumps(candidate, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    report = {
        "run_id": run_id,
        "dataset": str(Path(args.dataset).resolve()),
        "split_counts": {name: len(values) for name, values in splits.items()},
        "optimization_budget": budget_kwargs,
        "baseline_dev": baseline_dev,
        "baseline_test": baseline_test,
        "optimized_dev": optimized_dev,
        "optimized_test": optimized_test,
        "candidate_prompt": str((run_dir / "candidate_prompt.json").resolve()),
        "note": (
            "Candidate is never promoted automatically. Seed labels and a larger DOI-disjoint "
            "test set require domain-expert review before publication or production use."
        ),
    }
    (run_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    readable_md, readable_html = render_human_report(
        run_dir / "report.json", Path(args.dataset).resolve(),
    )
    report["human_readable_report"] = {
        "markdown": str(readable_md.resolve()),
        "html": str(readable_html.resolve()),
    }
    (run_dir / "report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    print("\nDSPy 纳米提示词优化完成")
    print(f"开发集：{baseline_dev['mean_score']:.3f} -> {optimized_dev['mean_score']:.3f}")
    print(f"冻结测试集：{baseline_test['mean_score']:.3f} -> {optimized_test['mean_score']:.3f}")
    print("候选状态：等待领域专家复核，未自动上线")
    print(f"易读报告（网页）：{readable_html}")
    print(f"易读报告（Markdown）：{readable_md}")
    print(f"原始审计数据：{run_dir / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
