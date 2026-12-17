"""Bounded investigation controller for research-design mode."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from enum import Enum
import time
from typing import Any, Callable, Mapping

from .research_discovery import merge_graph_lane, merge_text_lane
from .research_state import ActionLog, PriorArtStatus, ResearchState, _stable


class ResearchAction(str, Enum):
    READ_SOURCE = "READ_SOURCE"
    SEARCH_TEXT = "SEARCH_TEXT"
    EXPAND_GRAPH = "EXPAND_GRAPH"
    CHECK_PRIOR_ART = "CHECK_PRIOR_ART"
    CONSOLIDATE = "CONSOLIDATE"
    STOP_WITH_GAPS = "STOP_WITH_GAPS"
    UNCERTAIN = "UNCERTAIN"


@dataclass
class ActionRequest:
    action: str
    target_id: str = ""
    gap: str = ""
    query: str = ""
    source_id: str = ""
    field: str = ""
    graph_entry: str = ""
    path_pattern: str = ""
    independent: bool = True
    reason: str = ""
    recommended_by: str = "rule"


@dataclass
class ControllerConfig:
    max_rounds: int = 2
    max_actions_per_round: int = 2
    decision_mode: str = "shadow"  # off | shadow | active


def _validate(request: ActionRequest, state: ResearchState) -> tuple[bool, str]:
    if request.action not in {value.value for value in ResearchAction}:
        return False, "illegal_action"
    if request.target_id and request.target_id not in state.hypotheses:
        return False, "unknown_candidate"
    if request.action == ResearchAction.READ_SOURCE.value and not (request.source_id and request.field):
        return False, "read_source_requires_source_and_field"
    if request.action == ResearchAction.SEARCH_TEXT.value and not (request.query and request.gap):
        return False, "search_text_requires_query_and_gap"
    if request.action == ResearchAction.EXPAND_GRAPH.value and not (
        request.graph_entry and request.path_pattern and request.gap
    ):
        return False, "expand_graph_requires_entry_pattern_and_gap"
    if request.action == ResearchAction.CHECK_PRIOR_ART.value and not (request.target_id and request.query):
        return False, "prior_art_requires_candidate_and_query"
    return True, ""


def _fallback_actions(state: ResearchState, selected: list[str]) -> list[ActionRequest]:
    """Deterministic policy used for shadow mode, invalid advice, or timeout."""
    for hypothesis_id in selected:
        hypothesis = state.hypotheses[hypothesis_id]
        for gap in hypothesis.execution_gaps:
            request = ActionRequest(
                ResearchAction.SEARCH_TEXT.value, target_id=hypothesis_id,
                gap=gap, query=f"{hypothesis.expected_mechanism} {gap} mechanism counterexample condition",
                reason="补候选的明确前提/条件/反例缺口",
            )
            if not _action_seen(state, request):
                return [request]
    for hypothesis_id in selected:
        hypothesis = state.hypotheses[hypothesis_id]
        if hypothesis.prior_art_status in {PriorArtStatus.NOT_CHECKED.value,
                                          PriorArtStatus.STALE_AFTER_REVISION.value}:
            request = ActionRequest(
                ResearchAction.CHECK_PRIOR_ART.value, target_id=hypothesis_id,
                query=f"{hypothesis.intervention} {hypothesis.expected_mechanism} {hypothesis.expected_outcome}",
                reason="核查最接近方案及机制等价工作",
            )
            if not _action_seen(state, request):
                return [request]
    if any(state.hypotheses[value].execution_gaps or
           state.hypotheses[value].prior_art_status in {
               PriorArtStatus.NOT_CHECKED.value, PriorArtStatus.STALE_AFTER_REVISION.value}
           for value in selected):
        return [ActionRequest(ResearchAction.STOP_WITH_GAPS.value,
                              reason="已尝试当前明确调查范围，保留未解决缺口")]
    return [ActionRequest(ResearchAction.CONSOLIDATE.value,
                          reason="候选已有前提和可判别预测，转入集中批评")]


def _action_seen(state: ResearchState, request: ActionRequest) -> bool:
    """A changed global state does not make an identical investigation new."""
    fields = ("query", "source_id", "field", "graph_entry", "path_pattern")
    return any(row.action == request.action and row.target_id == request.target_id
               and all(row.scope.get(key, "") == getattr(request, key) for key in fields)
               for row in state.actions)


def _execute_action(executor, request):
    started = time.perf_counter()
    try:
        payload = executor(request) if executor else {"status": "no_executor"}
        if not isinstance(payload, Mapping):
            payload = {"status": "failed", "error": "invalid_action_result"}
    except Exception as error:
        payload = {"status": "failed", "error": f"{type(error).__name__}: {error}"}
    return dict(payload), round((time.perf_counter() - started) * 1000, 2)


def _parse_advice(advice: Mapping[str, Any]) -> list[ActionRequest]:
    output = []
    for raw in advice.get("actions") or []:
        if not isinstance(raw, Mapping):
            continue
        allowed = {field.name for field in ActionRequest.__dataclass_fields__.values()}
        values = {key: raw[key] for key in allowed if key in raw}
        values["action"] = str(values.get("action") or ResearchAction.UNCERTAIN.value).upper()
        values["recommended_by"] = "bailian"
        output.append(ActionRequest(**values))
    return output


def _progress_snapshot(state: ResearchState) -> dict[str, int]:
    values = state.effective_counts()
    values["prior_art_checked"] = sum(
        row.prior_art_status not in {PriorArtStatus.NOT_CHECKED.value,
                                     PriorArtStatus.STALE_AFTER_REVISION.value}
        for row in state.hypotheses.values()
    )
    values["resolved_gaps"] = sum(not row.get("open", True) for row in state.gaps)
    return values


def _merge_action_result(state: ResearchState, request: ActionRequest, payload: Any) -> None:
    if not isinstance(payload, Mapping):
        return
    if payload.get("text_result") is not None:
        merge_text_lane(state, payload["text_result"], entry=request.action)
    elif payload.get("evidence") is not None:
        merge_text_lane(state, {"results": list(payload.get("evidence") or [])}, entry=request.action)
    if payload.get("graph_result") is not None:
        merge_graph_lane(state, payload["graph_result"], operator=request.path_pattern or request.action)
    prior = payload.get("prior_art")
    if request.action == ResearchAction.CHECK_PRIOR_ART.value and request.target_id in state.hypotheses:
        hypothesis = state.hypotheses[request.target_id]
        if isinstance(prior, Mapping):
            hypothesis.prior_art_status = str(prior.get("status") or PriorArtStatus.LOCAL_ONLY.value)
            hypothesis.prior_art_scope = str(prior.get("scope") or "local corpus")
            hypothesis.prior_art_matches = [
                dict(value) for value in prior.get("matches") or [] if isinstance(value, Mapping)
            ][:10]
            hypothesis.prior_art_gap = str(prior.get("gap") or "")
            if prior.get("gap"):
                gap = str(prior["gap"])
                if gap not in hypothesis.execution_gaps:
                    hypothesis.execution_gaps.append(gap)
        else:
            hypothesis.prior_art_status = PriorArtStatus.LOCAL_ONLY.value
            hypothesis.prior_art_scope = "local corpus"
            hypothesis.prior_art_matches = []
            hypothesis.prior_art_gap = "仅完成本地库核查"
    predictions = payload.get("discriminating_predictions") or []
    if request.target_id in state.hypotheses:
        hypothesis = state.hypotheses[request.target_id]
        hypothesis.discriminating_predictions = list(dict.fromkeys([
            *hypothesis.discriminating_predictions, *(str(value) for value in predictions),
        ]))
    for resolved in payload.get("resolved_gaps") or []:
        for gap in state.gaps:
            if gap.get("id") == resolved or gap.get("detail") == resolved:
                gap["open"] = False


class ResearchController:
    def __init__(self, config: ControllerConfig | None = None):
        self.config = config or ControllerConfig()
        if self.config.decision_mode not in {"off", "shadow", "active"}:
            raise ValueError("decision_mode must be off, shadow, or active")

    def run(
        self,
        state: ResearchState,
        selected: list[str],
        executors: Mapping[str, Callable[[ActionRequest], Mapping[str, Any]]],
        *,
        decision_advisor: Callable[[ResearchState, list[str]], Mapping[str, Any]] | None = None,
    ) -> dict[str, Any]:
        rounds = []
        last_decision_fingerprint = ""
        decision_calls = 0
        stop_reason = "round_budget"
        for round_index in range(1, min(self.config.max_rounds, state.run.budget.investigation_rounds) + 1):
            fingerprint = state.state_fingerprint()
            advice = {"status": "not_called", "actions": []}
            recommended = []
            if self.config.decision_mode != "off" and decision_advisor is not None:
                if (fingerprint != last_decision_fingerprint
                        and decision_calls < state.run.budget.decision_schedule_calls):
                    decision_calls += 1
                    try:
                        advice = dict(decision_advisor(state, selected))
                        recommended = _parse_advice(advice)
                    except Exception as error:
                        advice = {"status": "failed", "actions": [],
                                  "error": f"{type(error).__name__}: {error}"}
                    last_decision_fingerprint = fingerprint
                else:
                    advice = {"status": ("decision_budget" if decision_calls >= state.run.budget.decision_schedule_calls
                                         else "skipped_same_state"), "actions": []}
            if self.config.decision_mode == "active":
                requests = recommended
            else:
                requests = _fallback_actions(state, selected)
            valid_requests = []
            rejected = []
            for request in requests:
                if request.action == ResearchAction.UNCERTAIN.value:
                    rejected.append({"request": asdict(request), "reason": "uncertain_use_rules"})
                    continue
                valid, reason = _validate(request, state)
                if valid:
                    already = _action_seen(state, request) or request in valid_requests
                    if already:
                        rejected.append({"request": asdict(request), "reason": "duplicate_investigation"})
                    else:
                        valid_requests.append(request)
                else:
                    rejected.append({"request": asdict(request), "reason": reason})
            if not valid_requests and self.config.decision_mode == "active":
                valid_requests = _fallback_actions(state, selected)
                for request in valid_requests:
                    request.recommended_by = "rule_after_invalid_advice"
            valid_requests = valid_requests[:min(self.config.max_actions_per_round,
                                                 state.run.budget.actions_per_round)]
            if not valid_requests:
                stop_reason = "no_executable_action"
                rounds.append({"round": round_index, "advice": advice, "rejected": rejected,
                               "actions": [], "effective_progress": False})
                break
            if any(request.action == ResearchAction.CONSOLIDATE.value for request in valid_requests):
                for request in valid_requests:
                    state.actions.append(ActionLog(
                        action_id=_stable("ACT_", [state.run.request_id, round_index, asdict(request), fingerprint]),
                        action=request.action, target_id=request.target_id, scope={},
                        input_state_fingerprint=fingerprint, round_index=round_index,
                        status="complete", reason=request.reason,
                    ))
                stop_reason = "consolidate"
                rounds.append({"round": round_index, "advice": advice, "rejected": rejected,
                               "actions": [asdict(request) for request in valid_requests],
                               "effective_progress": False})
                break
            if any(request.action == ResearchAction.STOP_WITH_GAPS.value for request in valid_requests):
                for request in valid_requests:
                    state.actions.append(ActionLog(
                        action_id=_stable("ACT_", [state.run.request_id, round_index, asdict(request), fingerprint]),
                        action=request.action, target_id=request.target_id, scope={},
                        input_state_fingerprint=fingerprint, round_index=round_index,
                        status="complete", reason=request.reason,
                    ))
                stop_reason = "stop_with_gaps"
                rounds.append({"round": round_index, "advice": advice, "rejected": rejected,
                               "actions": [asdict(request) for request in valid_requests],
                               "effective_progress": False})
                break
            before = _progress_snapshot(state)
            state.register_retrieval_call()
            results = []
            started = time.perf_counter()
            # Independent reads/searches can run concurrently.  A declared
            # dependency forces stable sequential execution.
            if len(valid_requests) > 1 and all(request.independent for request in valid_requests):
                with ThreadPoolExecutor(max_workers=len(valid_requests), thread_name_prefix="research-action") as pool:
                    futures = []
                    for request in valid_requests:
                        executor = executors.get(request.action)
                        futures.append((request, pool.submit(_execute_action, executor, request)))
                    for request, future in futures:
                        payload, elapsed_ms = future.result()
                        results.append((request, payload, elapsed_ms))
            else:
                for request in valid_requests:
                    executor = executors.get(request.action)
                    payload, elapsed_ms = _execute_action(executor, request)
                    results.append((request, payload, elapsed_ms))
            action_rows = []
            for request, payload, elapsed_ms in results:
                if payload.get("status") in {"failed", "no_executor"}:
                    state.gaps.append({"action": request.action, "target_id": request.target_id,
                                       "reason": "investigation_failed", "open": True,
                                       "detail": payload.get("error") or payload["status"]})
                    state.degradation[request.action] = str(payload.get("error") or payload["status"])
                else:
                    _merge_action_result(state, request, payload)
                scope = {key: value for key, value in asdict(request).items()
                         if key not in {"action", "target_id", "reason"}
                         and value is not None and value != ""}
                log = ActionLog(
                    action_id=_stable("ACT_", [state.run.request_id, round_index, asdict(request), fingerprint]),
                    action=request.action, target_id=request.target_id, scope=scope,
                    input_state_fingerprint=fingerprint, round_index=round_index,
                    elapsed_ms=elapsed_ms,
                    token_usage=dict(payload.get("usage") or {}) if isinstance(payload, Mapping) else {},
                    status=str(payload.get("status") or "complete") if isinstance(payload, Mapping) else "complete",
                    reason=request.reason,
                )
                state.actions.append(log)
                action_rows.append({"request": asdict(request), "result_status": log.status})
            after = _progress_snapshot(state)
            additions = {key: after[key] - before.get(key, 0) for key in after}
            effective = any(value > 0 for value in additions.values())
            for log in state.actions[-len(results):]:
                log.effective_additions = additions
            rounds.append({
                "round": round_index, "advice": advice, "rejected": rejected,
                "actions": action_rows, "effective_additions": additions,
                "effective_progress": effective,
                "elapsed_ms": round((time.perf_counter() - started) * 1000, 2),
            })
            if not effective:
                stop_reason = "no_effective_gain"
                break
        return {
            "selected_hypothesis_ids": selected,
            "rounds": rounds,
            "stop_reason": stop_reason,
            "decision_mode": self.config.decision_mode,
            "action_count": len(state.actions),
            "remaining_gaps": [gap for gap in state.gaps if gap.get("open", True)],
        }
