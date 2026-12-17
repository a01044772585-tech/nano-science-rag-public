import copy

from chiral_rag import agentic_llm, decision_assessment, graph_bridge, research_pipeline, webapp
from chiral_rag.research_state import ResearchState


class PlanCache:
    def __init__(self):
        self.plan = None

    def get_evaluation_plan(self, key):
        return self.plan

    def put_evaluation_plan(self, key, value):
        self.plan = copy.deepcopy(value)

    def stats(self):
        return {}


def prepare(monkeypatch, tmp_path, run):
    monkeypatch.setattr(webapp, 'PROJECT_ROOT', tmp_path)
    monkeypatch.setattr(webapp, 'env_value', lambda *_: 'fake-test-value')
    monkeypatch.setattr(webapp, 'shared_generation_scheduler', lambda: None)
    monkeypatch.setattr(webapp, '_research_scheduler_settings', lambda: {'effective': 'active'})
    monkeypatch.setattr(webapp, '_record_scheduler_advice', lambda *_: None)
    cache = PlanCache()
    monkeypatch.setattr(webapp, '_RESEARCH_ARTIFACT_CACHE', cache)
    def pipeline(question, services, **kwargs):
        run(services)
        return {'research_state': {'evidence': {}}, 'answer': {}, 'assessment': {}}
    monkeypatch.setattr(research_pipeline, 'run_research_pipeline', pipeline)
    return cache


def test_text_control_filters_active_graph_advice_and_keeps_text_investigation(monkeypatch, tmp_path):
    state = ResearchState.create('q')
    candidate = state.add_hypothesis('goal', 'change', 'mechanism', 'outcome', execution_gaps=['condition'])
    monkeypatch.setattr(decision_assessment, 'choose_research_actions_with_decision_model',
                        lambda *_args, **_kwargs: {'actions': [{
                            'action': 'EXPAND_GRAPH', 'target_id': candidate,
                            'graph_entry': 'entity', 'path_pattern': 'bridge', 'gap': 'condition'}]})
    def forbidden(*args, **kwargs):
        raise AssertionError('text_rag must never access graph')
    monkeypatch.setattr(graph_bridge, 'graph_context', forbidden)
    queries = []
    def retrieve(query, *args, **kwargs):
        assert webapp.GRAPH_ENHANCED.get() is False
        queries.append(query)
        return {'results': []}
    monkeypatch.setattr(webapp, '_retrieve_report', retrieve)
    monkeypatch.setattr(webapp, '_expand_protocol_report', lambda report, **kwargs: report)
    def run(services):
        assert services.graph_discover({})['results'] == []
        services.text_discover({}, [{'query': 'baseline', 'purpose': 'baseline'}])
        result = services.investigate(state, [candidate])
        assert result['rounds'][0]['advice']['excluded_variant_actions'][0]['action'] == 'EXPAND_GRAPH'
        assert [row.action for row in state.actions] == ['SEARCH_TEXT']
    prepare(monkeypatch, tmp_path, run)
    token = webapp.GRAPH_ENHANCED.set(True)
    try:
        webapp._run_research_design('q', variant='text_rag')
        assert webapp.GRAPH_ENHANCED.get() is True
    finally:
        webapp.GRAPH_ENHANCED.reset(token)
    assert queries
    assert not state.relation_paths


def test_cached_plan_reports_zero_actual_calls_and_preserves_original_cost(monkeypatch, tmp_path):
    plans = []
    actual_calls = []
    def make_plan(*args, **kwargs):
        actual_calls.append(1)
        return {'goal': 'q', 'api_calls': 1, 'llm_called': True,
                'latency_ms': 90000, 'usage': {'prompt_tokens': 100, 'completion_tokens': 20}}
    monkeypatch.setattr(agentic_llm, 'plan_research_question', make_plan)
    cache = prepare(monkeypatch, tmp_path, lambda services: plans.append(services.planner('q')))
    webapp._run_research_design('q', variant='text_rag', evaluation_case_id='case-1')
    webapp._run_research_design('q', variant='dual_drive', evaluation_case_id='case-1')
    assert len(actual_calls) == 1
    assert plans[0]['evaluation_plan_cache'] == 'miss'
    assert plans[1]['evaluation_plan_cache'] == 'hit'
    assert plans[1]['api_calls'] == 0
    assert plans[1]['llm_called'] is False
    assert plans[1]['usage'] == {}
    assert plans[1]['latency_ms'] < 90000
    assert plans[1]['logical_generation_stages'] == 1
    assert plans[1]['shared_plan_cost']['usage']['prompt_tokens'] == 100
    assert plans[1]['shared_plan_cost']['latency_ms'] == 90000
    assert cache.plan['api_calls'] == 1
    assert cache.plan['usage']['completion_tokens'] == 20
