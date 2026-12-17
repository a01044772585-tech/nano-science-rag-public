import json
import urllib.error
from chiral_rag import runtime_audit
from chiral_rag import webapp
from chiral_rag.runtime_audit import auto_verified, network_route, runtime_status

def test_provisional_is_never_verified():
    assert not auto_verified({'output_status': 'provisional_evidence_bounded_draft', 'released': True})
    assert auto_verified({'output_status': 'verified', 'release_gate': {'released': True}})

def test_network_scope(monkeypatch):
    monkeypatch.delenv('DEEPSEEK_NETWORK_MODE', raising=False)
    assert network_route('https://api.deepseek.com') == 'system_proxy'
    assert network_route('https://example.com') == 'system_proxy'
    monkeypatch.setenv('DEEPSEEK_NETWORK_MODE', 'system')
    assert network_route('https://api.deepseek.com') == 'system_proxy'

def test_latest_case_is_not_overwritten(tmp_path, monkeypatch):
    cases = tmp_path / 'cases.jsonl'
    cases.write_text(json.dumps({'case_id':'one', 'question':'q'}) + '\n', encoding='utf-8')
    monkeypatch.setattr(webapp, 'COMPLEX_SYNTHESIS_SET_PATH', cases)
    monkeypatch.setattr(webapp, '_load_answer_history', lambda limit: [
        {'id':'new', 'question':'q', 'answer':{'output_status':'execution_failed', 'error':'refused'}},
        {'id':'old', 'test_case':'complex_one', 'answer':{'output_status':'verified', 'release_gate':{'released':True}}},
    ])
    report = webapp._complex_synthesis_evaluation()
    assert report['cases'][0]['history_id'] == 'new'
    assert report['failed'] == 1
    assert report['verified'] == 0

def test_runtime_and_evidence_are_saved(tmp_path, monkeypatch):
    monkeypatch.setattr(webapp, 'ANSWER_HISTORY_PATH', tmp_path / 'history.jsonl')
    record = webapp._append_answer_history('q', {'output_status':'execution_failed'}, [{'evidence_id':'E3', 'text_clean':'source'}])
    assert record['runtime']['version'] == '3.7.0'
    assert record['quantitative_evaluation']['schema_version'] == 'synthesis-observations-v2'
    assert record['evidence'][0]['evidence_id'] == 'E3'
    assert webapp._load_answer_history()[0]['id'] == record['id']
    assert runtime_status()['disk_matches_loaded']

def test_refused_only_fallback(monkeypatch):
    monkeypatch.delenv('DEEPSEEK_NETWORK_MODE', raising=False)
    def refused(*args, **kwargs):
        raise urllib.error.URLError(ConnectionRefusedError('refused'))
    monkeypatch.setattr(runtime_audit.urllib.request, 'urlopen', refused)
    class Direct:
        def open(self, *args, **kwargs): return 'direct response'
    monkeypatch.setattr(runtime_audit.urllib.request, 'build_opener', lambda *args: Direct())
    assert runtime_audit.deepseek_open('https://api.deepseek.com/chat/completions') == 'direct response'
    def timed_out(*args, **kwargs):
        raise urllib.error.URLError(TimeoutError('ambiguous'))
    monkeypatch.setattr(runtime_audit.urllib.request, 'urlopen', timed_out)
    import pytest
    with pytest.raises(urllib.error.URLError):
        runtime_audit.deepseek_open('https://api.deepseek.com/chat/completions')

def test_failed_http_request_is_recorded(tmp_path, monkeypatch):
    import threading
    import urllib.request
    from http.server import ThreadingHTTPServer
    monkeypatch.setattr(webapp, 'ANSWER_HISTORY_PATH', tmp_path / 'history.jsonl')
    monkeypatch.setattr(webapp, 'env_value', lambda *args: 'mock-secret')
    def refused(*args, **kwargs):
        raise ConnectionRefusedError('connection refused mock-secret')
    monkeypatch.setattr(webapp, 'plan_question', refused)
    server = ThreadingHTTPServer(('127.0.0.1', 0), webapp.RAGRequestHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        req = urllib.request.Request('http://127.0.0.1:%s/api/answer' % server.server_port,
            data=json.dumps({'question':'test failure'}).encode(), headers={'Content-Type':'application/json'})
        try:
            urllib.request.build_opener(urllib.request.ProxyHandler({})).open(req)
            assert False, 'expected HTTP failure'
        except urllib.error.HTTPError as error:
            result = json.load(error)
        record = webapp._load_answer_history()[0]
        assert result['history_id'] == record['id']
        assert record['answer']['output_status'] == 'execution_failed'
        assert 'mock-secret' not in record['answer']['error']
    finally:
        server.shutdown()
        server.server_close()
        thread.join()

def test_truncated_json_uses_one_larger_repair_and_records_failure():
    import io
    import pytest
    from chiral_rag.generator import generate_answer, DeepSeekError
    bodies = []
    def opener(request, timeout):
        bodies.append(json.loads(request.data))
        return io.BytesIO(json.dumps({'choices':[{'message':{'content':'{"answer":"unfinished'}, 'finish_reason':'length'}],
            'usage':{'completion_tokens':8000}}).encode())
    with pytest.raises(DeepSeekError) as failure:
        generate_answer('请设计完整的手性金纳米颗粒合成方案', [{'text_clean':'source', 'chunk_id':'one'}], 'fast', api_key='mock', opener=opener)
    assert len(bodies) == 2
    assert bodies[1]['max_tokens'] == min(bodies[0]['max_tokens'] * 2, 16000)
    assert failure.value.diagnostics['repair_finish_reason'] == 'length'
    assert failure.value.diagnostics['api_calls'] == 2
