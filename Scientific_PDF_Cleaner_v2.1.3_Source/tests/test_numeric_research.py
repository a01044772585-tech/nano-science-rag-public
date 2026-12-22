from chiral_rag.research_pipeline import run_research_pipeline, ResearchPipelineServices
from chiral_rag.webapp import _research_evidence_for_ui
import pytest

@pytest.mark.parametrize('variant',['text_rag','graph_ideas_rag','dual_drive'])
def test_spectra_in_selected_premise(variant):
    seen=[]
    def check(c):
        row=c['evidence'][0]
        assert '998' in row['text'] and 'spectra' in row['source_lanes']
        seen.append(row['evidence_ref_id'])
        return seen[-1]
    def draft(c):
        return dict(hypotheses=[dict(candidate_key='h',target='test',intervention='measure',
            expected_mechanism='x',expected_outcome='y',premise_ids=[check(c)])],selected_candidate_keys=['h'])
    def critique(c):
        check(c['evidence_summary'])
        return {}
    def final(c):
        check(c)
        return dict(text='998 cm⁻¹')
    services=ResearchPipelineServices(planner=lambda q:dict(goal=q),
        text_discover=lambda *_:dict(results=[]),graph_discover=lambda *_:dict(results=[]),
        spectra_discover=lambda state:[dict(document_id='doc',chunk_id='plot-id',document_role='supplementary',
            span=dict(page=40,plot_id='id',axes='Raman'),text_clean='约998 cm⁻¹')],
        draft_hypotheses=draft,critique=critique,final_writer=final,variant=variant)
    result=run_research_pipeline('拉曼',services)
    assert len(seen)==3 and len(set(seen))==1
    hit=_research_evidence_for_ui(result['research_state'])[0]
    assert hit['page_start']==40 and hit['plot_id']=='id'
    assert result['retrieval_calls_after_final']==0
