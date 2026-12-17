"""Read-only graph-assisted retrieval. Graph paths are retrieval hints, not evidence."""
from __future__ import annotations
import copy
import difflib
import hashlib
import json
import re
import sqlite3
import threading
import time
import unicodedata
from collections import defaultdict, deque
from pathlib import Path
from .graph_read_contract import CONTRACT_VERSION, READ_PROMPT, source_manifest, typed_relation_event

GRAPH_ROOT=Path(__file__).resolve().parents[3]/'纳米文献知识图谱'
ENTITY_SEED_LIMIT=10
_lock=threading.Lock()
_cache={}
_query_cache={}
_QUERY_CACHE_LIMIT=256

def normalize(text):
    return unicodedata.normalize('NFKC',str(text)).casefold().replace('−','-').replace('‑','-').replace('–','-')

_QUERY_STOPWORDS={'the','and','for','with','from','into','using','use','relationship','property','control','method','effect','enhancement','nanoparticle','nanoparticles','nanocrystal','nanocrystals'}
def _english_tokens(text):
    return {token for token in re.findall(r'[a-z][a-z0-9]*',normalize(text).replace('-',' ')) if len(token)>=3 and token not in _QUERY_STOPWORDS}

def _near_token(left,right):
    if left==right:return True
    prefix=len(next((left[:i] for i in range(min(len(left),len(right)),0,-1) if left[:i]==right[:i]),''))
    return (prefix>=3 and prefix/min(len(left),len(right))>=.72) or difflib.SequenceMatcher(None,left,right).ratio()>=.74

def _load(root):
    path=root/'data/entity_explorer.json'; db=root/'data/current_candidate.sqlite'
    wal=Path(str(db)+'-wal')
    key=(str(root),path.stat().st_mtime_ns,db.stat().st_mtime_ns,db.stat().st_size,
         (wal.stat().st_mtime_ns,wal.stat().st_size) if wal.exists() else None)
    with _lock:
        if _cache.get('key')==key:return _cache['value']
        data=json.loads(path.read_text(encoding='utf-8'))
        manifest=data['meta'].get('source_table_manifest_v1')
        if manifest:
            con=sqlite3.connect(f'file:{db.resolve().as_posix()}?mode=ro',uri=True)
            try:
                con.execute('BEGIN')
                if source_manifest(con)!=manifest:raise ValueError('graph_snapshot_stale')
            finally:con.close()
        elif wal.exists() or hashlib.sha256(db.read_bytes()).hexdigest()!=data['meta']['source_database_sha256']:
            raise ValueError('graph_snapshot_stale')
        records=data['records']; members={rid:e['id'] for e in data['entities'] for rid in e['members']}
        aliases={}; adj=defaultdict(list); links=defaultdict(list)
        for entity in data['entities']:
            names={entity['name'],*entity.get('aliases',[])}
            for rid in entity['members']:
                raw=records[rid]['data']
                for k in ['raw_name','name']:names.add(raw.get(k) or '')
            aliases[entity['id']]={normalize(n) for n in names if len(str(n).strip())>=3}
        for event in data['relation_events']:
            for target in event['original_target_ids']:
                adj[event['source_record_id']].append((target,event,'out'))
                adj[target].append((event['source_record_id'],event,'in'))
        for link in data['evidence_links']:links[link['owner_record_id']].append(link)
        value=(data,aliases,adj,links,members)
        _cache.update(key=key,value=value)
        return value


def _rag_source_version(path):
    """Hash source/index rows while ignoring mutable query-log tables."""
    database=Path(path)
    con=sqlite3.connect(f'file:{database.resolve().as_posix()}?mode=ro',uri=True)
    try:
        documents=con.execute(
            'SELECT document_id,source_hash,context_id,document_role FROM documents ORDER BY document_id'
        ).fetchall()
        index=con.execute(
            'SELECT index_version,embedding_model,model_revision,chunk_count,document_count '
            'FROM index_runs ORDER BY run_id DESC LIMIT 1'
        ).fetchone()
    finally:con.close()
    return hashlib.sha256(json.dumps(
        {'documents':[tuple(row) for row in documents], 'index':tuple(index) if index else None},
        ensure_ascii=False,separators=(',',':'),
    ).encode('utf-8')).hexdigest()

def _graph_context_uncached(question, rag_db, *, doi='', max_hops=2, max_chunks=24,
                            max_visited=1500, graph_root=GRAPH_ROOT, seed_chunks=(), operator=''):
    started=time.perf_counter()
    trace={'enabled':True,'status':'no_match','matched_entities':[],'paths':[],
           'reader_contract_version':CONTRACT_VERSION,'reader_prompt':READ_PROMPT,
           'policy':'Graph only selects source passages. Context participation is not causal evidence.',
           'rejected_evidence':[]}
    try:
        data,aliases,adj,links,members=_load(Path(graph_root)); records=data['records']
        q=normalize(question); max_hops=max(1,min(4,int(max_hops))); max_chunks=max(1,min(48,int(max_chunks)))
        max_visited=max(1,min(1500,int(max_visited)))
        matches=[]
        for entity in data['entities']:
            if doi and not any(records[r]['doi'].casefold()==doi.casefold() for r in entity['members']):continue
            hits=[n for n in aliases[entity['id']] if re.search(r'(?<![\w-])'+re.escape(n)+r'(?![\w-])',q)]
            if hits:matches.append((1000+max(map(len,hits)),entity,hits,'question_name'))
        # One translated surface form can occur on many sample-specific
        # entities. Keep at most two representatives so one term (for example
        # g-factor) cannot crowd every other explicit concept out of the seed set.
        grouped=defaultdict(list)
        for item in matches:
            key=max(item[2],key=len);grouped[key].append(item)
        matches=[]
        for key,items in grouped.items():
            items.sort(key=lambda x:(normalize(x[1]['name'])!=key,len(x[1]['name']),x[1]['id']))
            unique=[];seen_labels=set()
            for item in items:
                label=normalize(item[1]['name'])
                if label in seen_labels:continue
                seen_labels.add(label);unique.append(item)
                if len(unique)>=2:break
            matches.extend(unique)
        matched_ids={x[1]['id'] for x in matches}
        # The RAG planner supplies English direct/conceptual query lanes. Match
        # those translated terms generically by token overlap and morphology;
        # do not maintain a second Chinese-English dictionary in the graph.
        query_tokens=_english_tokens(q);fuzzy=[]
        if len(query_tokens)>=2:
            by_label={}
            for entity in data['entities']:
                if entity['id'] in matched_ids:continue
                if doi and not any(records[r]['doi'].casefold()==doi.casefold() for r in entity['members']):continue
                entity_tokens=_english_tokens(' '.join([entity['name'],*entity.get('aliases',[])]))
                covered={qt for qt in query_tokens if any(_near_token(qt,et) for et in entity_tokens)}
                if len(covered)<2:continue
                score=len(covered)*100+len(covered)/max(1,len(entity_tokens))*10-len(entity['name'])/1000
                label=normalize(entity['name']);item=(score,entity,covered)
                if label not in by_label or score>by_label[label][0]:by_label[label]=item
            fuzzy=list(by_label.values());used_tokens=set()
            for _,_,surface_hits,_ in matches:
                for surface in surface_hits:used_tokens.update(_english_tokens(surface))
            while fuzzy and len(matches)<ENTITY_SEED_LIMIT:
                item=max(fuzzy,key=lambda x:(len(x[2]-used_tokens),x[0],x[1]['id']))
                fuzzy.remove(item);score,entity,covered=item
                matches.append((500+score,entity,sorted(covered),'rag_translated_query_overlap'))
                matched_ids.add(entity['id']);used_tokens.update(covered)
        if len(matches)<ENTITY_SEED_LIMIT and seed_chunks:
            # Evidence is commonly attached to a claim/experiment record, not
            # directly to the entity record. Walk at most two original graph
            # events from each retrieved chunk owner back to canonical entity
            # members. This is a retrieval anchor, never an identity merge.
            ranked_seeds=list(dict.fromkeys(seed_chunks[:12]));seed_weight={cid:len(ranked_seeds)-i for i,cid in enumerate(ranked_seeds)}
            votes=defaultdict(float)
            for owner,owner_links in links.items():
                weight=max((seed_weight.get(link.get('chunk_id'),0) for link in owner_links),default=0)
                if not weight or owner not in records:continue
                queue2=deque([(owner,0)]);seen2={owner}
                while queue2:
                    rid,depth=queue2.popleft()
                    if doi and records[rid]['doi'].casefold()!=doi.casefold():continue
                    entity_id=members.get(rid)
                    if entity_id:votes[entity_id]+=weight/(depth+1)
                    if depth>=2:continue
                    for target,_,_ in adj[rid]:
                        if target in seen2 or target not in records:continue
                        if records[target]['doi']!=records[owner]['doi']:continue
                        seen2.add(target);queue2.append((target,depth+1))
            matches.extend((votes[e['id']],e,[],'retrieved_source_graph_anchor') for e in data['entities'] if votes[e['id']] and e['id'] not in matched_ids)
        matches.sort(key=lambda x:(-x[0],x[1]['id'])); matches=matches[:ENTITY_SEED_LIMIT]
        if not matches:return {'results':[],'graph_context':trace}
        trace['matched_entities']=[{'id':e['id'],'name':e['name'],'matched_names':names,'match_basis':basis} for _,e,names,basis in matches]
        trace['graph_version']=data['meta']['source_fingerprint']
        visited={}; queue=deque()
        for _,entity,_,_ in matches:
            for rid in entity['members']:
                if not doi or records[rid]['doi'].casefold()==doi.casefold():
                    if len(visited) < max_visited:
                        visited[rid]=(entity['id'],[],0);queue.append(rid)
        unvisited_frontier=[]
        while queue and len(visited)<max_visited:
            rid=queue.popleft(); entity_id,path,scientific_depth=visited[rid]
            # Experiment/step nodes are useful for condition and evidence lookup;
            # they are no longer universal terminal nodes.  Structural expansion
            # has its own bounded allowance and does not consume scientific hops.
            if len(path)>=8:
                unvisited_frontier.append({'record_id':rid,'reason':'structural_path_limit'})
                continue
            for target,event,direction in adj[rid]:
                if target in visited or target not in records:continue
                if doi and records[target]['doi'].casefold()!=doi.casefold():continue
                if records[target]['doi']!=records[rid]['doi']:continue
                typed=typed_relation_event(event,source_kind=records[rid]['kind'],target_kind=records[target]['kind'])
                next_scientific=scientific_depth + int(typed['relation_kind'] in {'scientific_claim','unresolved'})
                if next_scientific>max_hops:
                    unvisited_frontier.append({'record_id':target,'from_record':rid,
                        'event_id':event['event_id'],'reason':'scientific_depth_budget'})
                    continue
                new_path=path+[{'event_id':event['event_id'],'direction':direction,
                    'traversal_direction':direction,'field_path':event['field_path'],
                    'original_relation':event.get('relation') or event.get('field_name'),
                    'relation_kind':typed['relation_kind'],
                    'conditions':typed['conditions'],
                    'original_source_record':event['source_record_id'],
                    'original_target_records':event['original_target_ids'],
                    'from_record':rid,'to_record':target}]
                visited[target]=(entity_id,new_path,next_scientific);queue.append(target)
                if len(visited)>=max_visited:break
        terms=set(re.findall(r'[a-z0-9]{3,}|[\u4e00-\u9fff]{2,}',q))
        candidates=[]
        for rid,(entity_id,path,_) in visited.items():
            record=records[rid]; rawtext=normalize(json.dumps(record['data'],ensure_ascii=False))
            relevance=sum(t in rawtext for t in terms)
            for link in links[rid]:
                evidence=records.get(link['evidence_id'],{}).get('data',{})
                candidates.append((relevance-len(path)*.1,link,evidence,entity_id,path,rid))
        candidates.sort(key=lambda x:(-x[0],x[1]['link_id']))
        from .graph_research_operators import select_operator_candidates
        candidates, comparisons = select_operator_candidates(
            candidates[:256], records, members, operator)
        trace['operator'] = operator or 'general_retrieval'
        trace['operator_comparisons'] = comparisons
        trace['operator_semantics'] = 'structural candidates; source and condition verification required'
        con=sqlite3.connect(f'file:{Path(rag_db).resolve().as_posix()}?mode=ro',uri=True);con.row_factory=sqlite3.Row
        results={}
        try:
            for _,link,evidence,entity_id,path,rid in candidates[:256]:
                cid=link.get('chunk_id')
                row=con.execute('SELECT c.*,d.title,d.doi,d.context_id,d.document_role,d.context_title FROM chunks c JOIN documents d USING(document_id) WHERE c.chunk_id=?',(cid,)).fetchone()
                a,b=link.get('start'),link.get('end');quote=evidence.get('quote')
                valid=(row and row['document_id']==link.get('document_id') and isinstance(a,int) and isinstance(b,int) and 0<=a<=b<=len(row['text_clean']) and row['text_clean'][a:b]==quote and (not doi or (row['doi'] or '').casefold()==doi.casefold()))
                if not valid:
                    trace['rejected_evidence'].append({'link_id':link['link_id'],'reason':'missing_changed_or_out_of_scope'});continue
                provenance={'entity_id':entity_id,'record_id':rid,'event_path':path,'link_id':link['link_id'],
                            'evidence_role_original':link['role'],'start':a,'end':b,'quote_hash':hashlib.sha256(quote.encode()).hexdigest(),
                            'content_hash':row['content_hash'],'experiment_ref':records[rid]['data'].get('experiment_ref'),
                            'sample_ref':records[rid]['data'].get('sample_ref')}
                provenance['operator'] = operator or 'general_retrieval'
                provenance['comparison_candidates'] = comparisons.get(link['link_id'], [])
                if cid in results:
                    if len(results[cid]['graph_provenance'])<8:results[cid]['graph_provenance'].append(provenance)
                    continue
                if len(results)>=max_chunks:continue
                fields=['chunk_id','document_id','title','doi','context_id','document_role','context_title','ordinal','page_start','page_end','token_count','text_clean','previous_chunk_id','next_chunk_id','content_hash']
                hit={k:row[k] for k in fields};hit.update(section_path=json.loads(row['section_path_json']),related_document_ids=[],main_document_id=None,
                    bm25_score=None,dense_score=None,rrf_score=None,rerank_score=None,retrieval_lanes=['graph'],
                    evidence_role='graph_retrieval_candidate',graph_provenance=[provenance],
                    source_version=row['content_hash'],expected_content_hash=row['content_hash'])
                results[cid]=hit
        finally:con.close()
        trace.update(status='ok' if results else 'no_current_evidence',visited_records=len(visited),candidate_chunks=len(results),
                     unvisited_frontier=unvisited_frontier,
                     paths=[{'chunk_id':h['chunk_id'],'provenance':h['graph_provenance']} for h in results.values()])
        return {'results':list(results.values()),'graph_context':trace}
    except Exception as exc:
        trace.update(status='fallback',reason=str(exc) if str(exc)=='graph_snapshot_stale' else type(exc).__name__)
        trace['message']='图谱源数据与快照不一致，请重新导出快照；普通 RAG 仍可独立检索。' if str(exc)=='graph_snapshot_stale' else '图谱读取失败；请检查图谱文件和 RAG 数据库，普通 RAG 不应因此中断。'
        return {'results':[],'graph_context':trace}
    finally:trace['latency_ms']=round((time.perf_counter()-started)*1000,2)


def graph_context(question, rag_db, *, doi='', max_hops=2, max_chunks=24,
                  max_visited=1500, graph_root=GRAPH_ROOT, seed_chunks=(),
                  artifact_cache=None, operator=''):
    """Read graph context with source-versioned query/frontier reuse.

    The cache key includes both graph and RAG database versions plus every
    traversal budget.  Cached graph candidates remain retrieval hints and are
    revalidated automatically whenever either source file changes.
    """
    root=Path(graph_root); rag_path=Path(rag_db)
    try:
        data,*_=_load(root)
        graph_version=str(data.get('meta',{}).get('source_fingerprint') or '')
        rag_version=_rag_source_version(rag_path)
    except Exception:
        return _graph_context_uncached(
            question,rag_db,doi=doi,max_hops=max_hops,max_chunks=max_chunks,
            max_visited=max_visited,graph_root=root,seed_chunks=seed_chunks,operator=operator,
        )
    key_payload={
        'question':normalize(question),'doi':str(doi or '').casefold(),
        'max_hops':int(max_hops),'max_chunks':int(max_chunks),'max_visited':int(max_visited),
        'seed_chunks':list(seed_chunks),'graph_version':graph_version,'rag_version':rag_version,
        'operator':operator,'reader_implementation':'research-operators-v1',
    }
    if artifact_cache is not None:
        cached=artifact_cache.get_graph_result(key_payload)
    else:
        digest=hashlib.sha256(json.dumps(key_payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        with _lock:cached=copy.deepcopy(_query_cache.get(digest))
    if cached is not None:
        output=copy.deepcopy(cached)
        output.setdefault('graph_context',{})['query_cache']={
            'hit':True,'persistent':artifact_cache is not None,
            'graph_version':graph_version,'rag_version':rag_version,
        }
        output['graph_context']['latency_ms']=0.0
        return output
    output=_graph_context_uncached(
        question,rag_db,doi=doi,max_hops=max_hops,max_chunks=max_chunks,
        max_visited=max_visited,graph_root=root,seed_chunks=seed_chunks,operator=operator,
    )
    output.setdefault('graph_context',{})['query_cache']={
        'hit':False,'persistent':artifact_cache is not None,
        'graph_version':graph_version,'rag_version':rag_version,
    }
    if output['graph_context'].get('status')!='fallback':
        if artifact_cache is not None:
            artifact_cache.put_graph_result(
                key_payload,output,graph_version=graph_version,rag_version=rag_version,
            )
        else:
            with _lock:
                _query_cache[digest]=copy.deepcopy(output)
                while len(_query_cache)>_QUERY_CACHE_LIMIT:
                    _query_cache.pop(next(iter(_query_cache)))
    return output

def augment_report(report, question, rag_db, *, doi='', top_k=12, reranker=None,
                   graph_root=GRAPH_ROOT, graph_query=None, artifact_cache=None):
    """Merge before EvidenceHandoff/audit; failure returns untouched baseline evidence."""
    extra=graph_context(graph_query or question,rag_db,doi=doi,graph_root=graph_root,
                        seed_chunks=[h['chunk_id'] for h in report['results']],
                        artifact_cache=artifact_cache)
    out=copy.deepcopy(report);trace=extra['graph_context'];out['graph_context']=trace
    if not extra['results']:return out
    try:
        merged={h['chunk_id']:copy.deepcopy(h) for h in report['results']}
        for h in extra['results']:
            if h['chunk_id'] in merged:
                merged[h['chunk_id']]['graph_provenance']=h['graph_provenance']
                merged[h['chunk_id']]['retrieval_lanes']=list(dict.fromkeys(merged[h['chunk_id']].get('retrieval_lanes',[])+['graph']))
            else:merged[h['chunk_id']]=h
        hits=list(merged.values())
        if reranker is None:raise ValueError('reranker_unavailable')
        passages=[f"Context title: {h.get('context_title','')}\nDOI: {h.get('doi') or 'unknown'}\nSource role: {h.get('document_role','')}\nDocument title: {h.get('title','')}\nSection: {' > '.join(h.get('section_path') or []) or 'Unsectioned'}\nPassage: {h['text_clean']}" for h in hits]
        scores=reranker.score(question,passages,batch_size=4)
        if len(scores)!=len(hits):raise ValueError('reranker_count_mismatch')
        for hit,score in zip(hits,scores):hit['rerank_score']=float(score)
        hits.sort(key=lambda h:(-h['rerank_score'],h['chunk_id']))
        chosen=[]; per_document=defaultdict(int)
        # The per-paper cap is only a diversity rule for corpus-wide search.
        # With an explicit DOI the user intentionally selected one paper, so
        # applying the cap would silently truncate top_k to three passages.
        per_document_limit=None if str(doi or '').strip() else 3
        for hit in hits:
            if per_document_limit is not None and per_document[hit['document_id']]>=per_document_limit:continue
            chosen.append(hit);per_document[hit['document_id']]+=1
            if len(chosen)>=top_k:break
        for i,h in enumerate(chosen,1):h['rank']=i;h['rerank_rank']=i
        out['results']=chosen
        trace.update(merged_candidates=len(hits),selected_graph_chunks=sum(bool(h.get('graph_provenance')) for h in chosen),
                     selected_chunk_ids=[h['chunk_id'] for h in chosen],status='merged')
        out.setdefault('candidate_counts',{}).update(graph=len(extra['results']),graph_merged=len(hits),final=len(chosen))
        out.setdefault('retrieval_trace',{})['graph_context']=trace
        return out
    except Exception as exc:
        trace.update(status='fallback',reason=type(exc).__name__)
        return out
