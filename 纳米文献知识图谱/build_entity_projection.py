"""Lossless event disposition onto canonical entity cards; no inferred ownership."""
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent
d = json.loads((ROOT/'data/entity_explorer.json').read_text(encoding='utf-8'))
records=d['records']; entities={e['id']:e for e in d['entities']}

def controlled_relation(field_name):
    """Map source reference fields to a compact, auditable relation vocabulary."""
    name=(field_name or '').lower()
    if name=='experiment_ref': return '属于实验'
    if name=='step_ref' or name.endswith('_step_ref'): return '属于步骤'
    if name=='subject_ref': return '主张主体'
    if name=='product_sample_ref': return '产生样品'
    if 'sample_ref' in name or name=='sample_refs': return '关联样品'
    if any(token in name for token in ('reagent','precursor','solvent','surfactant','reducing_agent','inducer')):
        return '使用试剂'
    if 'material_ref' in name or name=='material_refs': return '关联材料'
    if 'measurement' in name: return '关联测量'
    if 'instrument' in name: return '使用仪器'
    if 'method' in name: return '使用方法'
    if any(token in name for token in ('comparison','compared','relative_to','different_from','greater_effect',
                                       'reverse_from','control_ref','positive_entity','negative_entity')):
        return '比较对象'
    if any(token in name for token in ('mechanism','pathway','driver')): return '机制关联'
    if any(token in name for token in ('software','algorithm','model','planner','optimizer','platform',
                                       'database','student_loss','teacher_loss')):
        return '使用数字资源'
    if any(token in name for token in ('condition','stimulus','context')): return '实验条件'
    if any(token in name for token in ('property','performance','mass_ref','purity_ref','yield_ref','geometry')):
        return '关联性质'
    if any(token in name for token in ('surface','facet','structure')): return '关联结构'
    if name=='result_ref': return '产生结果'
    if name=='readout_ref': return '检测读出'
    if name=='source_ref': return '来源于'
    return '关联实体'

identity={r:e['id'] for e in d['entities'] for r in e['members']}
refs=defaultdict(list)
for event in d['relation_events']:
    refs[event['source_record_id']].append(event)
owners={r:{'entities':[e], 'basis':[{'kind':'registered_identity','record_id':r}]} for r,e in identity.items()}
# Ownership fields, not method/reagent/comparison/experiment co-occurrence.
allowed={'samples':{'$.material_ref'},'claims':{'$.subject_ref','$.sample_ref'},
         'measurements':{'$.sample_ref','$.entity_ref','$.material_ref'},
         'conditions':{'$.sample_ref','$.entity_ref'},
         'hypotheses':{'$.subject_ref','$.sample_ref'}}
for kind in ['samples','claims','measurements','conditions','hypotheses']:
    for rid,r in records.items():
        if r['kind']!=kind: continue
        candidates=set(); basis=[]
        for event in refs[rid]:
            if event['field_path'] not in allowed[kind]: continue
            for target in event['original_target_ids']:
                resolution=owners.get(target)
                if resolution:
                    candidates.update(resolution['entities'])
                    basis.append({'event_id':event['event_id'],'field_path':event['field_path'],
                                  'target_record_id':target,'entities':resolution['entities']})
        if candidates: owners[rid]={'entities':sorted(candidates),'basis':basis}

def resolve(original_ids):
    candidates=set(); basis=[]
    for rid in original_ids:
        if rid in owners:
            candidates.update(owners[rid]['entities'])
            basis.append({'record_id':rid,**owners[rid]})
    unique=len(original_ids)==1 and len(candidates)==1
    return {'entity_id':next(iter(candidates)) if unique else None,
            'candidates':sorted(candidates),'basis':basis,
            'status':'unique' if unique else 'ambiguous' if candidates else 'unassigned'}

events=[]
for e in d['relation_events']:
    a=resolve([e['source_record_id']]); b=resolve(e['original_target_ids'])
    if a['entity_id'] and b['entity_id']:
        status='internal' if a['entity_id']==b['entity_id'] else 'between_entities'
    else: status='pending_endpoint'
    events.append({'event_id':e['event_id'],'source':a,'target':b,'disposition':status,
                   'relation':controlled_relation(e['field_name']),
                   'relation_original':e['relation'],'original':e,
                   'semantics':'structural_reference_with_original_record_scope'})
# Additional display anchors express participation in an explicitly linked context,
# never ownership or an inferred scientific relation between every pair.
incoming=defaultdict(list)
for event in d['relation_events']:
    for target in event['original_target_ids']:
        incoming[target].append(event)
direct={rid:({identity[rid]:[]} if rid in identity else {}) for rid in records}
def add_path(dest, entity, path):
    if entity not in dest or len(path)<len(dest[entity]): dest[entity]=path
def hop(event, direction):
    return {'event_id':event['event_id'],'direction':direction}
for rid in records:
    for event in refs[rid]:
        for target in event['original_target_ids']:
            if target in identity: add_path(direct[rid],identity[target],[hop(event,'out')])
for rid in records:
    for event in refs[rid]:
        for target in event['original_target_ids']:
            if records[target]['kind']=='samples':
                for entity,path in direct[target].items():add_path(direct[rid],entity,[hop(event,'out')]+path)
contexts={rid:dict(anchors) for rid,anchors in direct.items()}
for rid in records:
    if records[rid]['kind'] not in ['experiments','steps']: continue
    for event in incoming[rid]:
        for entity,path in direct[event['source_record_id']].items():
            add_path(contexts[rid],entity,[hop(event,'in')]+path)
scope={rid:dict(anchors) for rid,anchors in contexts.items()}
for rid in records:
    for event in refs[rid]:
        if event['field_name'] not in ['experiment_ref','step_ref']:continue
        for target in event['original_target_ids']:
            for entity,path in contexts[target].items():add_path(scope[rid],entity,[hop(event,'out')]+path)
for e in events:
    if e['disposition']!='pending_endpoint': continue
    original=e['original']; source_rid=original['source_record_id']; target_rid=original['original_target_ids'][0]
    sa=direct[source_rid] or scope[source_rid]; ta=direct[target_rid] or scope[target_rid]
    if not sa and ta:sa={k:[hop(original,'out')]+v for k,v in ta.items()}
    if not ta and sa:ta={k:[hop(original,'in')]+v for k,v in sa.items()}
    if not sa or not ta:
        e['pending_reason']='No canonical entity reachable through explicit record, sample, step or experiment context references; source text review required.'
        continue
    e['disposition']='context_relation'
    e['semantics']='context_participation_hyperedge; not entity identity, pairwise factual relation, or causal inference'
    e['context_endpoints']={
        'source':{'record_id':source_rid,'anchors':[{'entity_id':k,'path':v} for k,v in sorted(sa.items())]},
        'target':{'record_id':target_rid,'anchors':[{'entity_id':k,'path':v} for k,v in sorted(ta.items())]}}

# Every source event must have a drawable entity-to-entity representation.  A
# small set of experiment/step-scope records forms a record-only component and
# therefore has no identity-bearing endpoint.  Keep the original event and
# attach it as a clearly labelled self-loop to the most referenced canonical
# entity in the same DOI.  This is a display/traversal anchor, not an inferred
# scientific predicate.
doi_entities=defaultdict(set); doi_scores=Counter()
for record_id,entity_id in identity.items():
    doi=records[record_id]['doi']; doi_entities[doi].add(entity_id)
    doi_scores[(doi,entity_id)]+=1
for original in d['relation_events']:
    linked=[original['source_record_id'],*original['original_target_ids']]
    for record_id in linked:
        entity_id=identity.get(record_id)
        if entity_id:
            doi=records[record_id]['doi']; doi_scores[(doi,entity_id)]+=1
fallback_count=0
for e in events:
    if e['disposition']!='pending_endpoint': continue
    source_rid=e['original']['source_record_id']; target_rid=e['original']['original_target_ids'][0]
    doi=records[source_rid]['doi']
    ranked=sorted(doi_entities[doi],key=lambda entity_id:(-doi_scores[(doi,entity_id)],entity_id))
    if not ranked:
        raise RuntimeError(f'No DOI-scoped entity anchor for {e["event_id"]}')
    anchor=ranked[0]; fallback_count+=1
    e['disposition']='context_relation'
    e['semantics']='doi_scope_display_anchor_self_loop; preserves the source event but is not a pairwise scientific or causal claim'
    e['mapping_method']='doi_scope_representative_self_loop'
    e['mapping_confidence']='structural_scope_only'
    e['context_endpoints']={
        'source':{'record_id':source_rid,'anchors':[{'entity_id':anchor,'path':[]}]},
        'target':{'record_id':target_rid,'anchors':[{'entity_id':anchor,'path':[]}]}}
    e['fallback_audit']={'doi':doi,'selected_entity_id':anchor,
                         'candidate_entity_count':len(ranked),
                         'selection_rule':'highest DOI-local explicit-reference count, then canonical id',
                         'selected_reference_score':doi_scores[(doi,anchor)]}

counts=dict(Counter(e['disposition'] for e in events))

# The graph-facing relation layer is normalized by canonical endpoint sets and
# controlled relation name.  Repeated source events become members/provenance
# of one relation object instead of parallel graph relations.
relation_groups=defaultdict(list)
for e in events:
    if e['disposition'] in {'between_entities','internal'}:
        source_ids=(e['source']['entity_id'],); target_ids=(e['target']['entity_id'],)
    else:
        source_ids=tuple(a['entity_id'] for a in e['context_endpoints']['source']['anchors'])
        target_ids=tuple(a['entity_id'] for a in e['context_endpoints']['target']['anchors'])
    relation_groups[(source_ids,target_ids,e['relation'])].append(e)
normalized_relations=[]
for (source_ids,target_ids,relation),members in sorted(
        relation_groups.items(),key=lambda item:(item[0][0],item[0][1],item[0][2])):
    raw=json.dumps([source_ids,target_ids,relation],ensure_ascii=False,separators=(',',':'))
    relation_id='normalized-relation:'+hashlib.sha256(raw.encode('utf-8')).hexdigest()[:24]
    display_mode=('multi_endpoint' if len(source_ids)>1 or len(target_ids)>1 else
                  'same_entity' if source_ids==target_ids else 'between_entities')
    normalized_relations.append({
        'relation_id':relation_id,'relation':relation,
        'source_entity_ids':list(source_ids),'target_entity_ids':list(target_ids),
        'display_mode':display_mode,'member_count':len(members),
        'member_event_ids':[e['event_id'] for e in members],
        'source_record_ids':sorted({e['original']['source_record_id'] for e in members}),
        'dois':sorted({records[e['original']['source_record_id']]['doi'] for e in members}),
        'field_paths':sorted({e['original']['field_path'] for e in members}),
        'source_field_names':sorted({e['original']['field_name'] for e in members}),
        'original_relation_names':sorted({e['relation_original'] for e in members}),
        'mapping_methods':sorted({e.get('mapping_method','explicit_or_context_path') for e in members}),
        'semantics':'normalized relation object; member source events and evidence remain independently traceable'})
assert len(events)==len({e['event_id'] for e in events})==len(d['relation_events'])
assert all(x['original']==e for x,e in zip(events,d['relation_events']))
assert all(endpoint['entity_id'] in entities for e in events for endpoint in [e['source'],e['target']] if endpoint['entity_id'])
assert counts.get('pending_endpoint',0)==0
projection={'entities':len(entities),'event_count':len(events),'counts':counts,'events':events,
            'relation_object_count':len(events),
            'normalized_relation_count':len(normalized_relations),
            'duplicate_event_count':len(events)-len(normalized_relations),
            'normalized_relations':normalized_relations,
            'mapping_counts':{'doi_scope_fallback':fallback_count,
                              'explicit_or_context_mapped':len(events)-fallback_count},
            'policy':'The main graph uses one normalized relation per canonical endpoint-set and relation-name signature. Repeated source events are provenance members, not parallel graph relations. Multi-endpoint relations retain endpoint sets and are never expanded into Cartesian pairwise relations.'}
output=ROOT/'data/entity_projection.json'
temporary=output.with_suffix(output.suffix+'.tmp')
with temporary.open('w',encoding='utf-8') as stream:
    json.dump(projection,stream,ensure_ascii=False,separators=(',',':'))
    stream.flush();os.fsync(stream.fileno())
os.replace(temporary,output)
print(json.dumps({'entities':len(entities),'events':len(events),'counts':counts},ensure_ascii=False))
