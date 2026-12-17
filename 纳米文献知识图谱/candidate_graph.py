"""Read-only projection of DOI-scoped candidates; never accepts semantic claims."""
import json
import hashlib
from collections import Counter, defaultdict

KINDS = {'entities':'entity', 'experiments':'experiment', 'samples':'sample',
         'steps':'step', 'conditions':'condition', 'measurements':'measurement',
         'claims':'claim', 'hypotheses':'hypothesis', 'evidence':'evidence'}
REFS = {'experiment_ref':'experiments', 'sample_ref':'samples', 'step_ref':'steps',
        'material_ref':'entities', 'entity_ref':'entities'}


def _table_exists(con, name):
    return con.execute(
        "SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=?", (name,)
    ).fetchone() is not None


def _project_normalized(con, path):
    """Read the materialized v3.1 projection without recreating source nodes."""
    meta_row = con.execute("SELECT value FROM nk_graph_meta WHERE key='summary'").fetchone()
    graph_meta = json.loads(meta_row[0]) if meta_row else {}
    nodes = []
    for row in con.execute(
        "SELECT id,node_type,label,domain,category_path,payload FROM nk_graph_node ORDER BY id"
    ):
        details = json.loads(row['payload'])
        details.setdefault('academic_domain', row['domain'])
        details.setdefault('category_path', row['category_path'])
        nodes.append({
            'id': row['id'], 'raw_id': details.get('canonical_id') or details.get('source_record_id') or row['id'],
            'type': row['node_type'], 'label': row['label'], 'details': details,
        })
    edges = []
    if _table_exists(con, 'nk_relation_event') and _table_exists(con, 'nk_relation_mapping'):
        for row in con.execute(
            "SELECT e.event_id,e.source_record_id,e.field_path,e.field_name,e.raw_value,"
            "m.source_id,m.target_ids,m.relation,m.mapping_status FROM nk_relation_event e "
            "JOIN nk_relation_mapping m USING(event_id) WHERE m.mapping_status='mapped' ORDER BY e.event_id"
        ):
            for target in json.loads(row['target_ids']):
                edges.append({
                    'id': row['event_id'], 'source': row['source_id'], 'target': target,
                    'relation': row['relation'], 'details': {
                        'event_id': row['event_id'], 'source_record_id': row['source_record_id'],
                        'field_path': row['field_path'], 'field_name': row['field_name'],
                        'raw_value': row['raw_value'], 'mapping_status': row['mapping_status'],
                    },
                })
    else:
        for row in con.execute(
            "SELECT id,source_id,target_id,relation,member_count,payload FROM nk_graph_edge ORDER BY id"
        ):
            details = json.loads(row['payload'])
            details['member_count'] = row['member_count']
            edges.append({
                'id': row['id'], 'source': row['source_id'], 'target': row['target_id'],
                'relation': row['relation'], 'details': details,
            })
    counts = dict(Counter(n['type'] for n in nodes))
    normalization = {}
    if _table_exists(con, 'nk_meta'):
        row = con.execute("SELECT value FROM nk_meta WHERE key='summary'").fetchone()
        if row:
            normalization = json.loads(row[0]).get('stats', {})
    paper_count = con.execute("SELECT count(distinct doi) FROM record").fetchone()[0]
    document_count = con.execute(
        "SELECT count(distinct json_extract(payload,'$.document_id')) FROM record WHERE kind='evidence'"
    ).fetchone()[0]
    entity_count = con.execute("SELECT count(*) FROM record WHERE kind='entities'").fetchone()[0]
    mapped_mentions = normalization.get('mapped_mentions', 0) + normalization.get('local_mentions', 0)
    return {
        'database': str(path),
        'status': '规范化推理图：实体端点已归并；证据与判断由 RAG 引用提供；待定关系族不是精确谓词',
        'nodes': nodes, 'edges': edges, 'counts': counts,
        'academic': {
            'domain_labels': graph_meta.get('domain_labels', {}),
            'domain_counts': graph_meta.get('domain_counts', {}),
            'category_counts': graph_meta.get('category_counts', {}),
            'category_labels': graph_meta.get('category_labels', {}),
            'category_definitions': graph_meta.get('category_definitions', {}),
        },
        'corpus': {
            'paper_count': paper_count, 'document_count': document_count,
            'entity_count': entity_count, 'named_entity_count': entity_count,
            'accepted_entity_count': normalization.get('mapped_mentions', 0),
            'normalized_concepts': counts.get('canonical_concept', 0),
            'normalized_mentions': mapped_mentions,
            'fact_count': counts.get('fact', 0),
            'evidence_ref_count': graph_meta.get('evidence_ref_count', 0),
            'source_record_count': graph_meta.get('source_records_preserved', 0),
            'support_count': graph_meta.get('support_rows_preserved', 0),
        },
        'normalization': normalization,
        'projection_meta': graph_meta,
        'projection_audit': {
            'semantic_acceptance': False, 'source_records_preserved': True,
            'evidence_nodes_on_canvas': False, 'evidence_reference_count': graph_meta.get('evidence_ref_count', 0),
            'dangling_references': 0,
        },
    }

def project(con, path):
    if _table_exists(con, 'nk_graph_node') and _table_exists(con, 'nk_graph_edge'):
        return _project_normalized(con, path)
    rows = list(con.execute('select * from record order by id'))
    nodes, edges, unresolved = {}, [], []
    payloads = {}
    local = defaultdict(list)
    names = defaultdict(list)
    docs = set()
    normalized = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='mention_identity'").fetchone() is not None
    mention_to_concept = {}
    classifications = {}
    canonical_claims = {}
    if normalized:
        mention_to_concept = {r['record_id']: r['concept_id'] for r in con.execute('SELECT record_id,concept_id FROM mention_identity')}
        classifications = {r['record_id']: dict(r) for r in con.execute('SELECT * FROM classification_assignment')}
        canonical_claims = {r['claim_record_id']: dict(r) for r in con.execute('SELECT * FROM canonical_claim')}
    for r in rows:
        p = json.loads(r['payload'])
        payloads[r['id']] = p
        kind = KINDS[r['kind']]
        label = next((p[k] for k in ('canonical_name','name','raw_name','property','predicate','target_system') if p.get(k)), r['local_id'])
        nodes[r['id']] = dict(id=r['id'], raw_id=r['local_id'], type=kind,
            label=str(label), details={**p, 'doi': r['doi'], 'candidate_status': 'not_semantically_accepted'})
        if r['id'] in classifications:
            c = classifications[r['id']]
            nodes[r['id']]['details'].update(category_path=c['category_path'], classification_status=c['status'],
                                             legacy_category_path=c['legacy_category_path'], classification_rule=c['rule_id'])
        if r['id'] in mention_to_concept:
            nodes[r['id']]['details']['canonical_concept_id'] = mention_to_concept[r['id']]
        if r['id'] in canonical_claims:
            c = canonical_claims[r['id']]
            nodes[r['id']]['label'] = c['controlled_predicate']
            nodes[r['id']]['details'].update(controlled_predicate=c['controlled_predicate'],
                                             original_predicate=c['original_predicate'],
                                             relation_mapping_status=c['mapping_status'],
                                             relation_mapping_confidence=c['confidence'])
        local[(r['doi'], r['local_id'])].append(r['id'])
        if kind == 'entity' and p.get('canonical_name'):
            names[(p.get('entity_type'), p['canonical_name'].strip())].append(r['id'])
        if kind == 'evidence' and p.get('document_id'):
            docs.add((r['doi'], p['document_id']))
    seen = set()
    linked_pairs = set()
    def link(a, b, relation):
        if a in nodes and b in nodes and (a,b,relation) not in seen:
            seen.add((a,b,relation))
            linked_pairs.add((a, b))
            edge_id = hashlib.sha256(json.dumps([a, b, relation], ensure_ascii=False).encode('utf8')).hexdigest()
            edges.append(dict(id='e:' + edge_id, source=a, target=b, relation=relation, details={}))

    # Canonical concepts are additional projection nodes. Mentions, evidence and
    # all source records remain available for audit and full-network expansion.
    if normalized:
        aliases = defaultdict(list)
        for a in con.execute('SELECT concept_id,alias,alias_kind FROM concept_alias ORDER BY alias'):
            aliases[a['concept_id']].append({'name': a['alias'], 'kind': a['alias_kind']})
        concept_dois = defaultdict(set)
        concept_members = defaultdict(list)
        for record_id, concept_id in mention_to_concept.items():
            if record_id in nodes:
                concept_dois[concept_id].add(nodes[record_id]['details']['doi'])
                concept_members[concept_id].append(record_id)
        for c in con.execute('SELECT * FROM concept ORDER BY id'):
            nodes[c['id']] = dict(
                id=c['id'], raw_id=c['id'], type='canonical_concept', label=c['preferred_name'],
                details=dict(category_path=c['primary_category_path'], concept_kind=c['concept_kind'],
                             identity_status=c['identity_status'], rule_version=c['rule_version'],
                             mention_count=c['member_count'], paper_count=c['paper_count'],
                             aliases=aliases[c['id']], member_record_ids=concept_members[c['id']],
                             dois=sorted(concept_dois[c['id']]), candidate_status='normalized_not_semantically_accepted'))
    for r in rows:
        p = payloads[r['id']]
        # Only explicit references are projected; prose is never interpreted as an ID.
        def walk(obj, prefix=''):
            if isinstance(obj, dict):
                for key, value in obj.items():
                    field = prefix + key
                    ref_kind = next((kind for suffix, kind in REFS.items()
                                     if key == suffix or key.endswith('_' + suffix)), None)
                    if key.endswith('evidence_ids') and isinstance(value, list):
                        for eid in value:
                            target = f"{r['doi']}::evidence::{eid}"
                            if target in nodes:
                                link(r['id'], target, field)
                            else:
                                unresolved.append(dict(record_id=r['id'], field=field, value=eid))
                    elif key == 'evidence_id' and isinstance(value, str) and not (r['kind'] == 'evidence' and not prefix):
                        target = f"{r['doi']}::evidence::{value}"
                        if target in nodes:
                            link(r['id'], target, field)
                        else:
                            unresolved.append(dict(record_id=r['id'], field=field, value=value))
                    elif isinstance(value, str) and (ref_kind or key in ('subject_ref','object_ref')):
                        targets = ([f"{r['doi']}::{ref_kind}::{value}"] if ref_kind else local.get((r['doi'],value), []))
                        if len(targets) == 1 and targets[0] in nodes:
                            link(r['id'], targets[0], field)
                        else:
                            unresolved.append(dict(record_id=r['id'], field=field, value=value))
                    elif isinstance(value, (dict,list)):
                        walk(value, field+'.')
            elif isinstance(obj,list):
                for item in obj:
                    walk(item,prefix)
        walk(p)
        if r['id'] in mention_to_concept:
            link(r['id'], mention_to_concept[r['id']], 'mention_of')
        if r['kind'] == 'claims' and r['id'] in canonical_claims:
            relation = canonical_claims[r['id']]['controlled_predicate']
            subject = p.get('subject_ref')
            subject_ids = local.get((r['doi'], subject), []) if isinstance(subject, str) else []
            for subject_id in subject_ids:
                source = mention_to_concept.get(subject_id, subject_id)
                link(source, r['id'], relation)
            obj = p.get('object')
            if isinstance(obj, dict):
                for key, value in obj.items():
                    if isinstance(value, str) and (key.endswith('_ref') or key in ('subject_ref','object_ref')):
                        for target_id in local.get((r['doi'], value), []):
                            link(r['id'], mention_to_concept.get(target_id, target_id), 'object')
    for r in con.execute('select * from support'):
        if r['record_id'] not in nodes or r['evidence_id'] not in nodes:
            unresolved.append(dict(record_id=r['record_id'], field='support', value=r['evidence_id']))
        elif nodes[r['record_id']]['details']['doi'] != nodes[r['evidence_id']]['details']['doi'] or nodes[r['evidence_id']]['type'] != 'evidence':
            unresolved.append(dict(record_id=r['record_id'], field='support', value=r['evidence_id']))
        elif (r['record_id'], r['evidence_id']) not in linked_pairs:
            link(r['record_id'], r['evidence_id'], 'evidence_reference')
    # In legacy databases same spelling remains a candidate bridge. V3 databases
    # express accepted exact-name decisions via mention_of instead.
    if not normalized:
        for (entity_type, name), ids in names.items():
            if len(ids) > 1:
                for other in ids[1:]:
                    link(ids[0], other, 'same_name_candidate_not_identity')
    normalized_concepts = normalized_mentions = 0
    if normalized:
        normalized_concepts = con.execute('SELECT count(*) FROM concept').fetchone()[0]
        normalized_mentions = con.execute('SELECT count(*) FROM mention_identity').fetchone()[0]
    elif con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='entity_identity'").fetchone():
        normalized_concepts = con.execute('SELECT count(*) FROM canonical_method').fetchone()[0]
        for mapping in con.execute('SELECT i.*,m.rule_version FROM entity_identity i JOIN canonical_method m ON m.id=i.canonical_id'):
            if mapping['record_id'] not in nodes:
                unresolved.append(dict(record_id=mapping['record_id'], field='entity_identity', value=mapping['canonical_id']))
                continue
            nodes[mapping['record_id']]['details']['canonical_method_id'] = mapping['canonical_id']
            nodes[mapping['record_id']]['details']['identity_rule'] = mapping['rule_version']
            normalized_mentions += 1
    counts = dict(Counter(n['type'] for n in nodes.values()))
    normalization_stats = {}
    if normalized:
        normalization_stats = {r['key']: json.loads(r['value']) for r in con.execute('SELECT key,value FROM normalization_meta')}
    if con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='pdf_review'").fetchone():
        for row in con.execute('SELECT * FROM pdf_review'):
            review=json.loads(row['payload'])
            node=nodes.get(f"{row['doi']}::evidence::{review.get('evidence_id')}")
            if node:
                node['details']['pdf_visual_reinspection']=review
    return dict(database=str(path), status='候选图谱：证据定位已检查，语义未验收；同名连线不代表已消歧',
        nodes=list(nodes.values()), edges=edges, counts=counts,
        corpus=dict(paper_count=len({r['doi'] for r in rows}), document_count=len(docs),
            entity_count=counts.get('entity',0), named_entity_count=sum(map(len,names.values())),
            accepted_entity_count=0, normalized_concepts=normalized_concepts,
            normalized_mentions=normalized_mentions,
            normalized_method_concepts=con.execute('SELECT count(*) FROM canonical_method').fetchone()[0] if normalized else normalized_concepts,
            normalized_method_mentions=con.execute('SELECT count(*) FROM entity_identity').fetchone()[0] if normalized else normalized_mentions,
            duplicate_normalized_name_groups=sum(len(v)>1 for v in names.values())),
        normalization=normalization_stats,
        projection_audit=dict(unresolved_references=unresolved, semantic_acceptance=False,
                              source_records_preserved=True, evidence_nodes_preserved=True))
