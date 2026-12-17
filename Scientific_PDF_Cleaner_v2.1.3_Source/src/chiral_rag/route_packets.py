"""Bounded local MAIN/SI expansion and source-isolated packet ranking.

Packets are paper candidates, NOT proof that all samples in a paper share a
recipe. No condition values are merged or inferred here.
"""
from collections import defaultdict
import hashlib
import json
import re

from .evidence_expansion import (
    PROTOCOL_ANALYSIS_VERSION, _PROTOCOL_STAGES, analyze_protocol_chunk,
)
from .evidence_handoff import EvidenceHandoff
from .retrieval_engine_v2 import _make_hits


def build_route_packets(connection, seeds, question='', scorer=None, max_total=48,
                        max_contexts=48, max_routes=3, max_chars=100000,
                        analysis_cache=None):
    groups = {}
    for seed in seeds:
        context = str(seed.get('context_id') or '')
        if context and context not in groups:
            groups[context] = seed
    contexts = list(groups)[:max_contexts]
    if max_total <= 0 or max_routes <= 0:
        return [], {'policy':'route_packets_v2','routes':[],'reason':'zero_budget',
                    'candidate_elimination_log':[{'chunk_id':str(s.get('chunk_id') or ''),
                        'reason':'zero_budget'} for s in seeds]}
    if not contexts:
        retained = list(seeds)[:max_total]
        return retained, {'policy':'route_packets_v2', 'routes':[], 'reason':'no_context_metadata',
            'candidate_elimination_log':[{'chunk_id':str(s.get('chunk_id') or ''),
                'reason':'chunk_budget'} for s in seeds[max_total:]]}
    rows = connection.execute('''SELECT c.chunk_id,c.ordinal,c.document_id,c.section_path_json,
        c.text_clean,c.previous_chunk_id,c.next_chunk_id,d.context_id,d.doi,d.document_role
        FROM chunks c JOIN documents d ON d.document_id=c.document_id
        WHERE d.context_id IN (%s) ORDER BY d.document_id,c.ordinal''' % ','.join('?' for _ in contexts), contexts).fetchall()
    by_context = defaultdict(list)
    for row in rows:
        # A context linkage cannot authorize crossing a conflicting DOI.
        expected = str(groups[row['context_id']].get('doi') or '').lower()
        if expected and row['doi'] and expected != str(row['doi']).lower():
            continue
        by_context[row['context_id']].append(dict(row))
    seed_ids = {str(s.get('chunk_id')) for s in seeds}
    packets = []
    for rank, context in enumerate(contexts):
        source = by_context[context]
        analyses = {}
        ids = {r['chunk_id']:r for r in source}
        for r in source:
            section = json.loads(r['section_path_json'] or '[]')
            leaf = str(section[-1]) if section else ''
            if analysis_cache is not None:
                analyses[r['chunk_id']], _ = analysis_cache.protocol_analysis(
                    leaf, r['text_clean'], analyze_protocol_chunk,
                    analyzer_version=PROTOCOL_ANALYSIS_VERSION,
                    source_locator=f"{r['document_id']}:{r['chunk_id']}",
                )
            else:
                analyses[r['chunk_id']] = analyze_protocol_chunk(leaf, r['text_clean'])
        candidates = {r['chunk_id'] for r in source
                      if analyses[r['chunk_id']]['stage_labels'] or r['chunk_id'] in seed_ids}
        # Restore immediate same-document continuations, without concatenating
        # experimental branches or dropping source boundaries.
        for cid in list(candidates):
            r = ids[cid]
            for adjacent in (r['previous_chunk_id'], r['next_chunk_id']):
                if adjacent in ids and ids[adjacent]['document_id'] == r['document_id']:
                    candidates.add(adjacent)
        eligible = [r for r in source if r['chunk_id'] in candidates]
        summary = str(groups[context].get('title') or '') + '\n'
        # Every stage contributes to the ranking representation; no single long
        # introduction or reagent list consumes the entire representation.
        summary += '\n'.join(r['text_clean'][:220] for r in eligible if r['chunk_id'] in seed_ids)[:650]
        for stage, _ in _PROTOCOL_STAGES:
            rows_in_stage = [r for r in eligible if stage in analyses[r['chunk_id']]['stage_labels']]
            if rows_in_stage:
                summary += '\n' + stage + ': ' + rows_in_stage[0]['text_clean'][:180]
        packets.append({'context_id':context, 'doi':groups[context].get('doi'),
            'packet_id':'P' + hashlib.sha256(context.encode()).hexdigest()[:10],
            'retrieval_rank':rank + 1, 'rows':eligible, 'analyses':analyses,
            'summary':summary, 'scanned_chunks':len(source),
            'evidence_role':str(groups[context].get('evidence_role') or 'direct_candidate'),
            'document_roles':sorted({r['document_role'] for r in source}),
            'stage_candidates':sorted({stage for value in analyses.values() for stage in value['stage_labels']}),
            'field_candidates':sorted({field for value in analyses.values() for field in value['field_labels']})})
    scores = list(scorer(question, [p['summary'] for p in packets])) if scorer else [0.0] * len(packets)
    score_order = sorted(range(len(packets)), key=lambda i:float(scores[i]), reverse=True)
    score_ranks = {i:n+1 for n,i in enumerate(score_order)}
    for i,p in enumerate(packets):
        p['semantic_score'] = float(scores[i])
        p['ranking_score'] = (0.85 / score_ranks[i] if scorer else 0) + 0.1 / p['retrieval_rank'] + 0.05 * len(p['stage_candidates']) / len(_PROTOCOL_STAGES)
        p['retained_chunk_ids'] = []
        p['omitted_chunk_ids'] = [r['chunk_id'] for r in p['rows']]
        p['selected'] = False
    packets.sort(key=lambda p:p['ranking_score'], reverse=True)
    route_limit = min(max_routes, max_total, len(packets))
    selected = []
    # Reserve a source slot for each scientific role when it is available:
    # target-system baseline, mechanism/property bridge, and transfer boundary.
    # The remaining slots are filled by the normal packet ranking.
    for role_prefix in ('direct', 'conceptual_bridge', 'analogical'):
        match = next((p for p in packets
                      if p not in selected and str(p.get('evidence_role') or '').startswith(role_prefix)), None)
        if match is not None and len(selected) < route_limit:
            selected.append(match)
    selected.extend(p for p in packets if p not in selected) 
    selected = selected[:route_limit]
    selected_ids = {p['packet_id'] for p in selected}
    chosen = []
    chosen_set = set()
    metadata = {}
    elimination = []
    used_chars = 0

    def keep(packet, row, reason):
        """Retain one intact source chunk; no group is partially sliced."""
        nonlocal used_chars
        cid = row['chunk_id']
        if cid in chosen_set:
            return True
        if len(chosen) >= max_total:
            return False
        size = len(row['text_clean'])
        if used_chars + size > max_chars:
            return False
        analysis = packet['analyses'][cid]
        section_path = json.loads(row['section_path_json'] or '[]')
        group_source = json.dumps([
            row['document_id'], section_path, analysis['branch_labels'], cid,
        ], ensure_ascii=False, sort_keys=True)
        evidence_group_id = 'G' + hashlib.sha256(group_source.encode()).hexdigest()[:12]
        metadata[cid] = {
            'route_packet_id':packet['packet_id'], 'route_context':packet['context_id'],
            'source_quality_flags':['unresolved_math_ocr'] if re.search(r'\\not\s*\{\s*q\s*\}|\ufffd',row['text_clean']) else [],
            'source_branch_hint':section_path,
            'branch_assignment':analysis['branch_assignment'],
            'source_branch_labels':analysis['branch_labels'],
            'source_branch_segments':analysis['branch_segments'],
            'source_ordinal':row['ordinal'],
            'expansion_stage':(analysis['stage_labels'] or [None])[0],
            'expansion_stages':analysis['stage_labels'],
            'protocol_fields':analysis['field_labels'],
            'critical_protocol_evidence':analysis['critical_protocol_evidence'],
            'critical_evidence_group_id':evidence_group_id,
            'source_text_hash':hashlib.sha256(row['text_clean'].encode('utf-8')).hexdigest(),
            'selection_reason':reason + '；同文分支仍按显式范围分开，不自动合并条件',
        }
        chosen.append(cid); chosen_set.add(cid); used_chars += size
        return True

    # 1. Protect high-information target-route chunks before any average-paper
    # allocation.  This is the regression guard for complete recipe operations.
    direct_packets = [p for p in selected if str(p.get('evidence_role') or '').startswith('direct')]
    for packet in direct_packets:
        ranked = sorted(packet['rows'], key=lambda row: (
            row['chunk_id'] not in seed_ids,
            -len(packet['analyses'][row['chunk_id']]['field_labels']),
            not packet['analyses'][row['chunk_id']]['critical_protocol_evidence'],
            row['ordinal'],
        ))
        best_seed = next((row for row in ranked if row['chunk_id'] in seed_ids), None)
        recipe_rows = [row for row in packet['rows']
                       if packet['analyses'][row['chunk_id']]['critical_protocol_evidence']]
        best_recipe = min(recipe_rows, key=lambda row: (
            -len(packet['analyses'][row['chunk_id']]['field_labels']), row['ordinal'],
        ), default=None)
        if best_seed:
            keep(packet, best_seed, '目标路线原始召回锚点')
        if best_recipe:
            keep(packet, best_recipe, '目标路线关键用量/顺序/条件证据组优先保护')

    # 2. Every selected scientific role receives an anchor if the hard budget
    # permits.  This is diversity reservation, not an equal-paper quota.
    for packet in selected:
        ranked = sorted(packet['rows'], key=lambda row: (
            row['chunk_id'] not in seed_ids,
            not packet['analyses'][row['chunk_id']]['critical_protocol_evidence'],
            -len(packet['analyses'][row['chunk_id']]['field_labels']),
            row['ordinal'],
        ))
        if ranked:
            keep(packet, ranked[0], '保留所选科学路线的来源锚点')

    # 3. Fill by uncovered field/stage gain across packets.  A long paper no
    # longer loses its key operation merely because routes were averaged.
    covered_fields = set()
    covered_stages = set()
    for cid in chosen:
        covered_fields.update(metadata[cid]['protocol_fields'])
        covered_stages.update(metadata[cid]['expansion_stages'])
    remaining_rows = [(packet, row) for packet in selected for row in packet['rows']
                      if row['chunk_id'] not in chosen_set]
    while remaining_rows and len(chosen) < max_total:
        remaining_rows.sort(key=lambda item: (
            -len(set(item[0]['analyses'][item[1]['chunk_id']]['field_labels']) - covered_fields),
            -len(set(item[0]['analyses'][item[1]['chunk_id']]['stage_labels']) - covered_stages),
            not item[0]['analyses'][item[1]['chunk_id']]['critical_protocol_evidence'],
            item[0]['retrieval_rank'], item[1]['ordinal'],
        ))
        packet, row = remaining_rows.pop(0)
        if keep(packet, row, '按尚未覆盖的协议字段和阶段补全'):
            covered_fields.update(metadata[row['chunk_id']]['protocol_fields'])
            covered_stages.update(metadata[row['chunk_id']]['expansion_stages'])
        elif used_chars >= max_chars:
            break

    for packet in selected:
        packet['selected'] = True
        retained = [r['chunk_id'] for r in packet['rows'] if r['chunk_id'] in chosen_set]
        packet['retained_chunk_ids'] = retained
        packet['omitted_chunk_ids'] = [r['chunk_id'] for r in packet['rows'] if r['chunk_id'] not in chosen_set]
        for cid in retained:
            metadata[cid]['packet_budget_omitted'] = len(packet['omitted_chunk_ids'])
        for row in packet['rows']:
            if row['chunk_id'] not in chosen_set:
                elimination.append({'chunk_id':row['chunk_id'], 'context_id':packet['context_id'],
                    'packet_id':packet['packet_id'],
                    'reason':'chunk_budget' if len(chosen) >= max_total else 'character_budget',
                    'stage_labels':packet['analyses'][row['chunk_id']]['stage_labels'],
                    'field_labels':packet['analyses'][row['chunk_id']]['field_labels']})
    for packet in packets:
        if packet['packet_id'] not in selected_ids:
            for row in packet['rows']:
                elimination.append({'chunk_id':row['chunk_id'], 'context_id':packet['context_id'],
                    'packet_id':packet['packet_id'], 'reason':'route_budget',
                    'stage_labels':packet['analyses'][row['chunk_id']]['stage_labels'],
                    'field_labels':packet['analyses'][row['chunk_id']]['field_labels']})
    originals = {s.get('chunk_id'):s for s in seeds}
    hits_by_id = {h.chunk_id:h.to_dict() for h in _make_hits(connection, chosen, [], [], [])}
    output = EvidenceHandoff.bind_stable_ids(
        [{**hits_by_id[cid], **originals.get(cid, {}), **metadata[cid]}
         for cid in chosen if cid in hits_by_id]
    )
    report = {'policy':'route_packets_v2', 'applied':True, 'added':sum(x['chunk_id'] not in seed_ids for x in output),
        'scanned_chunks':len(rows), 'candidate_contexts':len(contexts),
        'unexpanded_contexts':list(groups)[max_contexts:], 'max_routes':max_routes,
        'max_chunks':max_total, 'max_characters':max_chars,
        'ranking_method':'cross_encoder_on_stage_summary + retrieval_rank + stage_coverage; NOT correctness/confidence',
        'selection_policy':'protect target recipe operation groups; reserve route anchors; fill by uncovered protocol fields/stages; no equal-paper quota',
        'boundary_policy':'paper packet != sample identity; MAIN/SI remain separate source chunks; explicit multi-branch spans remain separate and unresolved scope is not inherited',
        'covered_protocol_fields':sorted(covered_fields), 'covered_protocol_stages':sorted(covered_stages),
        'candidate_elimination_log':elimination,
        'routes':[{k:v for k,v in p.items() if k not in {'rows','analyses','summary'}} for p in packets]}
    return output, report


def check_route_boundaries(answer, evidence):
    plan = (answer.get('structured_response') or {}).get('synthesis_plan') or {}
    doi_by_id = {'E'+str(i):str(e.get('doi') or '').lower() for i,e in enumerate(evidence,1)}
    evidence_by_id = {'E'+str(i):e for i,e in enumerate(evidence,1)}
    baseline = str((plan.get('selected_baseline') or {}).get('doi') or '').lower()
    violations = []
    for name in ('stepwise_sop','reagents_and_stock_solutions','purification_and_storage'):
        for i,row in enumerate(plan.get(name) or []):
            if not isinstance(row,dict): continue
            dois = {doi_by_id[eid] for eid in row.get('evidence_ids') or [] if doi_by_id.get(eid)}
            if len(dois) > 1 or (baseline and dois and dois != {baseline}):
                violations.append({'section':name,'index':i,'dois':sorted(dois),'baseline_doi':baseline,
                    'reason':'原样基线步骤引用了不同论文；必须分别列路线或单列待验证适配'})
            multi_branch_ids = [eid for eid in row.get('evidence_ids') or []
                                if (evidence_by_id.get(eid) or {}).get('branch_assignment') == 'multi_branch_source']
            declared_branch = str(row.get('sample_branch') or row.get('branch_assignment') or '').strip()
            if multi_branch_ids and not declared_branch:
                violations.append({'section':name,'index':i,'evidence_ids':multi_branch_ids,
                    'reason':'引用段同时包含多个样品分支，但该步骤未声明适用分支；不得把同段不同样品参数合并'})
    return {'passed':not violations,'violations':violations,
        'limitation':'已检查显式多分支证据；未显式标注的同 DOI 实验边界仍须逐段核对上下文'}
