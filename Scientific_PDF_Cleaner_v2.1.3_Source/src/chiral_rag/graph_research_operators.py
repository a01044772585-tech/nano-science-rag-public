"""Conservative structural selectors for research graph candidates.

Pairing generates comparison tasks, never a new literature fact. Unknown
predicate semantics remain unknown; shared names alone do not prove analogy.
"""
from collections import defaultdict
import re


_MECHANISM_PREDICATE = re.compile(
    r'cause|drive|direct|regulat|control|promot|inhibit|enhanc|suppress|affect|'
    r'encode|mechanis|respond|associat|depend|导致|驱动|调控|控制|促进|抑制|增强|影响|机制|响应|相关',
    re.I,
)
_POSITIVE = re.compile(r'increas|enhanc|promot|improv|higher|upregulat|提高|增加|促进|增强|改善|更高', re.I)
_NEGATIVE = re.compile(r'decreas|reduc|inhibit|suppress|lower|downregulat|降低|减少|抑制|减弱|更低', re.I)


def _record_for_ref(records, doi, reference):
    reference = str(reference or '')
    if not reference:
        return None
    if reference in records:
        return records[reference]
    for kind in ('measurements', 'entities', 'samples', 'conditions'):
        candidate = records.get(f'{doi}::{kind}::{reference}')
        if candidate:
            return candidate
    return None


def _outcome_keys(record, records, members):
    """Return comparable outcome identities, never an inferred trend."""
    raw = record.get('data') or {}
    obj = raw.get('object')
    if not isinstance(obj, dict):
        return set()
    output = set()
    for key in ('property', 'quantity', 'name', 'readout', 'target', 'property_ref'):
        value = obj.get(key)
        if isinstance(value, (str, int, float)) and str(value).strip():
            output.add(f'{key}:{str(value).strip().casefold()}')
    references = []
    for key in ('measurement_ref', 'property_ref', 'entity_ref'):
        if obj.get(key):
            references.append(obj[key])
    for key in ('measurement_refs', 'entity_refs'):
        values = obj.get(key) or []
        references.extend(values if isinstance(values, list) else [values])
    for reference in references:
        resolved = _record_for_ref(records, record.get('doi'), reference)
        if not resolved:
            continue
        data = resolved.get('data') or {}
        if resolved.get('kind') == 'measurements' and data.get('property'):
            unit = data.get('normalized_unit') or data.get('raw_unit') or ''
            output.add(f"measurement:{str(data['property']).casefold()}|unit:{str(unit).casefold()}")
        else:
            canonical = members.get(resolved.get('id')) or resolved.get('id')
            if canonical:
                output.add(f'reference:{canonical}')
    return output


def _polarity(record):
    raw = record.get('data') or {}
    obj = raw.get('object') if isinstance(raw.get('object'), dict) else {}
    trend_text = ' '.join(str(value) for key, value in obj.items()
                          if key in {'trend', 'effect', 'result', 'outcome', 'observation', 'comparison'})
    text = f"{raw.get('predicate') or ''} {trend_text}"
    positive, negative = bool(_POSITIVE.search(text)), bool(_NEGATIVE.search(text))
    return 1 if positive and not negative else -1 if negative and not positive else 0


def select_operator_candidates(candidates, records, members, operator):
    if not operator:
        return candidates, {}
    selected = set()
    comparisons = defaultdict(list)
    by_entity = defaultdict(list)
    by_predicate = defaultdict(list)
    by_subject = defaultdict(list)
    for item in candidates:
        _, link, _, entity, path, rid = item
        record = records[rid]
        raw = record.get('data') or {}
        by_entity[entity].append(item)
        if operator == 'target_backchain':
            # Follow an incoming link from a target to a source claim. Generic
            # membership/experiment paths cannot stand in for reverse science.
            final = path[-1] if path else {}
            if (record.get('kind') == 'claims' and final.get('to_record') == rid
                    and final.get('direction') == 'in'
                    and '.object' in str(final.get('field_path') or '')):
                selected.add(link['link_id'])
        if record.get('kind') != 'claims':
            continue
        norm = record.get('normalized_claim') or {}
        predicate = str(norm.get('predicate_canonical') or raw.get('predicate') or '').casefold()
        subject = str(raw.get('subject_ref') or '')
        subject_record = f"{record.get('doi')}::entities::{subject}"
        canonical_subject = members.get(subject_record)
        if predicate and canonical_subject:
            by_predicate[predicate].append((item, canonical_subject))
            by_subject[canonical_subject].append((item, predicate))

    def pair(left, right, reason):
        for a, b in ((left, right), (right, left)):
            selected.add(a[1]['link_id'])
            comparisons[a[1]['link_id']].append({
                'record_id': b[5], 'link_id': b[1]['link_id'],
                'doi': records[b[5]].get('doi'), 'reason': reason,
                'status': 'candidate_requires_source_and_condition_check',
            })

    if operator == 'cross_paper_bridge':
        for items in by_entity.values():
            for i, a in enumerate(items):
                for b in items[i + 1:]:
                    if records[a[5]].get('doi') != records[b[5]].get('doi'):
                        pair(a, b, 'shared_canonical_concept_across_papers')
    elif operator == 'mechanism_analogy':
        for items in by_predicate.values():
            for i, (a, subject_a) in enumerate(items):
                for b, subject_b in items[i + 1:]:
                    predicate = str((records[a[5]].get('data') or {}).get('predicate') or '')
                    outcomes_a = _outcome_keys(records[a[5]], records, members)
                    outcomes_b = _outcome_keys(records[b[5]], records, members)
                    compatible_outcome = not outcomes_a or not outcomes_b or bool(outcomes_a & outcomes_b)
                    if (_MECHANISM_PREDICATE.search(predicate) and compatible_outcome
                            and subject_a != subject_b
                            and records[a[5]].get('doi') != records[b[5]].get('doi')):
                        pair(a, b, 'same_reported_predicate_different_subjects')
    elif operator == 'conflict_comparison':
        for items in by_subject.values():
            for i, (a, pa) in enumerate(items):
                for b, pb in items[i + 1:]:
                    outcomes_a = _outcome_keys(records[a[5]], records, members)
                    outcomes_b = _outcome_keys(records[b[5]], records, members)
                    if (_polarity(records[a[5]]) * _polarity(records[b[5]]) == -1
                            and outcomes_a & outcomes_b and a[5] != b[5]):
                        pair(a, b, 'opposite_reported_trends_same_subject_and_outcome')
    chosen = [row for row in candidates if row[1]['link_id'] in selected]
    # Keep comparison sides adjacent so a bounded evidence budget does not
    # silently retain only one half of the proposed bridge/comparison.
    chosen.sort(key=lambda row: (
        min([row[1]['link_id']] + [item['link_id'] for item in comparisons.get(row[1]['link_id'], [])]),
        row[1]['link_id'],
    ))
    return chosen, dict(comparisons)
