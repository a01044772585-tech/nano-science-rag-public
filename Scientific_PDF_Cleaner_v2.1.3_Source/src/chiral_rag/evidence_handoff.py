"""Bind Evidence decisions to the exact ordered evidence sent to Answer."""
import hashlib
import json


class EvidenceHandoff:
    def __init__(self):
        self.signature = None
        self.audit = {}
        self.events = []

    @staticmethod
    def stable_id(row):
        """Return an order-independent ID for one source span.

        Display labels such as E1 are intentionally excluded: reordering the
        final context must not change the durable source identity.
        """
        text = str(row.get('text_clean') or row.get('text') or '')
        text_hash = str(row.get('source_text_hash') or row.get('content_hash') or '')
        if not text_hash:
            text_hash = hashlib.sha256(text.encode('utf-8')).hexdigest()
        payload = {
            'document_id': str(row.get('document_id') or ''),
            'chunk_id': str(row.get('chunk_id') or ''),
            'span': row.get('span'),
            'text_hash': text_hash,
            'branch_assignment': row.get('branch_assignment'),
        }
        return 'ER_' + hashlib.sha256(json.dumps(
            payload, sort_keys=True, ensure_ascii=False, default=str,
        ).encode('utf-8')).hexdigest()[:20]

    @classmethod
    def bind_stable_ids(cls, evidence):
        bound = []
        for row in evidence:
            item = dict(row)
            item['evidence_ref_id'] = item.get('evidence_ref_id') or cls.stable_id(item)
            bound.append(item)
        return bound

    @staticmethod
    def fingerprint(evidence):
        source = [{key: row.get(key) for key in ('chunk_id', 'text_clean', 'text', 'doi',
                   'context_id', 'document_role', 'section_path', 'evidence_role',
                   'retrieval_lanes', 'route_packet_id', 'source_branch_hint',
                   'branch_assignment', 'source_branch_labels', 'source_branch_segments',
                   'critical_evidence_group_id', 'source_text_hash', 'content_hash',
                   'packet_budget_omitted')} for row in evidence]
        return hashlib.sha256(json.dumps(source, sort_keys=True, ensure_ascii=False,
                                        default=str).encode('utf-8')).hexdigest()

    def record(self, evidence, audit):
        self.signature = self.fingerprint(evidence)
        self.audit = dict(audit)
        self.audit['evidence_ref_ids'] = [self.stable_id(row) for row in evidence]
        self.events.append({'role': 'Evidence', 'evidence_sha256': self.signature,
                            'evidence_sufficient': bool(audit.get('evidence_sufficient'))})
        return audit

    def before_answer(self, evidence, audit_fn):
        if self.signature != self.fingerprint(evidence):
            self.record(evidence, audit_fn())
        self.events.append({'role': 'Answer', 'evidence_sha256': self.signature})
        return dict(self.audit)
