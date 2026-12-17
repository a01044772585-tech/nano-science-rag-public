"""Version the source tables, not SQLite's physical layout or display caches."""
import hashlib
import json

SOURCE_TABLES = ('record', 'nk_quantity', 'nk_claim', 'nk_identity', 'nk_concept',
                 'nk_relation_event', 'nk_relation_mapping', 'nk_evidence_link',
                 'nk_evidence_ref', 'nk_graph_meta')


def source_manifest(con):
    result = {}
    for table in SOURCE_TABLES:
        cursor = con.execute(f'SELECT * FROM "{table}"')
        columns = [item[0] for item in cursor.description]
        # Sort row digests rather than depending on physical row order.
        rows = sorted(hashlib.sha256(json.dumps(list(row), ensure_ascii=True,
                      separators=(',', ':')).encode()).hexdigest() for row in cursor)
        payload = json.dumps([columns, rows], separators=(',', ':')).encode()
        result[table] = {'rows': len(rows), 'sha256': hashlib.sha256(payload).hexdigest()}
    return result
