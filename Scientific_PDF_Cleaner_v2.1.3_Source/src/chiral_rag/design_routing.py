"""Shared task contract and document-diverse candidates; no scientific value guessing."""
import re

PLANNER_CONTRACT = '''
额外输出 task_type（synthesis_design/synthesis_conditions/其他原题型）和 design_contract 对象：
{"objectives":[],"explicit_constraints":[],"assumptions":[],"ambiguities":[],"discovery_queries":[]}。
凡用户给出目标材料/尺度并要求性能尽可能优及路线，即为 synthesis_design；不要求字面出现“设计”。
explicit_constraints 只保留用户明确要求；没有说精确不得升级为精确，没有说长度/直径、单颗粒/组装或波段则放入ambiguities。任何暂定解释放入assumptions，不得伪称用户要求。
discovery_queries 给2条英文库内检索式：一条找其他满足材料/形貌的路线，一条找可迁移的控制机制/尺寸调节依据；不得包含DOI或site:，不得两条都绑死精确目标数值。已有initial_queries用于直接匹配。
'''

DESIGN_POLICY = '''
共享任务约束优先：用户原话是唯一需求来源；审计缺口不允许把近似目标改成精确匹配，也不能把假设的尺寸维度或组装状态变成硬约束。
目标设计不是现成配方查找。未找到直接匹配时，分别呈现：文献原样候选及差距；以文献控制机制为依据的适配假设；需要确认的条件与最小验证实验。不得编造适配后的具体配方或保证成功。
仅当当前证据足够时才称原样SOP完整；有用的设计草稿可以保留未解决缺口。已标注待验证的迁移不是原样配方杂糅。不把“当前检索未找到”升级为“库内不存在”。
比较g等指标时区分定义、测量状态、波段、实验/模拟、单颗粒/组装。没有可比条件不得只按最大数字选择。
'''


def task_contract(question, plan):
    extra = plan.get('design_contract') if isinstance(plan.get('design_contract'), dict) else {}
    return {'original_question':question,'task_type':plan.get('task_type'), **{
        key: extra.get(key) if isinstance(extra.get(key),list) else []
        for key in ('objectives','explicit_constraints','assumptions','ambiguities')},
        'policy':DESIGN_POLICY}


def document_seeds(report, max_documents=20, per_document=2):
    original = report.get('candidate_seeds') or report.get('results') or []
    audited = (report.get('retrieval_trace') or {}).get('candidate_audit') or []
    if not audited:
        # An accumulated pool already passed document diversity per retrieval.
        # Do not repeatedly truncate to the first hop's twenty documents.
        max_documents = max(max_documents, 48)
    ranked = sorted([r for r in audited if r.get('rerank_rank') is not None], key=lambda r:r['rerank_rank'])
    pool = ranked + list(original)
    groups = {}
    seen = set()
    for row in pool:
        cid, ctx = row.get('chunk_id'), row.get('context_id')
        if not cid or not ctx or cid in seen: continue
        if ctx not in groups and len(groups) >= max_documents: continue
        group = groups.setdefault(ctx, [])
        if len(group) < per_document:
            group.append(dict(row)); seen.add(cid)
    return [r for g in groups.values() for r in g] or list(original)


def discovery_queries(plan):
    values = (plan.get('design_contract') or {}).get('discovery_queries') or []
    cleaned = []
    for value in values:
        query = re.sub(r'site:\S+|10\.\d{4,9}/\S+', ' ', str(value), flags=re.I)
        query = ' '.join(query.split())
        if query and query not in cleaned: cleaned.append(query)
    return cleaned[:2]
