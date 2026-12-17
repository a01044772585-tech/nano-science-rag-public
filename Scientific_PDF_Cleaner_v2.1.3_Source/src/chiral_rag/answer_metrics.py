"""Versioned arithmetic over saved evidence/reviewer observations, not self-scoring."""
from .synthesis_design import design_completeness

VERSION = 'synthesis-observations-v2'


def build_answer_metrics(record):
    answer = record.get('answer') or {}
    evidence = record.get('evidence') or []
    structured = answer.get('structured_response') or {}
    rows = []

    def ratio(key, label, numerator, denominator, formula, origin, details, note):
        available = denominator is not None and denominator > 0 and numerator is not None
        rows.append(dict(id=key, label=label, numerator=numerator, denominator=denominator,
            value=round(numerator / denominator, 6) if available else None,
            formula=formula, origin=origin, details=details, note=note,
            status='measured' if available else 'unmeasured'))

    content = (answer.get('correctness_review') or {}).get('content_review') or {}
    units = content.get('units') or []
    requirements = content.get('requirements') or []
    ratio('answer_relevance', '答案内容相关率', sum(u.get('relevance')=='on_topic' for u in units) if content else None,
          len(units) or None, '直接回应问题或必要解释的内容单元数 / 答案内容单元总数',
          '独立 Verifier 分类 + 程序固定分母', units,
          '按段落和方案记录等权计数，不按篇幅加权；同一意思可能同时出现在段落和结构化方案中；不是向量相似度。')
    ratio('answer_completion', '用户需求实际回答率', sum(r.get('status')=='answered' for r in requirements) if content else None,
          len(requirements) or None, '实质完成的用户需求数 / 输入 Verifier 的需求总数',
          '独立 Verifier 逐需求核对', requirements,
          '只说缺失或无法回答不算完成；部分完成不计分子。需求来自 Planner，拆解本身仍可能遗漏用户意图。')
    ratio('content_review_coverage', '全文内容单元核验覆盖率', sum(bool(u.get('reviewed')) for u in units) if content else None,
          len(units) or None, '得到唯一逐项评审的内容单元数 / 程序枚举的内容单元总数',
          '程序计数', units, '漏审不能算作内容正确；内容单元包括最终候选答案段落及结构化方案。')
    for key, label, field, bad in [('mixing_rate','反应条件杂糅检出率','mixing','mixed'),
                                    ('formula_error','公式/化学式/单位错误检出率','formula','incorrect')]:
        applicable = [u for u in units if u.get(field) != 'not_applicable']
        ratio(key, label, sum(u.get(field)==bad for u in applicable) if content else None,
              len(applicable) or None, '检出错误的内容单元数 / 适用或尚未判明适用性的单元数',
              '独立 Verifier 核对原文、样品和阶段', applicable,
              '越低越好；未知计入分母，0%不是无错误保证。明确标记的待验证适配不自动算杂糅。')
        ratio(key+'_unknown', label.replace('检出率','待核对率'), sum(u.get(field)=='uncertain' for u in applicable) if content else None,
              len(applicable) or None, '未知或漏审单元数 / 适用或尚未判明适用性的单元数',
              '程序计数', applicable, '必须与错误检出率一起看，防止把未检查当成零错误。')
    calculations = content.get('arithmetic') or []
    numeric = [c for c in calculations if c.get('status') != 'symbolic_not_numeric']
    ratio('arithmetic', '已抽取数值算式复算通过率', sum(c.get('status')=='correct' for c in numeric) if content else None,
          len(numeric) or None, '复算相对误差 ≤ 0.1% 的算式数 / 抽取的数值算式总数',
          '程序安全算术解释器', calculations,
          '误差=|复算值−答案值|/max(|复算值|,|答案值|,10^-12)。含变量公式不计此分母。限数值加减乘除，统一单位及算式抽取由 Verifier 完成；不保证公式定义/物理模型正确。')

    # The denominator is the plan, never just the subset the auditor returned.
    questions = {str(q['id']): q for q in (record.get('planner') or {}).get('subquestions', [])
                 if isinstance(q, dict) and q.get('id')}
    audit = (answer.get('role_handoff') or {}).get('final_evidence_audit')
    coverage = []
    if audit is not None:
        observed = {}
        for item in audit.get('covered_subquestions') or []:
            if isinstance(item, dict):
                observed.setdefault(str(item.get('id')), []).append(item)
        for qid, q in questions.items():
            matching = observed.get(qid, [])
            item = matching[0] if len(matching) == 1 else {}
            refs = item.get('evidence_ids') or []
            valid = bool(refs) and all(x in {f'E{i+1}' for i in range(len(evidence))} for x in refs)
            coverage.append(dict(id=qid, question=q.get('question'),
                status=item.get('status', 'not_reviewed'), evidence_ids=refs,
                counted=item.get('status') == 'covered' and valid))
    ratio('coverage', '子问题证据覆盖率', sum(x['counted'] for x in coverage) if audit is not None else None,
          len(questions) or None, '完整覆盖且引用有效的子问题数 / Planner 子问题总数',
          'Evidence LLM 分类 + 程序计数', coverage,
          '部分覆盖不计入分子；衡量当前证据，不等于最终回答完成度。缺少最终审计时不推断。')

    claims = answer.get('evaluated_claims')
    if claims is None:
        claims = structured.get('claims') or []
    review = answer.get('post_verification') or {}
    if answer.get('removed_claim_count') and 'evaluated_claims' not in answer:
        # Old sanitized answers have different indices from the reviewed draft.
        claims, review = [], {}
    by_index = {}
    for item in review.get('claims') or []:
        if isinstance(item, dict) and isinstance(item.get('claim_index'), int):
            by_index.setdefault(item['claim_index'], []).append(item)
    details = []
    for i, claim in enumerate(claims):
        matches = by_index.get(i, [])
        r = matches[0] if len(matches) == 1 else {}
        verdict = r.get('verdict', 'not_reviewed')
        if r.get('reason') == '核验器未返回该 claim':
            verdict = 'not_reviewed'
        details.append(dict(index=i, statement=claim.get('statement'),
            evidence_ids=claim.get('evidence_ids') or [], verdict=verdict,
            reason=r.get('reason', '未返回唯一核验结果')))
    reviewed = sum(x['verdict'] in ('supported', 'unsupported', 'conflicting') for x in details)
    ratio('review_coverage', '声明核验覆盖率', reviewed if review else None, len(claims) or None,
          '获得逐条判定的声明数 / 送审声明总数', '程序计数', details,
          '范围仅为结构化声明，不能保证覆盖答案全文的所有断言。')
    ratio('support', '声明有据支持率', sum(x['verdict'] == 'supported' for x in details) if review else None,
          len(claims) or None, 'Verifier 判 supported 的声明数 / 送审声明总数',
          'Verifier LLM 分类 + 程序计数', details,
          '这是自动核验支持率，不是人工金标准准确率；漏审仍计入分母。可能包含后续被删除的候选声明。')
    ratio('conflict', '声明冲突率', sum(x['verdict'] == 'conflicting' for x in details) if review else None,
          len(claims) or None, 'Verifier 判 conflicting 的声明数 / 送审声明总数',
          'Verifier LLM 分类 + 程序计数', details, '越低越好；0%不能排除未被核验器识别的冲突。')
    ratio('unsupported', '声明未获支持率', sum(x['verdict'] == 'unsupported' for x in details) if review else None,
          len(claims) or None, 'Verifier 判 unsupported 的声明数 / 送审声明总数',
          'Verifier LLM 分类 + 程序计数', details, '未获支持不等于事实必然错误；漏审项单独由核验覆盖率暴露。')

    reports = answer.get('route_packet_reports') or []
    packets = reports[-1] if reports else {}
    routes = packets.get('routes') or []
    ratio('packet_retention', '候选文献包入模率', sum(bool(r.get('selected')) for r in routes) if packets else None,
          len(routes) or None, '入选文献包数 / 已重排候选文献包数', '检索日志直接计数',
          [{k: r.get(k) for k in ('packet_id', 'doi', 'selected', 'semantic_score', 'retained_chunk_ids', 'omitted_chunk_ids')} for r in routes],
          '不是相关文献召回率，不是越高越好；用于暴露预算截断。')
    plan = structured.get('synthesis_plan') or {}
    checks = design_completeness(plan)['checks'] if plan else {}
    ratio('structure', '合成设计结构满足率', sum(checks.values()) if plan else None, len(checks) or None,
          '满足结构规则的项目数 / 固定结构检查项目数', '程序结构检查', checks,
          '仅说明字段与引用结构是否满足规则，不证明内容正确；非设计任务不宜据此打低分。')
    ratio('gold_recall', '库内关键证据召回率（金标）', None, None,
          '取回的金标关键证据数 / 人工标注的库内关键证据总数', '需人工金标', [],
          '尚无本题金标；不能用候选数量冒充真实召回率。')
    ratio('condition_accuracy', '关键反应条件准确率（金标）', None, None,
          '人工核对正确的关键条件数 / 人工核对的关键条件总数', '需人工逐条件核对', [],
          '现有逐声明核验不等于逐条件金标，暂不生成虚假百分比。')
    return dict(schema_version=VERSION, record_id=record.get('id'), runtime_version=(record.get('runtime') or {}).get('version'),
        metrics=rows, total_score=None, total_score_note='不把结构齐全、预算入模率和模型判定混成伪准确率。',
        observations=dict(evidence_chunks=len(evidence),
            elapsed_seconds=((answer.get('performance') or {}).get('total_ms') / 1000)
                if isinstance((answer.get('performance') or {}).get('total_ms'), (int, float)) else None,
            usage=answer.get('total_usage') or {}, estimated_cost_usd=answer.get('total_estimated_cost_usd'),
            output_status=answer.get('output_status'), verifier_verdict=(answer.get('correctness_review') or {}).get('verdict')))
