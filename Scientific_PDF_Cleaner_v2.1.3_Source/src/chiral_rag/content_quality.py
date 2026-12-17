"""Review answer units, not retrieval hits. Arithmetic is recomputed without eval."""
import ast
import json
import math
import re

QUANTITATIVE = re.compile(r'\d\s*(?:mM|μM|µM|nm|m[lL]|μ[lL]|µ[lL]|°|%|rpm|mol|mg|min|h\b)|g[- ]?factor|[=×÷]', re.I)


CONTENT_PROMPT = '''
附加任务：评价生成内容本身，不得只看 claims 或引用格式。输入 answer_units 是程序枚举的答案段落和方案记录，requirements 是需求清单。
对每个需求和每个单元逐项返回，不能遗漏、合并编号或只列错误项。需求完成必须是用户请求的实质回答，只有“缺失/无法回答”不算完成。
同篇不同样品、对照组、实验阶段也可能发生条件杂糅；明确标记为跨文献待验证适配不等于杂糅。配方、化学式、公式定义、单位、正负号、数值计算均须审查。
输出 content_review 对象：
{"requirements":[{"id":"Q1","status":"answered|partial|missing|uncertain","unit_ids":["A1"],"reason":"依据"}],
"units":[{"id":"A1","relevance":"on_topic|off_topic|uncertain","mixing":"clean|mixed|uncertain|not_applicable","formula":"correct|incorrect|uncertain|not_applicable","evidence_ids":["E1"],"reason":"简短可审计理由；错误须指出具体条件/公式和样品"}],
"arithmetic":[{"unit_id":"A1","expression":"0.25*10/10","reported":"0.25","answer_quote":"答案中连续原文片段"}]}
arithmetic 仅列答案确实给出的数值推导；expression 只能是已经代入数值的加减乘除和括号，必须先统一单位；不能新建答案中不存在的推导。没有算式返回空列表。
仅有设备型号/步骤序号不是公式；不含公式、化学式、单位或数值关系的单元 formula=not_applicable。没有反应条件的单元 mixing=not_applicable。不确定必须如实报告，不能默认 clean/correct。缺失引用的事实不能凭记忆确认。
终审必须与逐项结果一致；发现 mixed 或 incorrect 不得仍判 correct。不要输出成功概率，模型评分不是实验统计。
mixed 的严格定义：把本来属于不同样品/阶段/文献且不兼容的条件，写成同一条原样配方。仅缺参数、规格依据不充分不等于 mixed，应判 uncertain。已经明确标为“待验证适配”“假设”“最小验证实验”的跨体系建议不是 mixed。
凡 mixing=mixed，须另给 mixing_conflict：{"left_condition":"该单元中的连续原文条件片段","right_condition":"同单元另一连续原文条件片段","left_evidence":"E1","right_evidence":"E2","left_sample":"样品/阶段标识","right_sample":"另一标识","presented_as":"same_original_route|separate_routes|hypothesis"}。不能举出这两组条件则改为 uncertain。
formula=not_applicable 仅用于不涉及化学式、定量参数、单位或公式的单元。温度、浓度、储备液/终浓度、用量、时间、g-factor 都需要检查；符号公式属于 formula 审查，不能伪造数值放进 arithmetic。没有实际代入计算时 arithmetic=[]。
输入单元的 requires_quantitative_review=true 时，formula 字段必须为 correct/incorrect/uncertain，禁止 not_applicable。此字段同时涵盖参数数值、单位、范围及样品归属，不能理解为只查等号公式。必须返回证据ID和简短理由，不能仅说不适用。
'''


def answer_inventory(question, generated):
    structured = generated.get('structured_response') or {}
    units = []
    for paragraph in re.split(r'\n\s*\n', generated.get('text') or structured.get('answer') or ''):
        if paragraph.strip():
            units.append({'id': f'A{len(units)+1}', 'path': 'answer', 'text': paragraph.strip()})
    for key, value in (structured.get('synthesis_plan') or {}).items():
        for i, row in enumerate(value if isinstance(value, list) else [value]):
            if row:
                units.append({'id': f'A{len(units)+1}', 'path': f'synthesis_plan.{key}[{i}]',
                              'text': json.dumps(row, ensure_ascii=False)})
    requirements = generated.get('review_requirements') or [{'id': 'Q1', 'question': question}]
    for unit in units:
        unit['requires_quantitative_review'] = bool(QUANTITATIVE.search(unit['text']))
    return {'answer_units': units, 'requirements': requirements}


def arithmetic_value(expression):
    if not isinstance(expression, str) or len(expression) > 200:
        raise ValueError('算式过长或缺失')
    tree = ast.parse(expression, mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 60:
        raise ValueError('算式过复杂')
    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            result = float(node.value)
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            result = visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        elif isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            a, b = visit(node.left), visit(node.right)
            if isinstance(node.op, ast.Add): result = a + b
            elif isinstance(node.op, ast.Sub): result = a - b
            elif isinstance(node.op, ast.Mult): result = a * b
            else: result = a / b
        else:
            raise ValueError('仅支持数值加减乘除与括号，不执行代码')
        if not math.isfinite(result) or abs(result) > 1e100:
            raise ValueError('数值超范围')
        return result
    return visit(tree.body)


def normalize_content_review(parsed, inventory, evidence_count, evidence=None):
    raw = parsed if isinstance(parsed, dict) else {}
    refs = {f'E{i+1}' for i in range(evidence_count)}
    normalized = {'schema_version': 'answer-content-v1', **inventory}
    for key, originals, fields in (
        ('requirements', inventory['requirements'], {'status': {'answered','partial','missing','uncertain'}}),
        ('units', inventory['answer_units'], {'relevance': {'on_topic','off_topic','uncertain'},
          'mixing': {'clean','mixed','uncertain','not_applicable'},
          'formula': {'correct','incorrect','uncertain','not_applicable'}})):
        index = {}
        for row in raw.get(key) or []:
            if isinstance(row, dict): index.setdefault(str(row.get('id')), []).append(row)
        result = []
        for original in originals:
            hits = index.get(str(original.get('id')), [])
            item = dict(hits[0]) if len(hits) == 1 else {}
            entry = {**original, 'reviewed': bool(item) and all(item.get(f) in allowed for f, allowed in fields.items()),
                     'reason': str(item.get('reason') or '未返回唯一逐项判定')}
            for field, allowed in fields.items():
                entry[field] = item.get(field) if item.get(field) in allowed else 'uncertain'
            entry['evidence_ids'] = [r for r in item.get('evidence_ids') or [] if r in refs]
            if key == 'units':
                entry['raw_judgment'] = {f: item.get(f) for f in fields}
                if entry['formula'] == 'incorrect' and evidence is not None:
                    witness = item.get('formula_conflict') or {}
                    witness = witness if isinstance(witness, dict) else {}
                    eid = witness.get('evidence_id') if isinstance(witness, dict) else None
                    source = evidence[int(eid[1:])-1] if eid in refs else {}
                    source_text = source.get('text_clean') or source.get('text') or ''
                    aq, sq = str(witness.get('answer_quote') or ''), str(witness.get('source_quote') or '')
                    entry['formula_conflict'] = witness
                    anchored = aq and sq and aq in original['text'] and sq in source_text
                    if not anchored or (witness.get('error_kind') == 'numeric' and witness.get('answer_value') == witness.get('source_value')):
                        entry['formula'] = 'uncertain'
                        entry['formula_validation_note'] = '错误判定缺少可定位对照，或所声称的两个数值相同；保留待核验，不计已确认错误。'
                conflict = item.get('mixing_conflict') or {}
                entry['mixing_conflict'] = conflict
                if entry['mixing'] == 'mixed':
                    witnessed = isinstance(conflict, dict) and all((
                        conflict.get('presented_as') == 'same_original_route',
                        bool(conflict.get('left_condition')), bool(conflict.get('right_condition')),
                        str(conflict.get('left_condition')) in original['text'],
                        str(conflict.get('right_condition')) in original['text'],
                        conflict.get('left_condition') != conflict.get('right_condition'),
                        conflict.get('left_evidence') in refs, conflict.get('right_evidence') in refs,
                        bool(conflict.get('left_sample')), bool(conflict.get('right_sample')),
                        conflict.get('left_sample') != conflict.get('right_sample')))
                    if not witnessed:
                        entry['mixing'] = 'uncertain'
                        entry['validation_note'] = '杂糅标签缺少两组可定位条件及来源，或属于明确适配；不计已确认混用。'
                if entry['formula'] == 'not_applicable' and QUANTITATIVE.search(original['text']):
                    entry['formula'] = 'uncertain'
                    entry['formula_validation_note'] = '程序检测到定量内容，不能直接以不适用跳过；等待具体核对。'
            if key == 'units' and not entry['evidence_ids']:
                for field, good in [('mixing', 'clean'), ('formula', 'correct')]:
                    if entry[field] == good: entry[field] = 'uncertain'
            entry['unit_ids'] = [u for u in item.get('unit_ids') or []
                                 if u in {x['id'] for x in inventory['answer_units']}]
            if key == 'requirements' and entry['status'] == 'answered' and not entry['unit_ids']:
                entry['status'] = 'uncertain'
            if key == 'requirements':
                entry['raw_status'] = item.get('status')
            result.append(entry)
        normalized[key] = result
    calculations = []
    unit_map = {u['id']: u['text'] for u in inventory['answer_units']}
    for calc in raw.get('arithmetic') or []:
        if not isinstance(calc, dict): continue
        row = dict(calc)
        expression = calc.get('expression')
        if isinstance(expression, str) and re.search(r'[A-DF-Za-df-z_\[\]]', expression):
            row.update(status='symbolic_not_numeric', reason='含变量的符号公式归属公式审查，不算数值复算失败')
            calculations.append(row)
            continue
        try:
            quote = str(calc.get('answer_quote') or '')
            if not quote or quote not in unit_map.get(calc.get('unit_id'), ''):
                raise ValueError('无法在答案单元定位原文')
            computed = arithmetic_value(calc.get('expression'))
            reported = float(calc.get('reported'))
            if not math.isfinite(reported): raise ValueError('结果非有限数')
            error = abs(computed-reported) / max(abs(computed), abs(reported), 1e-12)
            row.update(computed=computed, relative_error=error, status='correct' if error <= .001 else 'incorrect')
        except (ValueError, TypeError, SyntaxError, ZeroDivisionError, OverflowError) as e:
            row.update(status='uncertain', reason=str(e))
        calculations.append(row)
    normalized['arithmetic'] = calculations
    normalized['hard_errors'] = [u['id'] for u in normalized['units'] if u['mixing']=='mixed' or u['formula']=='incorrect']
    normalized['hard_errors'] += [c.get('unit_id') for c in calculations if c['status']=='incorrect']
    normalized['complete'] = bool(normalized['units']) and all(u['reviewed'] for u in normalized['units'])
    return normalized


def success_estimate(successes, trials):
    """Wilson 95% interval for manually entered comparable independent trials."""
    if type(trials) is not int or type(successes) is not int or not 0 <= successes <= trials or not 1 <= trials <= 10000000:
        raise ValueError('必须为整数且满足 0 ≤ 成功次数 ≤ 总次数，1 ≤ 总次数 ≤ 10000000')
    p, z = successes/trials, 1.959963984540054
    center = (p+z*z/(2*trials))/(1+z*z/trials)
    half = z*math.sqrt(p*(1-p)/trials+z*z/(4*trials*trials))/(1+z*z/trials)
    return {'successes':successes,'trials':trials,'estimate':p,'lower':max(0.,center-half),'upper':min(1.,center+half),
            'method':'Wilson 95%', 'source':'用户录入，未由系统核实；不是模型给当前新方案的预测',
            'limitation':'只适用于预先定义成功标准、条件可比且独立的完整试验记录；不外推到改配方或新实验室。'}
