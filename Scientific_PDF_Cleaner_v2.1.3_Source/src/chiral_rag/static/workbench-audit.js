// Display recorded observations; never infer scientific correctness from completion.
(function () {
  function readableText(value) {
    let s=String(value ?? '');
    const internal='(?:HYP_[a-f0-9]+|RP_[a-f0-9]+)';
    s=s.replace(new RegExp('[（(]\\s*'+internal+'(?:\\s*(?:或|和|、|，|,|/)\\s*'+internal+')*\\s*[）)]','gi'),'');
    s=s.replace(/转入\s*HYP_[a-f0-9]+(?:\s*路线)?/gi,'转入备选路线')
      .replace(/对应\s*HYP_[a-f0-9]+/gi,'对应本方案')
      .replace(/HYP_[a-f0-9]+/gi,'候选方案')
      .replace(/RP_[a-f0-9]+/gi,'')
      .replace(/[（(]\s*[）)]/g,'')
      .replace(/[ \t]+([，。；：])/g,'$1')
      .replace(/[ \t]{2,}/g,' ');
    return s.trim();
  }
  // Reading presentation hides internal route keys; raw JSON remains available for audit.
  function prose(text, options={}) {
    // Escape first. Only presentation syntax is interpreted; scientific punctuation is untouched.
    const inline = value => {
      const tokens = [];
      const keep = html => '\uE000'+(tokens.push(html)-1)+'\uE001';
      let s = readableText(value)
        .replace(/\$\$[\s\S]*?\$\$|\$[^$\n]+\$|\\\([\s\S]*?\\\)|\\\[[\s\S]*?\\\]|`[^`]+`/g, x => keep(x.startsWith('`') ? '<code>'+esc(x.slice(1,-1))+'</code>' : esc(x)));
      s = esc(s).replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g, (_,label,url) => keep('<a href="'+url+'" target="_blank" rel="noopener noreferrer">'+label+'</a>'))
        .replace(/\*\*([^\n]+?)\*\*/g,'<strong>$1</strong>')
        .replace(/相关原文/g,'<button class="citation-ref evidence-overview" data-evidence-overview title="查看本方案保存的原文依据">[相关原文]</button>')
        .replace(/\[(E\d+)\]|\b(ER_[a-f0-9]+)\b/g,(_,short,long)=>'<button class="citation-ref" data-evidence-ref="'+(short||long)+'" title="查看对应原文">'+(short?'['+short+']':'[原文]')+'</button>');
      return s.replace(/\uE000(\d+)\uE001/g, (_,n) => tokens[Number(n)]);
    };
    const lines = String(text).replace(/\r\n?/g,'\n').split('\n');
    let out='', paragraph=[], list='', code=null;
    const flush = () => { if(paragraph.length){out+='<p>'+inline(paragraph.join('\n'))+'</p>';paragraph=[];} if(list){out+='</'+list+'>';list='';} };
    for(let i=0;i<lines.length;i++) {
      const line=lines[i], trim=line.trim();
      if(/^```/.test(trim)){flush();if(code!==null){out+='<pre><code>'+esc(code.join('\n'))+'</code></pre>';code=null;}else code=[];continue;}
      if(code!==null){code.push(line);continue;}
      if(!trim){flush();continue;}
      // Known serializer artifacts only: never normalize signs, ranges or decimal punctuation.
      const clean = trim.replace(/。；/g,'。').replace(/；图谱\s*；/g,'；');
      const section=clean.match(/^(方案\s*\d+[：:].*|(?:研究假说|推荐路线|步骤\s*\d+｜[^：:]+|关键变量|备选路线|已有工作与差异|证据与推断|推断依据|竞争解释|其他可能原因|最小验证(?:方案)?|路线确认与关键对照|判别实验|执行条件与缺口|全局范围说明)[：:])(.*)$/);
      if(section){flush();if(section[1].startsWith('方案'))out+='<h2>'+inline(section[1])+'</h2>';else{
        let body=section[2];
        const rawTitle=section[1].replace(/[：:]$/,'');
        if(rawTitle==='全局范围说明')continue;
        if(rawTitle==='已有工作与差异')body=body.split('；').filter(x=>!/(未记录本版本有效查新范围|修订后待查新|旧版本结论已失效|仅完成本地库核查|外部查新未完成)/.test(x)).join('；');
        if(rawTitle==='证据与推断')body=(body.match(/新增联系\s*(.*)$/)||[])[1]||'';
        if(rawTitle==='执行条件与缺口')body=body.split('；').filter(x=>!/(查新|旧版本|已有工作核查|核查已有工作)/.test(x)).join('；');
        if(!body.trim())continue;
        const synthesis=/(合成|制备|生长|种子|路线)/.test(String(options.question||''));
        const title=rawTitle.startsWith('最小验证')?(synthesis?'路线确认与关键对照':'判别实验'):(rawTitle==='证据与推断'?'推断依据':rawTitle==='竞争解释'?'其他可能原因':rawTitle);
        const chunks=body.split(/(?<=[；。])(?=(?:对照|预测|混淆|否定条件|继续条件|停机或转支)\s*[：:]?)/);
        const note=title==='路线确认与关键对照'?'<p class="section-note">这不是合成步骤，而是路线完成后用最少的关键对照判断是否继续。</p>':'';
        out+='<h3>'+inline(title)+'</h3>'+note+chunks.map(chunk=>'<p>'+inline(chunk).replace(/^(对照|预测|混淆|否定条件|继续条件|停机或转支)\s*[：:]?/,'<strong>$1</strong>　')+'</p>').join('');
      }continue;}
      if(/^\|.*\|$/.test(trim) && /^\s*\|?[\s:|-]+\|\s*$/.test(lines[i+1]||'')) {
        flush();const cells=x=>x.trim().replace(/^\||\|$/g,'').split('|');
        out+='<div class="answer-table"><table><thead><tr>'+cells(line).map(x=>'<th>'+inline(x.trim())+'</th>').join('')+'</tr></thead><tbody>';i++;
        while(i+1<lines.length && /^\s*\|.*\|\s*$/.test(lines[i+1]))out+='<tr>'+cells(lines[++i]).map(x=>'<td>'+inline(x.trim())+'</td>').join('')+'</tr>';
        out+='</tbody></table></div>';continue;
      }
      const heading=trim.match(/^(#{1,6})\s+(.+)$/);
      if(heading){flush();const level=Math.min(heading[1].length+1,4);out+='<h'+level+'>'+inline(heading[2])+'</h'+level+'>';continue;}
      if(/^[-*_]{3,}$/.test(trim)){flush();out+='<hr>';continue;}
      const item=trim.match(/^(?:([-+*])\s+|(\d+)[.)]\s+)(.*)$/);
      if(item){const type=item[2]?'ol':'ul';if(paragraph.length||list!==type){flush();out+='<'+type+(item[2]?' start="'+item[2]+'"':'')+'>';list=type;}out+='<li>'+inline(item[3])+'</li>';continue;}
      if(list)flush();paragraph.push(line);
    }
    flush();if(code!==null)out+='<pre><code>'+esc(code.join('\n'))+'</code></pre>';
    return '<div class="record-prose">'+out+'</div>';
  }
  window.renderScientificAnswer = prose;
  const labels = {design_status:'方案状态',target_specification:'目标规格',candidate_literature_routes:'候选文献路线',selected_baseline:'所选基线',reagents_and_stock_solutions:'试剂与储备液',equipment_and_setup:'设备与设置',stepwise_sop:'逐步操作',purification_and_storage:'纯化与保存',property_control_map:'性质调控依据',quality_control:'质量控制',adaptations_to_validate:'待验证适配',proposed_optimized_route:'候选优化方案',failure_modes:'失败模式',safety_and_scale_up:'安全与放大',critical_missing_information:'关键缺失信息'};
  function valueHtml(value, path) {
    if (value !== null && typeof value === 'object') {
      if (Array.isArray(value)) return value.length ? '<div class="value-list">' + value.map((v,i) => '<div class="value-item">'+valueHtml(v,[...path,i])+'</div>').join('')+'</div>' : '<span class="record-value" data-value-path="'+esc(JSON.stringify(path))+'">[]</span>';
      const entries = Object.entries(value);
      return entries.length ? '<dl class="value-fields">' + entries.map(([k,v])=>'<div class="value-field"><dt>'+esc(k)+'</dt><dd>'+valueHtml(v,[...path,k])+'</dd></div>').join('')+'</dl>' : '<span class="record-value" data-value-path="'+esc(JSON.stringify(path))+'">{}</span>';
    }
    return '<span class="record-value" data-value-path="'+esc(JSON.stringify(path))+'">'+esc(typeof value === 'string' ? readableText(value).replace(/\bER_[a-f0-9]+\b/gi,'相关原文') : JSON.stringify(value))+'</span>';
  }
  const fieldLabels = {step:'步骤',stage:'阶段',operation:'操作',name:'名称',amount:'用量',concentration:'浓度',sample:'样品',why_selected:'选择依据',critical_parameters:'关键参数',endpoint_or_observation:'观察终点',evidence_ids:'引用',doi:'文献 DOI',role:'用途',purity_or_specification:'规格',method:'方法',acceptance_criterion:'验收条件'};
  function compactRow(row, path, primary) {
    if (!row || typeof row !== 'object' || Array.isArray(row)) return valueHtml(row,path);
    const main = primary.filter(k=>Object.hasOwn(row,k));
    const rest = Object.keys(row).filter(k=>!main.includes(k));
    return '<div class="compact-main">'+main.map(k=>'<div class="compact-field"><span class="compact-label">'+esc(fieldLabels[k]||k)+'</span>'+valueHtml(row[k],[...path,k])+'</div>').join('')+'</div>'+
      (rest.length ? '<details class="row-extra"><summary>详细参数与引用</summary>'+rest.map(k=>'<div class="compact-field"><span class="compact-label">'+esc(fieldLabels[k]||k)+'</span>'+valueHtml(row[k],[...path,k])+'</div>').join('')+'</details>' : '');
  }
  function compactSection(key,value) {
    const fields = {
      stepwise_sop:['operation'],reagents_and_stock_solutions:['name','concentration','amount'],
      candidate_literature_routes:['sample','achieved_property'],selected_baseline:['sample','why_selected'],
      purification_and_storage:['operation'],quality_control:['checkpoint','method','acceptance_criterion'],
      property_control_map:['variable','structural_effect','property_effect'],adaptations_to_validate:['change','risk'],
    }[key];
    if (!fields) return '<div class="section-body">'+valueHtml(value,[key])+'</div>';
    if (!Array.isArray(value)) return '<div class="section-body">'+compactRow(value,[key],fields)+'</div>';
    if (!value.length) return '<div class="section-body">'+valueHtml(value,[key])+'</div>';
    return '<table class="compact-table"><thead><tr><th>条目</th><th>内容</th></tr></thead><tbody>'+value.map((row,i)=>{
      const isStep = key==='stepwise_sop' && row && typeof row==='object' && !Array.isArray(row);
      const sidebar=isStep?['step','stage'].filter(k=>Object.hasOwn(row,k)):[];
      const remaining = isStep ? Object.fromEntries(Object.entries(row).filter(([k])=>!sidebar.includes(k))) : row;
      return '<tr><td>'+(sidebar.length?sidebar.map(k=>valueHtml(row[k],[key,i,k])).join('<br>'):String(i+1))+'</td><td>'+compactRow(remaining,[key,i],fields)+'</td></tr>';
    }).join('')+'</tbody></table>';
  }
  function planHtml(plan) {
    const primary=['selected_baseline','stepwise_sop'];
    const section = ([key,value])=>'<details class="plan-section" data-section="'+esc(key)+'"'+(primary.includes(key)?' open':'')+'><summary>'+esc(labels[key] || key)+(Array.isArray(value)?'<span class="section-count">'+value.length+' 项</span>':'')+'</summary>'+compactSection(key,value)+'</details>';
    return '<section class="readable-plan" data-science-rendered="true"><h3>合成方案</h3><p class="presentation-note">原文不变 · 参数、引用按需展开 · 是否通过以独立核验为准</p>'+Object.entries(plan).filter(([key])=>primary.includes(key)).map(section).join('')+'<details class="audit-fold"><summary>试剂、其他候选、缺失信息与安全等方案详情</summary>'+Object.entries(plan).filter(([key])=>!primary.includes(key)).map(section).join('')+'</details><details><summary>查看原始方案 JSON</summary><pre>'+esc(JSON.stringify(plan,null,2))+'</pre></details></section>';
  }
  const readingStyle = document.createElement('style');
  readingStyle.textContent = `
    .grid>.card{min-width:0}#recordAudit{min-width:0;overflow-wrap:anywhere}#recordAudit pre{max-width:100%;overflow:auto} .record-prose{max-width:1000px;margin:22px auto;color:#243447;font-family:system-ui,"Microsoft YaHei",sans-serif;font-size:16px;line-height:1.95;letter-spacing:.02em;overflow-wrap:anywhere;white-space:pre-wrap}
    .record-prose .prose-block{display:block;margin:0 0 14px;padding:0 0 0 16px;border-left:3px solid #dce7f1}
    .readable-plan{max-width:1100px;margin:28px auto;font-family:system-ui,"Microsoft YaHei",sans-serif;color:#243447;white-space:normal}
    .readable-plan h3{font-size:22px}.presentation-note{color:#617184;font-size:13px}.plan-section{margin:20px 0;border:1px solid #dce4ee;border-radius:12px;overflow:hidden;background:#fff}
    .plan-section h4{margin:0;padding:15px 20px;background:#eef4f9;font-size:17px;color:#203e59}.plan-section h4 small{display:block;margin-top:4px;font-size:11px;font-weight:400;color:#617184;overflow-wrap:anywhere}
    .plan-section>.record-value,.plan-section>.value-fields{display:block;margin:16px 20px}.value-list{display:grid;gap:12px;padding:14px}.value-item{border:1px solid #e2e8f0;border-radius:8px;padding:14px;background:#fbfcfe;min-width:0}
    .value-fields{margin:0}.value-field{display:grid;grid-template-columns:minmax(120px,180px) minmax(0,1fr);gap:16px;padding:10px 0;border-bottom:1px solid #e8edf3}.value-field:last-child{border-bottom:0}.value-field dt{font-size:12px;color:#60748a;overflow-wrap:anywhere}.value-field dd{margin:0;min-width:0;font-size:14px;line-height:1.8}.record-value{white-space:pre-wrap;overflow-wrap:anywhere}.readable-plan .value-list .value-list{padding:0;gap:6px}.readable-plan pre{white-space:pre-wrap;overflow-wrap:anywhere;max-height:500px;overflow:auto}
    @media(max-width:650px){.grid{grid-template-columns:minmax(0,1fr)}#runtimeAudit{max-width:100%;overflow-wrap:anywhere}.record-prose{font-size:15px;line-height:1.85}.value-field{grid-template-columns:1fr;gap:3px}.value-item{padding:10px}.plan-section h4{padding:12px}.plan-section>.record-value,.plan-section>.value-fields{margin:12px}}
    .readable-plan{margin:20px auto}.plan-section{margin:8px 0;border-radius:8px}.plan-section>summary{cursor:pointer;padding:12px 15px;font-size:15px;font-weight:600;color:#234c54;background:#f5f8fa}.section-count{float:right;color:#829199;font-size:12px;font-weight:400}.section-body{padding:12px 16px}.compact-table{width:100%;table-layout:fixed;border-collapse:collapse;font-size:14px;line-height:1.65}.compact-table th{text-align:left;background:#fafbfc;color:#7a8893;font-size:12px;font-weight:400;padding:7px 12px}.compact-table th:first-child{width:16%}.compact-table td{padding:10px 12px;border-top:1px solid #e9edf0;vertical-align:top;overflow-wrap:anywhere}.compact-table td:first-child{color:#526b72;font-size:13px}.compact-field{margin:3px 0;line-height:1.65}.compact-label{font-size:11px;color:#7c8d98;margin-right:8px}.compact-main>.compact-field:only-child>.compact-label{display:none}.row-extra{margin-top:6px;font-size:12px}.row-extra>summary,.prose-evidence>summary{cursor:pointer;color:#71818b;font-size:12px}.row-extra .value-list{display:flex;flex-wrap:wrap;gap:5px;padding:3px 0}.row-extra .value-item{border:0;background:#f3f6f8;padding:2px 7px}.row-extra .value-fields{font-size:12px}.prose-evidence{margin:8px 0;white-space:normal}.record-prose{font-size:15px;line-height:1.8}.record-prose .prose-block{margin-bottom:8px;border-left-width:2px;padding-left:12px}.audit-fold{margin:12px 0;border-top:1px solid #e4ebef;padding-top:12px}.audit-fold>summary{cursor:pointer;color:#71818b;font-size:13px}
    @media(max-width:650px){.compact-table th:first-child{width:22%}.compact-table td{padding:8px;font-size:13px}.compact-table td:first-child{font-size:12px}.plan-section>summary{padding:10px 12px}}
  `;
  document.head.appendChild(readingStyle);
  const liveAnswer = document.getElementById('answerText');
  // Also format newly returned answers; no generation request or text rewrite.
  if (liveAnswer) new MutationObserver(() => {
    if (!liveAnswer.querySelector('.record-prose') && liveAnswer.textContent) liveAnswer.innerHTML = prose(window.readingAnswerText ?? liveAnswer.textContent,{question:document.getElementById('query')?.value||''});
  }).observe(liveAnswer, {childList:true});
  const metricStyle = document.createElement('style');
  metricStyle.textContent = '#quantitativeEvaluation .metric-grid{align-items:start}#quantitativeEvaluation .metric-tile{min-width:0}#quantitativeEvaluation pre{max-height:280px;overflow:auto;font-size:12px;line-height:1.5}#quantitativeEvaluation .metric-formula{white-space:normal;overflow-wrap:anywhere}';
  document.head.appendChild(metricStyle);
  const quantitative = document.createElement('section');
  quantitative.className = 'card wide';
  quantitative.id = 'quantitativeEvaluation';
  quantitative.innerHTML = '<h2>本次回答 · 定量评价</h2><p>等待实际问答记录。分子、分母和判定依据将在此固定展示。</p>';
  document.getElementById('answerHistory').parentElement.before(quantitative);
  const successPanel = document.createElement('section');
  successPanel.className = 'card wide';
  successPanel.id = 'synthesisSuccess';
  successPanel.innerHTML = '<h2>合成成功率 · 真实重复实验统计</h2><p>当前方案成功概率：未测。不能由相关率、引用支持率或模型自评分换算。下方仅计算你提供的可比实验记录，不是系统对新方案的预测；不会自动合并不同配方。</p><p>点估计 p̂=x/n。95% Wilson 区间：中心 c=(p̂+z²/(2n))/(1+z²/n)，半宽 h=z√[p̂(1−p̂)/n+z²/(4n²)]/(1+z²/n)，区间为 [max(0,c−h), min(1,c+h)]，z=1.96。</p><p><a target="_blank" href="https://www.itl.nist.gov/div898/handbook/prc/section2/prc241.htm">计算方法依据：NIST 二项比例置信区间</a>。区间不是对下一次实验的保证；配方、实验室、设备或成功标准变化后不能直接外推。</p><label>成功次数 x <input id="successX" type="number" min="0" step="1"></label> <label>总实验次数 n（含失败）<input id="successN" type="number" min="1" step="1"></label><label>成功标准（例如尺寸范围和目标 g 值均达标）<input id="successCriterion" type="text"></label><label><input id="successConfirmed" type="checkbox">我确认这些是条件可比的独立实验，包含失败记录；数据尚未经系统核实</label><button id="calculateSuccess">计算这组实验的统计区间</button><pre id="successResult" style="white-space:pre-wrap">未输入实验数据，不显示成功概率。</pre>';
  quantitative.after(successPanel);
  document.getElementById('calculateSuccess').onclick = async function () {
    const result = document.getElementById('successResult');
    try {
      if (!document.getElementById('successX').value || !document.getElementById('successN').value) throw Error('请填写成功次数和总次数');
      const d = await api('/api/synthesis-success-estimate', {method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
        successes:Number(document.getElementById('successX').value),trials:Number(document.getElementById('successN').value),
        criterion:document.getElementById('successCriterion').value,
        comparable_independent_trials:document.getElementById('successConfirmed').checked})});
      result.textContent = '仅针对手动输入的实验数据：'+d.successes+'/'+d.trials+' = '+(d.estimate*100).toFixed(1)+'%；95% Wilson 区间 '+(d.lower*100).toFixed(1)+'%–'+(d.upper*100).toFixed(1)+'%。\n'+d.source+'\n'+d.limitation;
    } catch(e) { result.textContent = '未计算：'+e.message; }
  };
  function showQuantitative(r) {
    const q = r.quantitative_evaluation;
    if (!q) { quantitative.innerHTML = '<h2>本次回答 · 定量评价</h2><p>该记录暂无可计算指标。</p>'; return; }
    const obs = q.observations || {}, number = v => v == null ? '未测' : String(v);
    document.getElementById('successResult').textContent = '当前查看记录 '+r.id+'。未取得该方案的重复实验统计；手动计算器不是本答案成功概率。';
    quantitative.innerHTML = '<h2>本次回答 · 定量评价</h2><p>记录 ' + esc(r.id) + ' · 问答版本 ' + esc(q.runtime_version || '未记录') + ' · 公式版本 ' + esc(q.schema_version) + '</p><p>' + esc(r.question) + '</p>' +
      (q.historical_recalculation ? '<p>历史记录重算：仅按保存的数据计算，不是新版本重新作答或重新核验。</p>' : '') +
      (r.answer?.content_recheck_of ? '<p class="bad">独立内容复核：原答案来自记录 '+esc(r.answer.content_recheck_of)+'（v'+esc(r.answer.answer_source_runtime?.version)+'）。本次仅用新 Verifier 复核旧答案和冻结证据，未重跑检索与 Answer；以下内容指标是本次真实模型判定。</p>' : '') +
      '<p>LLM 分类比例不是人工准确率或实验成功率。没有分母的项目显示“未测”，不按零分处理；不生成混合总分。</p>' +
      '<div class="metric-grid">' + (q.metrics || []).map(m => '<div class="metric-tile"><div class="metric-label">' + esc(m.label) + '</div><div class="metric-value">' + (m.value == null ? '未测' : (m.value*100).toFixed(1)+'%') + '</div><div>' + esc(number(m.numerator)) + ' / ' + esc(number(m.denominator)) + '</div><div class="metric-formula">' + esc(m.formula) + '</div><p>' + esc(m.origin) + '</p><details><summary>展开计数明细与边界</summary><p>' + esc(m.note) + '</p><pre style="white-space:pre-wrap;overflow-wrap:anywhere">' + esc(JSON.stringify(m.details,null,2)) + '</pre></details></div>').join('') + '</div>' +
      '<p>最终证据 ' + esc(obs.evidence_chunks) + ' 块 · 总耗时 ' + esc(obs.elapsed_seconds == null ? '未测' : obs.elapsed_seconds.toFixed(2)+' s') + ' · 输入 ' + esc(number(obs.usage?.prompt_tokens)) + ' / 输出 ' + esc(number(obs.usage?.completion_tokens)) + ' tokens · 费用上限估算 ' + esc(obs.estimated_cost_usd == null ? '未测' : '$'+Number(obs.estimated_cost_usd).toFixed(6)) + '</p><p>内容终审：' + esc(obs.verifier_verdict || '未测') + ' · 输出状态：' + esc(obs.output_status || '未记录') + '</p>' +
      '<p><a target="_blank" href="/api/answer-record?id=' + encodeURIComponent(r.id) + '">查看包含计数数据的原始 JSON</a></p>';
  }
  function packetHtml(a) {
    const handoff = a.role_handoff;
    const reports = a.route_packet_reports || [], last = reports[reports.length-1];
    if (!last) return '<p>该历史记录未保存文献包补全轨迹。</p>' + (handoff ? '<details><summary>Evidence → Answer → Verifier 实际交接记录</summary><pre>' + esc(JSON.stringify(handoff,null,2)) + '</pre></details>' : '');
    return '<h3>正文 / SI 分文献补全与整体重排</h3><p>本轮扫描 ' + esc(last.scanned_chunks) + ' 个切块、' + esc(last.candidate_contexts) + ' 个文献上下文；最多选 ' + esc(last.max_routes) + ' 个文献包、' + esc(last.max_chunks) + ' 条原文。相关度不是正确率；包内样品和对照组仍需分别核对。</p>' +
      '<p>选择规则：按文献包摘要重排后截取预算允许的前几包；未入选不表示相关度低于合格线，也不是 LLM 通读后判定无用。扫描过不等于全文已送入回答模型。</p>' +
      (last.routes || []).map((p,i) => '<details><summary>排名 ' + (i+1) + ' · DOI ' + esc(p.doi || p.context_id) + ' · ' + (p.selected?'已送入模型':'预算截断，不能说文献无证据') + ' · 原文 ' + (p.retained_chunk_ids||[]).length + ' / 遗漏 ' + (p.omitted_chunk_ids||[]).length + '</summary><p>来源：' + esc((p.document_roles||[]).join('、')) + ' · 语义重排分数 ' + esc(p.semantic_score) + ' · 文献包 ' + esc(p.packet_id) + '</p><p>候选阶段标签（不等于已证明完整）：' + esc((p.stage_candidates||[]).join('、')) + '</p><p>已选切块：' + (p.retained_chunk_ids||[]).map(cid=>'<a target="_blank" href="/database?q='+encodeURIComponent(cid)+'">'+esc(cid)+'</a>').join(' · ') + '</p><p>因预算未送入的切块：' + (p.omitted_chunk_ids||[]).map(cid=>'<a target="_blank" href="/database?q='+encodeURIComponent(cid)+'">'+esc(cid)+'</a>').join(' · ') + '</p></details>').join('') +
      '<details><summary>Evidence → Answer → Verifier 实际交接记录</summary><pre>' + esc(JSON.stringify(handoff || {note:'旧记录没有保存'},null,2)) + '</pre></details>' +
      '<details><summary>全部补全轮次与排序依据 JSON</summary><pre style="white-space:pre-wrap">' + esc(JSON.stringify(reports,null,2)) + '</pre></details>';
  }
  const panel = document.createElement('section');
  panel.className = 'card wide';
  panel.id = 'runtimeAudit';
  panel.innerHTML = '<h2>实际部署与调用证据</h2><div id="runtimeState">读取运行版本…</div><p>自动核验是模型评审，不代表人工验证或实验成功；置信度为未校准的模型评分。旧评测指标不是本版本验收结果。</p><button id="connectionCheck">测试 DeepSeek 实际连接</button><pre id="connectionResult"></pre><div id="recordAudit"></div>';
  const history = document.getElementById('answerHistory');
  history.parentElement.before(panel);
  api('/api/health').then(d => {
    document.getElementById('runtimeState').textContent = '正在运行 v' + d.version + ' · PID ' + d.pid + ' · 启动 ' + d.started_at + ' · 磁盘代码与启动指纹' + (d.disk_matches_loaded ? '一致' : '不一致，需重启') + ' · SHA256 ' + d.loaded_source_sha256;
  }).catch(e => document.getElementById('runtimeState').textContent = e.message);
  document.getElementById('connectionCheck').onclick = async function () {
    this.disabled = true;
    const out = document.getElementById('connectionResult');
    out.textContent = '正在实际请求模型列表（不生成答案）…';
    try { out.textContent = JSON.stringify(await api('/api/deepseek-check', {method:'POST', headers:{'Content-Type':'application/json'}, body:'{}'}), null, 2); }
    catch(e) { out.textContent = e.message; }
    finally { this.disabled = false; }
  };
  function researchStatus(a) {
    if (a.output_status === 'research_degraded') return '科研构思 · 降级结果（保留已有回答）';
    if (a.output_status === 'research_complete') return '科研构思 · 已完成（待科学复核）';
    return a.output_status || '旧记录未标记';
  }
  function researchDetails(r) {
    if (!r.research) return '';
    const research = r.research, evaluation = r.evaluation || {};
    const failures = research.generation_failures || [];
    return '<section class="research-history"><h3>' + esc(evaluation.case_id ? '七题科研试测 · '+evaluation.case_id : '科研构思记录') + '</h3>' +
      '<p>' + esc(researchStatus(r.answer||{})) + ' · 方案 ' + esc((r.answer?.proposals||[]).length) + ' 个 · 生成阶段调用 ' + esc(research.generation_calls ?? '未记录') + ' 次' + (evaluation.elapsed_seconds != null ? ' · 耗时 '+Number(evaluation.elapsed_seconds).toFixed(1)+' 秒' : '') + '</p>' +
      (r.runtime?.provenance === 'imported_saved_research_run' ? '<p>由已保存的试测导入，保留原问题、回答与原运行时间；导入未调用模型。</p>' : '') +
      failures.map(f=>'<p class="bad">'+esc(f.stage)+' 阶段异常：'+esc(f.error)+'</p>').join('') +
      (evaluation.expert_review?.text ? '<details><summary>本题审阅意见（模型专家初审，非真人评分）</summary>'+prose(evaluation.expert_review.text)+'</details>' : '') +
      [['统一规划',research.plan],['文本与图谱的贡献',research.lane_contributions],['补充调查',research.investigation],['批评与修订',research.critique],['百炼评价与覆盖范围',research.assessment]].map(([name,value])=>'<details><summary>'+name+'</summary><pre>'+esc(JSON.stringify(value||{},null,2))+'</pre></details>').join('') + '</section>';
  }
  window.showRun = async function (id) {
    const root = document.getElementById('recordAudit');
    try {
      const r = await api('/api/answer-record?id=' + encodeURIComponent(id)), a = r.answer || {};
      showQuantitative(r);
      const uncertainSources = (r.evidence||[]).filter(e => (e.source_quality_flags||[]).length || /\\not\s*\{\s*q\s*\}|\uFFFD/.test(e.text_clean||''));
      root.innerHTML = '<h3>真实记录 ' + esc(r.id) + '</h3><p>' + esc(r.question) + '</p><p>' + esc(r.created_at) + ' · 版本 ' + esc(r.runtime?.version || '未知（旧记录）') + ' · 输出状态 ' + esc(researchStatus(a)) + '</p>' +
        '<p>以下核验输出为自动评审依据，不是已证实的正确性结论。原文编号按照记录中的证据顺序映射。旧失败记录未保存证据时，不代表检索没有命中。</p>' +
        prose(a.error || a.text || '') +
        '<details class="audit-fold"><summary>研究过程与图谱贡献</summary>'+researchDetails(r)+'</details>' +
        (a.grounding_valid && a.structured_response?.synthesis_plan ? planHtml(a.structured_response.synthesis_plan) : '') +
        '<details class="audit-fold"><summary>引用文献、核验结果与运行明细 · 点击展开</summary>' +
        (typeof performanceHtml === 'function' ? performanceHtml(a.performance) : '') +
        (a.task_contract ? '<details><summary>共享目标、假设与待确认约束</summary><pre style="white-space:pre-wrap">' + esc(JSON.stringify(a.task_contract,null,2)) + '</pre></details>' : '') +
        packetHtml(a) + '<details><summary>跨文献配方混合检查</summary><pre style="white-space:pre-wrap">' + esc(JSON.stringify(a.route_boundary_check || {note:'旧记录未检查'},null,2)) + '</pre></details>' +
        (uncertainSources.length ? '<p class="bad">原文质量警告：' + esc(uncertainSources.map(e=>e.chunk_id).join('、')) + ' 存在数学/OCR异常。相应正负号、温度或用量不能直接采信，须核对原始PDF；该检测不覆盖所有解析错误。</p>' : '') +
        [['逐条引用支持核验', a.post_verification], ['科学内容核验', a.correctness_review], ['放行条件与未通过理由', a.release_gate], ['程序失败诊断（仅失败时）', a.diagnostics]].map(([name, value]) =>
          '<details><summary>' + name + '</summary><pre style="white-space:pre-wrap">' + esc(value ? JSON.stringify(value,null,2) : '本记录未保存该项，不能推断为通过') + '</pre></details>').join('') +
        '<h3>' + (r.research ? '共享研究记录中的原文证据（不代表全部进入最终成文）' : '本次实际输入的原文证据') + '</h3>' + (r.evidence || []).map((e,i) => '<details><summary>' + esc((r.research && e.evidence_ref_id) || e.evidence_id || 'E' + (i+1)) + ' · ' + esc(e.title || '') + ' · DOI ' + esc(e.doi || '') + ' · 页 ' + esc(e.page_start ?? '未记录') + '</summary><p>切块 ' + esc(e.chunk_id) + ' · 章节 ' + esc(e.section_path || '') + '</p><pre style="white-space:pre-wrap">' + esc(e.text_clean || '未保存原文') + '</pre></details>').join('') +
        '<p><a target="_blank" href="/api/answer-record?id=' + encodeURIComponent(id) + '">完整原始 JSON 记录</a></p></details>';
      root.scrollIntoView({behavior:'smooth'});
    } catch(e) { root.textContent = e.message; }
  };
  window.loadAnswerHistory = async function () {
    try {
      const d = await api('/api/answer-history?limit=20');
      if (d.records.length) {
        const latest = d.records[0];
        showQuantitative(await api('/api/answer-record?id='+encodeURIComponent(latest.id)));
      }
      history.innerHTML = d.records.map(r => {
        const a = r.answer || {}, verified = a.output_status === 'verified' && a.release_gate?.released;
        const label = r.research ? researchStatus(a) : a.output_status === 'execution_failed' ? '运行失败' : verified ? '自动核验通过（非人工验证）' : '未通过完整自动核验 / 旧记录';
        const title = (r.evaluation?.case_id ? '七题科研试测 '+r.evaluation.case_id+' · ' : '') + r.question;
        return '<article class="history-item"><h3>' + esc(title) + '</h3><p>' + esc(label) + ' · ' + esc(r.created_at) + ' · v' + esc(r.runtime?.version || '未知') + '</p><p>' + esc(a.error || (a.text || '').slice(0,300)) + '</p><button onclick="showRun(\'' + esc(r.id) + '\')">查看答案、逐条核验与原文依据</button></article>';
      }).join('') || '没有记录';
    } catch(e) { history.textContent = e.message; }
  };
  loadAnswerHistory();
  api('/api/deepseek-check').then(d => {
    document.getElementById('connectionResult').textContent = '上次实际检测（不是实时状态）：\n' + JSON.stringify(d,null,2);
  });
  const recordId = new URLSearchParams(location.search).get('record');
  if (recordId) showRun(recordId);
  // Frozen benchmark panels stay accessible, but cannot certify this deployment.
  for (const h of document.querySelectorAll('h2')) {
    if (/终审|评测|评估|金标|最终输出重测/.test(h.textContent)) {
      const note = document.createElement('p');
      note.className = 'hint';
      note.textContent = '历史评测快照：未据此宣称当前版本通过。当前调用及核验依据见“真实调用记录”。';
      h.after(note);
    }
  }
})();
