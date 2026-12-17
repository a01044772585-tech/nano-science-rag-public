// Presentation-only shell: keep all scientific data, APIs and answer text intact.
(() => {
  const byId = id => document.getElementById(id);
  const style = document.createElement('style');
  style.textContent = `
    :root{--ink:#14262d;--muted:#65777d;--blue:#116672;--blue-2:#268f8b;--gold:#d59a48;--line:#d5e2df;--paper:#fff;--bg:#edf3f1;--wash:#f5f9f7}
    body,button,input,select,textarea{font-family:"Segoe UI Variable","PingFang SC","Microsoft YaHei UI","Noto Sans CJK SC",sans-serif}
    body{min-height:100vh;background:radial-gradient(circle at 8% -5%,#d8ebe6 0,transparent 34%),radial-gradient(circle at 96% 8%,#dbe9ef 0,transparent 28%),linear-gradient(180deg,#edf3f1 0,#f8faf9 72%);color:var(--ink);font-weight:400;-webkit-font-smoothing:antialiased;text-rendering:optimizeLegibility}
    main{max-width:1240px;margin:18px auto 64px}.hero{position:relative;overflow:hidden;display:flex;align-items:center;min-height:76px;background:linear-gradient(118deg,#133643 0,#14636b 58%,#2b8781 100%);padding:18px 30px;border-radius:19px;box-shadow:0 16px 38px #14394624}
    .hero:after{content:'';position:absolute;width:220px;height:220px;border:1px solid #ffffff1f;border-radius:50%;right:-48px;top:-114px;box-shadow:0 0 0 38px #ffffff08,0 0 0 76px #ffffff05}.hero h1{position:relative;z-index:1;margin:0;font-size:29px;font-weight:800;letter-spacing:.045em}.hero p,.hero .steps{display:none!important}
    .grid{grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}.card{border:1px solid #d5e2df;border-radius:17px;box-shadow:0 7px 24px #163c4810;padding:23px 24px;background:#ffffffed;transition:border-color .18s ease,box-shadow .18s ease,transform .18s ease}.card:hover{border-color:#bfd5d2;box-shadow:0 12px 32px #163c4817}.card h2{font-weight:800;letter-spacing:-.015em}.wide,.import-card,#qaWorkspace,#documentPanel{grid-column:1/-1}.config-card{min-width:0;background:linear-gradient(145deg,#fff,#f9fcfb)}
    #qaWorkspace{order:-10;background:linear-gradient(145deg,#fff 0,#fbfefd 66%,#eef8f6 100%);border-color:#b9d6d2;padding:27px 29px;box-shadow:0 13px 36px #153e4816}
    #qaWorkspace>h2{font-size:22px;margin-bottom:18px}textarea#query{min-height:118px;font-size:16px;line-height:1.65;padding:14px 16px;border:1px solid #afc9ca;box-shadow:inset 0 1px 2px #12303c0b}#doiScope{padding:12px 14px}
    input,select,textarea{border-color:#b9ccca!important;border-radius:11px!important;background:#fcfefd;transition:border-color .16s ease,box-shadow .16s ease,background .16s ease}input:focus,select:focus,textarea:focus{outline:0;border-color:#2b8b88!important;background:#fff;box-shadow:0 0 0 4px #23898518!important}
    button,.button{border-radius:11px;font-weight:750;letter-spacing:.01em;background:linear-gradient(135deg,var(--blue),var(--blue-2));box-shadow:0 5px 13px #145c6720;transition:transform .16s ease,box-shadow .16s ease,filter .16s ease}
    button:hover,.button:hover{transform:translateY(-1px);box-shadow:0 8px 17px #145c672b;filter:saturate(1.08)}button.secondary,.button.secondary{background:#536b74}.module-toolbar{display:grid;grid-template-columns:repeat(4,minmax(150px,1fr));gap:10px;margin:18px 0 12px;padding-top:16px;border-top:1px solid var(--line)}
    .module-button{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:0;background:#fff;color:#205762;border:1px solid #cbdfe0;box-shadow:none;padding:11px 13px}.module-button:hover{background:#edf8f6}.module-button .module-count{min-width:25px;height:25px;display:inline-grid;place-items:center;padding:0 7px;border-radius:999px;background:#d9eeea;color:#145c64;font-size:12px}
    #answer{position:relative;margin-top:14px;border:0;border-left:0;background:#fff;border-radius:18px;padding:28px 30px;box-shadow:0 14px 38px #173b4718}#answer:before{content:'回答';display:inline-block;margin-bottom:14px;color:#176d75;background:#e4f3f0;padding:4px 10px;border-radius:999px;font-size:12px;font-weight:800;letter-spacing:.08em}
    #answer.insufficient{background:#fffdf8;box-shadow:0 14px 38px #6c4b1b16}.answer-text{font-size:16px;line-height:1.95;color:#263b46}.answer-meta{border-top:1px solid var(--line);padding-top:13px;line-height:1.7}
    .record-prose{margin:0!important;max-width:none!important;font-size:16px!important;line-height:1.95!important}.record-prose .prose-block{border-left:3px solid #9dcfc9!important;background:#f7fbfa;padding:8px 14px!important;margin:8px 0!important;border-radius:0 9px 9px 0}
    .module-dialog{width:min(1180px,calc(100vw - 32px));height:min(88vh,900px);max-width:none;max-height:none;border:0;border-radius:22px;padding:0;background:#f4f8f8;color:var(--ink);box-shadow:0 30px 90px #081e2680}.module-dialog::backdrop{background:#0c2632aa;backdrop-filter:blur(5px)}
    .module-shell{height:100%;display:grid;grid-template-rows:auto minmax(0,1fr)}.module-header{display:flex;align-items:center;justify-content:space-between;gap:18px;padding:20px 24px;background:linear-gradient(125deg,#153a47,#176d75);color:#fff}.module-heading{margin:0;font-size:21px}.module-subtitle{margin:4px 0 0;color:#cde2e3;font-size:12px}.module-close{margin:0;background:#ffffff18;border:1px solid #ffffff40;box-shadow:none;padding:8px 13px}.module-body{overflow:auto;padding:22px}.module-grid{display:grid;gap:16px}.module-grid>.card{margin:0;background:#fff;min-width:0}.module-grid>.card>h2{color:#234a53}
    .module-section{border:1px solid var(--line);border-radius:14px;background:#fff;margin:12px 0;padding:17px}.module-section>.module-section-title{margin:0 0 12px;font-size:16px;color:#24515a}.module-section .module-section{background:#f8fbfb}
    .module-placeholder{padding:34px;text-align:center;color:var(--muted);background:#fff;border:1px dashed #b9ced0;border-radius:14px}.module-dialog .result{border:1px solid var(--line);border-radius:14px;background:#fff;padding:18px;margin:12px 0}.module-dialog .result h3{font-size:16px}.module-dialog .metric-tile{background:#fff;box-shadow:0 5px 16px #173b470b}.module-dialog .history-item{border:1px solid var(--line);border-radius:14px;background:#fff;padding:17px;margin:12px 0}.module-dialog .history-item:first-child{border-top:1px solid var(--line)}
    .module-dialog .retrieval-trace,.module-dialog .task-log{display:block!important;max-height:none;overflow:visible;background:#fff}.module-dialog .module-empty,.module-dialog #retrievalTrace:empty,.module-dialog #hopTrace:empty{display:none!important}.module-dialog pre,.module-dialog .audit-json{white-space:pre-wrap;overflow-wrap:anywhere;max-width:100%;max-height:none;background:#f6f9f9;border:1px solid var(--line);border-radius:10px;padding:13px}
    #searchStatus{padding:10px 13px;border-radius:10px;background:#edf5f4;min-height:0}.workspace-note{font-size:12px;color:var(--muted);margin:10px 0 0}.hidden-source-heading{display:none!important}
    @media(max-width:800px){main{padding:0 10px}.grid{grid-template-columns:minmax(0,1fr)}.wide,.import-card,#qaWorkspace,#documentPanel,.config-card{grid-column:auto}.hero{min-height:68px;padding:16px 20px}.hero h1{font-size:25px}#qaWorkspace{padding:22px 18px}.module-toolbar{grid-template-columns:1fr 1fr}.module-dialog{width:calc(100vw - 16px);height:92vh}.module-body{padding:13px}.metric-grid,.four-grid{grid-template-columns:1fr 1fr}}
    @media(max-width:480px){.module-toolbar,.metric-grid,.four-grid{grid-template-columns:1fr}.module-header{padding:16px}.answer-text{font-size:15px}#answer{padding:20px}}
  `;
  document.head.appendChild(style);

  const grid = document.querySelector('.grid');
  const query = byId('query');
  if (!grid || !query) return;
  const qaCard = query.closest('.card');
  qaCard.id = 'qaWorkspace';
  grid.prepend(qaCard);

  // Keep the selected workflow visible beside the question and across reloads.
  const taskMode = byId('taskMode');
  if (taskMode) {
    const previousLabel = taskMode.previousElementSibling;
    if (previousLabel?.tagName === 'LABEL') previousLabel.remove();
    const row = document.createElement('div');
    row.id = 'questionTaskMode';
    const label = document.createElement('label');
    label.htmlFor = 'taskMode'; label.textContent = '回答方式';
    const hint = document.createElement('p');
    hint.id = 'taskModeHint'; hint.className = 'hint';
    row.append(label, taskMode, hint); query.before(row);
    const allowed = new Set([...taskMode.options].map(option => option.value));
    for (const option of taskMode.options) {
      if (option.value === 'auto') option.textContent = '自动识别';
      if (option.value === 'research_design') option.textContent = '科研构思（双驱动试运行）';
    }
    let savedMode = '';
    try { savedMode = sessionStorage.getItem('rag.taskMode') || ''; } catch {}
    const requestedMode = new URLSearchParams(location.search).get('task_mode');
    const initialMode = allowed.has(requestedMode) ? requestedMode : savedMode;
    if (allowed.has(initialMode)) taskMode.value = initialMode;
    const updateMode = () => {
      hint.textContent = taskMode.value === 'research_design'
        ? '文本与图谱双路发现，用于合成路线、机理假说和研究方案。'
        : '合成路线或机理研究可选择“科研构思”，进入双驱动流程。';
    };
    taskMode.addEventListener('change', () => {
      try { sessionStorage.setItem('rag.taskMode', taskMode.value); } catch {}
      const url = new URL(location.href);
      url.searchParams.set('task_mode', taskMode.value);
      history.replaceState(history.state, '', url);
      updateMode();
    });
    updateMode();
  }

  const importCard = byId('pdfFile')?.closest('.card');
  const settingsCard = byId('mode')?.closest('.card');
  const apiCard = byId('apiKey')?.closest('.card');
  const documentPanel = byId('documentPanel');
  importCard?.classList.add('import-card');
  settingsCard?.classList.add('config-card');
  if (apiCard) {
    apiCard.classList.remove('wide');
    apiCard.classList.add('config-card');
  }
  if (settingsCard && apiCard) settingsCard.after(apiCard);

  // The visible workflow is numbered in reading order after the answer workspace is promoted.
  const visibleSequence = [qaCard,importCard,settingsCard,apiCard,documentPanel];
  visibleSequence.forEach((section,index) => {
    const badge = section?.querySelector('.section-number');
    if (badge) badge.textContent = String(index + 1);
  });

  const definitions = {
    evidence: ['证据来源', '查看本次检索实际送入回答的原文切块'],
    audit: ['调用过程', '查看检索路径、模型调用、核验和部署信息'],
    metrics: ['统计结果', '查看数据库、评测、费用与定量指标'],
    history: ['历史记录', '查看历次问题、答案及对应核验记录'],
  };
  const dialogs = {};
  const dialogGrid = {};
  for (const [key,[title,subtitle]] of Object.entries(definitions)) {
    const dialog = document.createElement('dialog');
    dialog.className = 'module-dialog';
    dialog.id = `module-${key}`;
    dialog.innerHTML = `<div class="module-shell"><header class="module-header"><div><h2 class="module-heading">${title}</h2><p class="module-subtitle">${subtitle}</p></div><button class="module-close" type="button" aria-label="关闭${title}">关闭</button></header><div class="module-body"><div class="module-grid"></div></div></div>`;
    dialog.querySelector('.module-close').onclick = () => dialog.close();
    dialog.addEventListener('click', event => { if (event.target === dialog) dialog.close(); });
    document.body.appendChild(dialog);
    dialogs[key] = dialog;
    dialogGrid[key] = dialog.querySelector('.module-grid');
  }

  const toolbar = document.createElement('div');
  toolbar.className = 'module-toolbar';
  toolbar.innerHTML = Object.entries(definitions).map(([key,[title]]) => `<button type="button" class="module-button" data-module="${key}"><span>${title}</span><span class="module-count" id="count-${key}">—</span></button>`).join('');
  const status = byId('searchStatus');
  status.before(toolbar);
  const note = document.createElement('p');
  note.className = 'workspace-note';
  note.textContent = '答案会优先显示在这里；证据、调用过程、统计与历史记录分别在上方模块中查看。';
  toolbar.after(note);
  toolbar.addEventListener('click', event => {
    const button = event.target.closest('[data-module]');
    if (!button) return;
    const dialog = dialogs[button.dataset.module];
    flattenDetails(dialog);
    dialog.showModal();
  });

  const evidenceRoot = byId('results');
  const evidenceHeading = evidenceRoot.previousElementSibling;
  if (evidenceHeading?.tagName === 'H2') evidenceHeading.classList.add('hidden-source-heading');
  dialogGrid.evidence.appendChild(evidenceRoot);
  if (!evidenceRoot.innerHTML.trim()) evidenceRoot.innerHTML = '<div class="module-placeholder">完成检索或回答后，这里会显示带 DOI、页码和切块编号的原文证据。</div>';

  const retrievalTrace = byId('retrievalTrace');
  const hopTrace = byId('hopTrace');
  if (retrievalTrace) dialogGrid.audit.appendChild(retrievalTrace);
  if (hopTrace) dialogGrid.audit.appendChild(hopTrace);
  const runtimeAudit = byId('runtimeAudit');
  if (runtimeAudit) dialogGrid.audit.appendChild(runtimeAudit);

  const statsTargets = [byId('stats')?.closest('.card'), byId('goldMetrics')?.closest('.card'), byId('finalMetrics')?.closest('.card'), byId('complexSynthesisCases')?.closest('.card'), byId('quantitativeEvaluation'), byId('synthesisSuccess')].filter(Boolean);
  for (const target of [...new Set(statsTargets)]) dialogGrid.metrics.appendChild(target);
  const historyRoot = byId('answerHistory');
  const historyCard = historyRoot?.closest('.card');
  if (historyCard) dialogGrid.history.appendChild(historyCard);

  // Convert nested disclosures into visible card modules. Nothing is discarded.
  function flattenDetails(root) {
    return; // Disclosures must stay closed unless the reader explicitly opens them.
    if (!root || root.dataset.flattening === '1') return;
    root.dataset.flattening = '1';
    try {
      let list = [...root.querySelectorAll('details')];
      while (list.length) {
        const detail = list.pop();
        const summary = detail.querySelector(':scope > summary');
        const section = document.createElement('section');
        section.className = 'module-section';
        const heading = document.createElement('h3');
        heading.className = 'module-section-title';
        heading.textContent = summary?.textContent?.trim() || '详细信息';
        section.appendChild(heading);
        for (const child of [...detail.childNodes]) if (child !== summary) section.appendChild(child);
        detail.replaceWith(section);
      }
    } finally { delete root.dataset.flattening; }
  }
  const observed = [byId('answer'), ...Object.values(dialogs)];
  for (const root of observed.filter(Boolean)) {
    new MutationObserver(() => {
      flattenDetails(root);
      updateCounts();
    }).observe(root, {childList:true,subtree:true});
    flattenDetails(root);
  }

  function updateCounts() {
    for (const target of [retrievalTrace,hopTrace].filter(Boolean)) {
      const isEmpty = !(target.textContent||'').trim() || target.style.display === 'none';
      target.classList.toggle('module-empty',isEmpty);
    }
    const evidenceCount = evidenceRoot.querySelectorAll('.result').length;
    const historyCount = historyRoot?.querySelectorAll('.history-item').length || 0;
    const auditCount = [retrievalTrace,hopTrace,runtimeAudit].filter(x => x && (x.textContent||'').trim()).length;
    const metricCount = dialogGrid.metrics.querySelectorAll('.metric-tile').length;
    byId('count-evidence').textContent = String(evidenceCount);
    byId('count-history').textContent = String(historyCount);
    byId('count-audit').textContent = String(auditCount);
    byId('count-metrics').textContent = String(metricCount);
  }
  updateCounts();

  // Capture the returned answer, not the UI's diagnostics-prefixed text.
  const readingApi=api;
  api=async function(path,options){const result=await readingApi(path,options);if(path==='/api/answer'){
    window.readingAnswerText=result.answer?.text||result.answer?.error||'';
    window.readingEvidence=result.evidence||[];
    let open=byId('openAnswerReader');
    if(!open){open=document.createElement('button');open.id='openAnswerReader';open.textContent='完整阅读';byId('answer').append(open);}
    open.hidden=!result.history_id;open.onclick=()=>window.showRun(result.history_id);
  }return result;};

  // Evidence links in the answer/audit should reveal the evidence module first.
  document.addEventListener('click', event => {
    const link = event.target.closest('a.evidence-link[href^="#E"]');
    if (!link || dialogs.evidence.open) return;
    event.preventDefault();
    dialogs.evidence.showModal();
    requestAnimationFrame(() => evidenceRoot.querySelector(link.getAttribute('href'))?.scrollIntoView({block:'start'}));
  });

  // Original literature stays beside the answer, so checking a citation never replaces the reading page.
  if (typeof window.showRun === 'function') {
    const reader=document.createElement('main');reader.id='answerReader';reader.hidden=true;
    document.body.append(reader);
    const sourceDrawer=document.createElement('div');sourceDrawer.id='sourceDrawer';sourceDrawer.hidden=true;
    sourceDrawer.innerHTML='<button class="source-drawer-backdrop" aria-label="关闭原文侧栏"></button><aside class="source-drawer-panel" aria-label="相关文章与原文"><header><div><small>文献核对</small><h2 id="sourceDrawerTitle">相关文章与原文</h2></div><button id="closeSourceDrawer" class="secondary" aria-label="关闭">×</button></header><div id="sourceDrawerBody"></div></aside>';
    document.body.append(sourceDrawer);
    let request=0, currentRecord=null, returnScroll=0;
    const escape=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
    const sourceRef=(e,i)=>(e?.evidence_ref_id||e?.evidence_id||'E'+(i+1));
    const closeSources=()=>{sourceDrawer.hidden=true;document.body.classList.remove('source-drawer-open');};
    function showSources(title,html){byId('sourceDrawerTitle').textContent=title;byId('sourceDrawerBody').innerHTML=html;sourceDrawer.hidden=false;document.body.classList.add('source-drawer-open');}
    function displayRecord(){return (!reader.hidden&&currentRecord)?currentRecord:{answer:{text:window.readingAnswerText||''},evidence:window.readingEvidence||[]};}
    function findEvidence(record,ref){
      const evidence=record?.evidence||[];
      const short=String(ref||'').match(/^E(\d+)$/i);
      if(short)return evidence[Number(short[1])-1]||null;
      return evidence.find((e,i)=>sourceRef(e,i)===ref)||null;
    }
    function citedEvidence(record){
      const evidence=record?.evidence||[], text=String(record?.answer?.text||'');
      const refs=[...text.matchAll(/\bER_[a-f0-9]+\b/gi)].map(x=>x[0]);
      const selected=refs.map(ref=>findEvidence(record,ref)).filter(Boolean);
      const pool=selected.length?selected:evidence.slice(0,20), seen=new Set();
      return pool.filter((e,i)=>{const key=e.document_id||sourceRef(e,i);if(seen.has(key))return false;seen.add(key);return true;});
    }
    async function openSource(e){
      if(!e){showSources('原文未定位','<div class="source-empty">保存记录中没有找到这个引用。系统不会自动替换成其他论文，以免误配。</div>');return;}
      showSources('正在读取原文…','<div class="source-loading">正在定位论文和 PDF 页码…</div>');
      let meta={};
      try{meta=await api('/api/source-metadata?document_id='+encodeURIComponent(e.document_id||'')+'&chunk_id='+encodeURIComponent(e.chunk_id||''));}catch(error){meta={error:error.message};}
      const title=meta.title||e.title||e.doi||'文献原文';
      const doi=meta.doi||e.doi||'';
      const page=meta.page_start??e.page_start??null;
      const end=meta.page_end??e.page_end??page;
      const pageLabel=page?(page===end?'第 '+page+' 页':'第 '+page+'–'+end+' 页'):'页码尚未定位';
      const role=(meta.document_role||e.document_role)==='supplementary'?'补充材料（SI）':'论文正文/来源文件';
      const query='document_id='+encodeURIComponent(e.document_id||'')+'&chunk_id='+encodeURIComponent(e.chunk_id||'');
      const pdfUrl='/api/source-pdf?'+query+(page?'#page='+page+'&zoom=page-width':'#page=1&zoom=page-width');
      const links=(meta.pdf_available?'<a class="source-action" href="'+escape(pdfUrl)+'" target="_blank" rel="noopener">在新标签页打开 PDF</a>':'')+(doi?'<a class="source-action secondary" href="https://doi.org/'+escape(encodeURI(doi))+'" target="_blank" rel="noopener">打开 DOI</a>':'');
      const pdf=meta.pdf_available?'<iframe class="source-pdf" src="'+escape(pdfUrl)+'" title="'+escape(title)+' 原始 PDF"></iframe>':'<div class="source-empty">本地库中没有可直接显示的 PDF。仍可核对下方已保存的解析文本'+(doi?'，或通过 DOI 打开出版页面':'')+'。</div>';
      const extracted=escape(e.text_clean||e.text||'本次记录未保存这一段解析文本。');
      showSources(title,'<div class="source-meta"><span>'+escape(role)+'</span><span>'+escape(pageLabel)+'</span>'+(doi?'<span>DOI '+escape(doi)+'</span>':'')+'</div><div class="source-actions">'+links+'</div>'+pdf+'<details class="source-extracted"><summary>查看可复制的解析文本（可能存在缺字或排版误差）</summary><pre>'+extracted+'</pre></details>');
    }
    function openRelated(record){
      const sources=citedEvidence(record);
      if(!sources.length){showSources('相关文章与原文','<div class="source-empty">本次保存记录中没有可定位的文献来源。</div>');return;}
      showSources('相关文章与原文','<p class="source-help">以下按答案实际引用去重。点击论文后，在本侧栏核对原始 PDF 和对应页。</p><div class="related-source-list">'+sources.map((e,i)=>'<button class="related-source" data-related-index="'+i+'"><strong>'+escape(e.title||e.doi||'文献原文')+'</strong><span>'+(e.doi?'DOI '+escape(e.doi):escape(e.document_role||'来源文献'))+'</span></button>').join('')+'</div>');
      byId('sourceDrawerBody').querySelectorAll('[data-related-index]').forEach(button=>button.onclick=()=>openSource(sources[Number(button.dataset.relatedIndex)]));
    }
    byId('closeSourceDrawer').onclick=closeSources;
    sourceDrawer.querySelector('.source-drawer-backdrop').onclick=closeSources;
    function closeReader(){request++;closeSources();reader.hidden=true;document.body.classList.remove('reading-answer');if(dialogs.history.open===false)dialogs.history.showModal();window.scrollTo(0,returnScroll);}
    window.showRun = async (id, push=true) => {
      const ticket=++request;returnScroll=window.scrollY;
      for(const dialog of Object.values(dialogs))if(dialog.open)dialog.close();
      reader.hidden=false;document.body.classList.add('reading-answer');
      reader.innerHTML='<p role="status">正在读取已保存的答案…</p>';window.scrollTo(0,0);
      if(push){const url=new URL(location.href);url.searchParams.set('record',id);history.pushState({answerReader:true},'',url);}
      try{
        const r=await api('/api/answer-record?id='+encodeURIComponent(id));if(ticket!==request)return;currentRecord=r;
        reader.innerHTML='<nav class="reader-nav"><button id="readerBack" class="secondary">← 返回历史记录</button><span>科研问答 / 阅读</span></nav><header class="reader-title"><p class="reader-eyebrow">研究问答</p><h1>'+escape(r.question)+'</h1><p class="reader-date">'+escape(r.created_at)+' · 已保存的原始回答</p></header><article id="readerProse">'+window.renderScientificAnswer(r.answer?.error||r.answer?.text||'该记录未保存答案。',{question:r.question})+'</article><footer class="reader-actions"><button id="openRelatedSources">相关文章与原文</button><button id="copyAnswer" class="secondary">复制答案</button><button id="downloadAnswer" class="secondary">导出 Markdown</button><button id="followAnswer" class="secondary">继续追问</button></footer><details class="reader-details"><summary>查看系统核验说明</summary><p>文献原文与系统推断需分别判断；引用关联不代表结论已经实验验证。图谱路径、内部编号和完整调查日志不进入阅读正文。</p><a target="_blank" href="/api/answer-record?id='+encodeURIComponent(id)+'">打开完整审计记录</a></details><p id="readerNotice" role="status"></p>';
        if(r.answer?.output_status==='research_degraded'||r.answer?.error){const warning=document.createElement('p');warning.className='reader-limitation';warning.textContent='本次运行未完整完成，以下保留已有结果；请结合待核实条件阅读。';byId('readerProse').before(warning);}
        byId('readerBack').onclick=()=>{if(history.state?.answerReader)history.back();else{const u=new URL(location.href);u.searchParams.delete('record');history.replaceState(null,'',u);closeReader();}};
        byId('copyAnswer').onclick=async()=>{try{await navigator.clipboard.writeText(r.answer?.text||'');byId('readerNotice').textContent='已复制原始答案';}catch{byId('readerNotice').textContent='复制失败，请选择正文手动复制。';}};
        byId('openRelatedSources').onclick=()=>openRelated(r);
        byId('downloadAnswer').onclick=()=>{const url=URL.createObjectURL(new Blob([r.question+'\n\n'+(r.answer?.text||'')],{type:'text/markdown;charset=utf-8'}));const a=document.createElement('a');a.href=url;a.download='科研回答-'+r.id+'.md';a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);};
        byId('followAnswer').onclick=()=>{
          byId('query').value=r.question+'\n\n我的追问：';
          const savedMode = r.research || r.route === 'research_design' ? 'research_design' : r.answer?.task_mode;
          if(taskMode && [...taskMode.options].some(option=>option.value===savedMode)){
            taskMode.value=savedMode;taskMode.dispatchEvent(new Event('change'));
          }
          const u=new URL(location.href);u.searchParams.delete('record');history.pushState(null,'',u);
          closeReader();dialogs.history.close();byId('query').focus();
        };
      }catch(e){if(ticket===request){reader.textContent='答案读取失败：'+e.message;const b=document.createElement('button');b.textContent='返回历史记录';b.onclick=closeReader;reader.prepend(b);}}
    };
    addEventListener('popstate',()=>{const id=new URLSearchParams(location.search).get('record');if(id)window.showRun(id,false);else closeReader();});
    document.addEventListener('click',event=>{
      const overview=event.target.closest('[data-evidence-overview]');
      if(overview){event.preventDefault();openRelated(displayRecord());return;}
      const link=event.target.closest('[data-evidence-ref]');if(!link)return;
      const ref=link.dataset.evidenceRef;
      event.preventDefault();openSource(findEvidence(displayRecord(),ref));
    });
    const initial=new URLSearchParams(location.search).get('record');if(initial)window.showRun(initial,false);
  }
  const readingStyle=document.createElement('style');
  readingStyle.textContent=`
    body{background:#f7f8fa}.reading-answer>main:not(#answerReader){display:none!important}#answerReader[hidden]{display:none!important}
    #answerReader{max-width:860px;background:#fff;margin:24px auto 64px;padding:32px 54px;border:1px solid #e6e9ed;border-radius:14px;box-shadow:0 8px 30px #172c3806}
    .reader-nav{display:flex;align-items:center;justify-content:space-between;color:#7a858d;font-size:13px}.reader-nav button{background:#f1f4f5;color:#40565e;box-shadow:none;margin:0}.reader-title{margin:42px 0 32px;padding-bottom:24px;border-bottom:1px solid #edf0f2}.reader-eyebrow{font-size:12px;letter-spacing:.15em;color:#197379}.reader-title h1{font-size:27px;line-height:1.65;font-weight:650;margin:10px 0}.reader-date{font-size:12px;color:#859198}.section-note{margin:-4px 0 14px!important;color:#74838b;font-size:13px;line-height:1.7!important}
    #answerText,.record-prose{white-space:normal!important}.record-prose{font-size:16px!important;line-height:1.95!important;color:#2d3c45;letter-spacing:0!important;max-width:780px!important;margin:auto!important}.record-prose p{margin:0 0 18px;white-space:pre-line}.record-prose h2{font-size:23px;margin:34px 0 16px;line-height:1.6}.record-prose h3{font-size:19px;margin:28px 0 12px;line-height:1.6}.record-prose h4{font-size:17px;margin:24px 0 10px}.record-prose li{padding-left:4px;margin:8px 0}.record-prose ul,.record-prose ol{padding-left:26px}.record-prose strong{font-weight:650;color:#203c45}.record-prose hr{border:0;border-top:1px solid #e9edef;margin:28px 0}.record-prose a{color:#177781;text-decoration:underline;text-underline-offset:4px}.record-prose pre,.reader-details pre{white-space:pre-wrap;overflow-wrap:anywhere;background:#f6f8f9;padding:16px;border-radius:8px}.record-prose code{font-size:.9em}.answer-table{overflow-x:auto}.answer-table table{border-collapse:collapse;width:100%;font-size:14px}.answer-table th,.answer-table td{padding:12px;border-bottom:1px solid #e1e7ea;text-align:left;min-width:90px}.answer-table th{background:#f4f7f8}.citation-ref{display:inline;padding:0 3px;margin:0;background:none;color:#177781;box-shadow:none;font-size:12px;vertical-align:super;border:0}.reader-actions{display:flex;gap:10px;flex-wrap:wrap;margin:32px 0;padding-top:24px;border-top:1px solid #edf0f2}.reader-actions button{font-size:13px}.reader-details{font-size:14px;color:#5d6d76;margin:24px 0}.reader-details summary{cursor:pointer;padding:12px 0}.reader-details details{border-top:1px solid #edf0f2}.source-text{white-space:pre-wrap;line-height:1.8}.reader-details pre{max-height:480px;overflow:auto}
    #sourceDrawer[hidden]{display:none!important}#sourceDrawer{position:fixed;inset:0;z-index:10000;display:flex;justify-content:flex-end}.source-drawer-backdrop{position:absolute;inset:0;width:100%;height:100%;margin:0;border:0;border-radius:0;background:#132d3580;box-shadow:none}.source-drawer-panel{position:relative;width:min(760px,92vw);height:100%;background:#fff;box-shadow:-14px 0 38px #10262f2b;display:flex;flex-direction:column}.source-drawer-panel>header{display:flex;align-items:center;justify-content:space-between;gap:20px;padding:18px 22px;border-bottom:1px solid #e4e9ec}.source-drawer-panel>header small{color:#1b777e;letter-spacing:.12em}.source-drawer-panel>header h2{font-size:18px;line-height:1.5;margin:3px 0 0;max-width:620px}.source-drawer-panel>header button{font-size:25px;line-height:1;padding:7px 12px;margin:0}.source-drawer-panel #sourceDrawerBody{padding:18px 22px 28px;overflow:auto;min-height:0}.source-meta{display:flex;gap:8px;flex-wrap:wrap;margin-bottom:12px}.source-meta span{font-size:12px;color:#567078;background:#f0f5f5;border-radius:999px;padding:5px 9px}.source-actions{display:flex;gap:8px;flex-wrap:wrap;margin:10px 0 16px}.source-action{display:inline-block;border-radius:7px;padding:8px 12px;background:#177781;color:#fff;text-decoration:none;font-size:13px}.source-action.secondary{background:#edf3f4;color:#31545a}.source-pdf{width:100%;height:62vh;border:1px solid #dce4e7;border-radius:8px;background:#f5f7f8}.source-extracted{margin-top:16px;border-top:1px solid #e4eaec;padding-top:10px}.source-extracted summary{cursor:pointer;color:#4c666e;font-size:13px}.source-extracted pre{white-space:pre-wrap;overflow-wrap:anywhere;line-height:1.75;font-size:13px;background:#f6f8f9;padding:14px;border-radius:8px}.source-loading,.source-empty{padding:26px;border-radius:9px;background:#f5f7f8;color:#687980;line-height:1.8}.source-help{color:#65767d;font-size:13px}.related-source-list{display:grid;gap:9px}.related-source{display:block;width:100%;text-align:left;background:#fff;color:#263e45;border:1px solid #dfe7e9;box-shadow:none;padding:13px 15px}.related-source:hover{border-color:#2c8b91;background:#f8fbfb}.related-source strong,.related-source span{display:block}.related-source strong{font-size:14px;line-height:1.55}.related-source span{font-size:12px;color:#718188;margin-top:5px}
    #answer{max-width:860px;margin:24px auto;box-shadow:none;border:1px solid #e6e9ed;background:#fff}#answer:before{display:none}.module-toolbar{display:flex;flex-wrap:wrap;border:0}.module-button{font-size:12px;padding:7px 12px}.module-count,.workspace-note{display:none!important}.history-item>p:nth-of-type(2){display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;color:#73818a;font-size:13px}
    @media(max-width:650px){#answerReader{margin:0;padding:20px;border:0;border-radius:0}.reader-title{margin-top:28px}.reader-title h1{font-size:22px}.reader-nav span{display:none}.record-prose{font-size:15px!important}.record-prose h2{font-size:21px}.source-drawer-panel{width:100vw}.source-drawer-panel>header{padding:14px 16px}.source-drawer-panel #sourceDrawerBody{padding:14px 16px}.source-pdf{height:64vh}}
  `;document.head.append(readingStyle);
  for(const id of ['graphIntegration','answerMeta']){const node=byId(id);if(node){const fold=document.createElement('details');fold.className='reader-details';const summary=document.createElement('summary');summary.textContent=id==='graphIntegration'?'检索设置与图谱选项':'本次运行信息';node.before(fold);fold.append(summary,node);}}
  const observer = new MutationObserver(updateCounts);
  observer.observe(evidenceRoot,{childList:true,subtree:true});
  if (historyRoot) observer.observe(historyRoot,{childList:true,subtree:true});
  window.workbenchModulesReady = true;
})();
