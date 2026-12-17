// The main graph uses normalized relation objects. Repeated source events are
// retained as provenance members rather than parallel graph relations.
const P=D.projection, SOURCE_EVENTS=P.events, PE=P.normalized_relations;
const PAIR_GROUPS=new Map();
for(const relation of PE){
 if(relation.display_mode==='multi_endpoint')continue;
 const key=relation.source_entity_ids[0]+'|'+relation.target_entity_ids[0];
 if(!PAIR_GROUPS.has(key))PAIR_GROUPS.set(key,[]);
 PAIR_GROUPS.get(key).push(relation);
}
const LOADED_PROJECTION_VERSION=D.meta?.source_fingerprint||'unknown';
const anchorIds=(e,side)=>e[side+'_entity_ids'];
const endpointTitle=(e,side)=>anchorIds(e,side).map(id=>name(id)).join('、');
let projectionKind='all',projectionPage=0,focusEntity=null;
let qaQuestion='',qaWorkflow='parallel',qaDoi='',qaResult=null,qaBusy=false;
tabs.unshift(['projection','实体主图']);
const oldRender=render;
render=function(){
 if(tab!=='projection'){oldRender();return}
 $('tabs').innerHTML=tabs.map(([id,label])=>`<button data-tab="${id}" class="${tab===id?'active':''}">${label}</button>`).join('');
 const ragQuestion=focusEntity?`请结合图谱关系和原文证据说明：${name(focusEntity)}`:'请结合图谱关系和原文证据回答我的科研问题';
 $('content').innerHTML=`<h2>${P.entities.toLocaleString()} 个规范实体 · ${P.normalized_relation_count.toLocaleString()} 条归一化关系</h2><p>重复来源已汇总到对应关系中，原始记录和证据仍可在关系详情中追溯。</p><div class="row"><button id="allEntities">查看全图 / 清除实体筛选</button><button id="focusCurrent">定位当前实体</button><a href="http://127.0.0.1:8765/retrieval?question=${encodeURIComponent(ragQuestion)}">在完整科研 RAG 中打开</a><a href="/entity_tsne.html">t-SNE 聚类视图</a><a href="http://127.0.0.1:8880/index.html">原始结构图</a></div><section style="border:1px solid #31506d;border-radius:12px;padding:14px;margin:14px 0;background:#13283b"><h2 style="margin-top:0">图谱 × RAG 协同问答</h2><p class="muted">并联：普通 RAG 回答与图谱路径独立运行、并排展示；串联：图谱候选先并入证据池，再经过 RAG 审计、生成和逐主张核验。</p><textarea id="qaQuestion" rows="3" style="width:100%;box-sizing:border-box" placeholder="例如：L-cysteine 与 D-cysteine 对金纳米颗粒手性及光谱有什么不同？">${esc(qaQuestion)}</textarea><div class="row" style="margin-top:8px"><select id="qaWorkflow"><option value="parallel" ${qaWorkflow==='parallel'?'selected':''}>并联：RAG 答案 + 独立图谱路径</option><option value="serial" ${qaWorkflow==='serial'?'selected':''}>串联：图谱 → RAG 原文 → 核验答案</option></select><input id="qaDoi" value="${esc(qaDoi)}" placeholder="可选 DOI 限定"><button id="qaUseEntity" ${focusEntity?'':'disabled'}>填入当前实体</button><button id="qaAsk" ${qaBusy?'disabled':''}>${qaBusy?'正在取证并回答…':'开始协同回答'}</button></div><div id="qaResult">${qaResultHTML()}</div></section><canvas id="entityCanvas" style="width:100%;height:510px;background:#101f30;border-radius:10px;margin:12px 0;touch-action:none"></canvas><p id="projectionStatus" class="muted"></p><div class="row"><button data-projection-kind="all" class="active">全部归一化关系 ${P.normalized_relation_count.toLocaleString()}</button></div><p class="muted">归一化键：规范端点集合＋关系类型。点击关系可查看全部来源事件、记录和论文。</p><div id="projectionList"></div><div id="projectionPages"></div>`;
 $('allEntities').onclick=()=>{focusEntity=null;projectionPage=0;projectionRows();drawProjection()};
 $('focusCurrent').onclick=()=>{focusEntity=selected;projectionPage=0;projectionRows();drawProjection()};
 $('qaQuestion').oninput=e=>qaQuestion=e.target.value;
 $('qaWorkflow').onchange=e=>qaWorkflow=e.target.value;
 $('qaDoi').oninput=e=>qaDoi=e.target.value;
 $('qaUseEntity').onclick=()=>{$('qaQuestion').value=qaQuestion=`请结合图谱关系和原文证据说明：${name(focusEntity)}`};
 $('qaAsk').onclick=askGraphRag;
 $('qaAsk').insertAdjacentHTML('afterend','<button id="qaRead">检查读图（不调用模型）</button>');
 $('qaRead').onclick=checkGraphReader;
 projectionRows();setupProjectionCanvas();
};
function qaResultHTML(){
 if(qaBusy)return '<p class="muted">正在运行实体匹配、图谱遍历、RAG 原文检索和答案核验，请稍候…</p>';
 if(!qaResult)return '<p class="muted">答案、引用证据、图谱命中实体和路径会显示在这里。</p>';
 if(qaResult.error)return `<p style="color:#ff9d9d">${esc(qaResult.error)}</p>`;
 const g=qaResult.graph_context||{},matched=(g.matched_entities||[]).map(x=>x.name).join('、')||'未命中规范实体';
 if(qaResult.reader_only)return `<h3>读图检查：${esc(g.status||'unknown')}</h3><p>${esc(g.message||'')} ${esc(g.reason||'')}</p><p>匹配实体：${esc(matched)} · 已核对原文切块 ${(qaResult.results||[]).length} 条</p><p class="muted">${esc(qaResult.translation_note||'')}</p><details><summary>查看读图提示词 / 协议</summary><pre style="white-space:pre-wrap">${esc(g.reader_prompt||'读图服务未返回协议')}</pre></details><details><summary>查看原始路径与原文</summary>${pretty({paths:g.paths,results:qaResult.results})}</details>`;
 const claims=qaResult.verification?.claims||[],supported=claims.filter(x=>x.verdict==='supported').length;
 const evidence=(qaResult.evidence||[]).map((e,i)=>`<details><summary>E${i+1} · ${esc(e.doi||'无 DOI')} · ${esc(e.title||e.context_title||'原文证据')}${e.graph_provenance?' · 图谱命中':''}</summary><p>${esc(e.text_clean||'')}</p></details>`).join('');
 const paths=(g.paths||[]).slice(0,8).map(p=>`<li>${esc(p.chunk_id)} · ${(p.provenance||[]).reduce((n,x)=>n+(x.event_path||[]).length,0)} 跳关系路径</li>`).join('');
 const parallel=(qaResult.graph_results||[]).slice(0,5).map(e=>`<details><summary>${esc(e.doi||'无 DOI')} · ${esc(e.chunk_id)}</summary><p>${esc(e.text_clean||'')}</p></details>`).join('');
 return `<div style="margin-top:12px"><p><b>${qaResult.workflow==='parallel'?'并联结果':'串联结果'}</b> · 图谱实体：${esc(matched)} · 图谱候选 ${g.candidate_chunks||0} 条 · 最终证据 ${(qaResult.evidence||[]).length} 条 · 主张核验 ${supported}/${claims.length}${qaResult.released?' · 已通过发布门槛':' · 临时证据稿'}</p><div style="white-space:pre-wrap;line-height:1.65">${esc(qaResult.answer||'没有生成答案')}</div>${evidence?`<h3>RAG 引用证据</h3>${evidence}`:''}${paths?`<h3>图谱检索路径</h3><ul>${paths}</ul>`:''}${qaResult.workflow==='parallel'&&parallel?`<h3>独立图谱分支原文</h3><p class="muted">这部分与普通 RAG 答案并联展示，没有被悄悄混入答案。</p>${parallel}`:''}</div>`;
}
async function checkGraphReader(){
 const question=$('qaQuestion').value.trim();
 if(!question){qaResult={error:'请输入实体名称或问题；纯读图诊断不调用翻译模型，可先用 L-cysteine 测试。'};$('qaResult').innerHTML=qaResultHTML();return}
 const control=$('qaRead');control.disabled=true;control.textContent='正在检查…';
 try{
  const session=await fetch('/api/session').then(r=>r.json());
  const response=await fetch('/api/graph-read',{method:'POST',headers:{'Content-Type':'application/json','X-Upload-Token':session.token},body:JSON.stringify({question,doi:$('qaDoi').value.trim(),top_k:8})});
  const data=await response.json();if(!response.ok)throw Error(data.error||`HTTP ${response.status}`);qaResult=data;
 }catch(error){qaResult={error:error.message||String(error)}}finally{control.disabled=false;control.textContent='检查读图（不调用模型）';if($('qaResult'))$('qaResult').innerHTML=qaResultHTML()}
}
async function askGraphRag(){
 qaQuestion=$('qaQuestion').value.trim();qaWorkflow=$('qaWorkflow').value;qaDoi=$('qaDoi').value.trim();
 if(!qaQuestion){qaResult={error:'请先输入科研问题。'};$('qaResult').innerHTML=qaResultHTML();return}
 qaBusy=true;$('qaAsk').disabled=true;$('qaAsk').textContent='正在取证并回答…';$('qaResult').innerHTML=qaResultHTML();
 try{
  const session=await fetch('/api/session').then(r=>r.json());
  const response=await fetch('/api/ask',{method:'POST',headers:{'Content-Type':'application/json','X-Upload-Token':session.token},body:JSON.stringify({question:qaQuestion,workflow:qaWorkflow,doi:qaDoi,profile:'fast',top_k:8})});
  const data=await response.json();if(!response.ok)throw Error(data.error||`HTTP ${response.status}`);qaResult=data;
 }catch(error){qaResult={error:error.message||String(error)}}finally{qaBusy=false;$('qaAsk').disabled=false;$('qaAsk').textContent='开始协同回答';$('qaResult').innerHTML=qaResultHTML()}
}
function projectionRows(){
 const list=PE.filter(e=>!focusEntity||[...anchorIds(e,'source'),...anchorIds(e,'target')].includes(focusEntity));
 $('projectionList').innerHTML=list.slice(projectionPage*25,(projectionPage+1)*25).map(e=>`<div class="item"><button data-projection-relation="${esc(e.relation_id)}">${esc(e.relation)}</button><p>${esc(endpointTitle(e,'source'))} → ${esc(endpointTitle(e,'target'))}</p><p class="muted">汇总 ${e.member_count.toLocaleString()} 条来源事件 · ${e.dois.length.toLocaleString()} 篇论文</p><div class="id">${esc(e.relation_id)}</div></div>`).join('')||'<p>此范围没有关系。</p>';
 $('projectionPages').innerHTML=`<div class="pages"><button data-projection-page="${projectionPage-1}" ${projectionPage===0?'disabled':''}>上一页</button>${projectionPage+1} / ${Math.max(1,Math.ceil(list.length/25))} · ${list.length} 条<button data-projection-page="${projectionPage+1}" ${(projectionPage+1)*25>=list.length?'disabled':''}>下一页</button></div>`;
}
let pc,ctxp,positions=new Map(),zoom=1,panX=0,panY=0,drag=null;
let projectionFastMode=false,projectionDrawQueued=false,projectionSettleTimer=null;
function scheduleProjectionDraw(fast=false){
 if(fast){
  projectionFastMode=true;clearTimeout(projectionSettleTimer);
  projectionSettleTimer=setTimeout(()=>{projectionFastMode=false;scheduleProjectionDraw(false)},90);
 }
 if(projectionDrawQueued)return;
 projectionDrawQueued=true;
 requestAnimationFrame(()=>{projectionDrawQueued=false;drawProjection()});
}
function setupProjectionCanvas(){
 pc=$('entityCanvas');const width=pc.clientWidth;pc.width=width*devicePixelRatio;pc.height=510*devicePixelRatio;ctxp=pc.getContext('2d');ctxp.setTransform(devicePixelRatio,0,0,devicePixelRatio,0,0);
 const roots=cats.filter(c=>!c.parent),groups=new Map();for(const e of D.entities){const root=e.category.split('/')[0];if(!groups.has(root))groups.set(root,[]);groups.get(root).push(e)}
 positions=new Map();roots.forEach((root,i)=>{const a=i/roots.length*Math.PI*2,cx=width/2+Math.cos(a)*width*.31,cy=255+Math.sin(a)*155;const arr=groups.get(root.id)||[];arr.forEach((e,j)=>{const angle=j*2.399963,r=Math.sqrt((j+.5)/arr.length)*Math.min(width*.115,72);positions.set(e.id,{x:cx+Math.cos(angle)*r,y:cy+Math.sin(angle)*r})})});
 zoom=1;panX=panY=0;
 pc.onwheel=e=>{e.preventDefault();const before=zoom;zoom=Math.min(10,Math.max(.5,zoom*Math.exp(-e.deltaY*.001)));panX=e.offsetX-(e.offsetX-panX)*zoom/before;panY=e.offsetY-(e.offsetY-panY)*zoom/before;scheduleProjectionDraw(true)};
 pc.onpointerdown=e=>{drag={x:e.offsetX,y:e.offsetY,sx:e.offsetX,sy:e.offsetY};pc.setPointerCapture(e.pointerId)};
 pc.onpointermove=e=>{if(drag){panX+=e.offsetX-drag.x;panY+=e.offsetY-drag.y;drag.x=e.offsetX;drag.y=e.offsetY;scheduleProjectionDraw(true)}};
 pc.onpointerup=e=>{if(drag&&Math.hypot(e.offsetX-drag.sx,e.offsetY-drag.sy)<5){let id=null,dist=10;for(const [k,p] of positions){const v=Math.hypot(p.x*zoom+panX-e.offsetX,p.y*zoom+panY-e.offsetY);if(v<dist){dist=v;id=k}}if(id){focusEntity=id;selected=id;projectionPage=0;projectionRows()}}drag=null;projectionFastMode=false;clearTimeout(projectionSettleTimer);drawProjection()};drawProjection();
}
function drawProjection(){
 if(!ctxp||!pc?.isConnected)return;const w=pc.clientWidth;ctxp.clearRect(0,0,w,510);let drawn=0;
 for(const e of PE){if(e.display_mode!=='multi_endpoint')continue;
  const active=focusEntity&&[...anchorIds(e,'source'),...anchorIds(e,'target')].includes(focusEntity);
  if(projectionFastMode&&!active)continue;
  const sides=['source','target'].map(side=>anchorIds(e,side).map(id=>({id,p:positions.get(id)})));
  if(sides.some(s=>!s.length||s.some(x=>!x.p)))throw Error('Missing context endpoint');
  const centers=sides.map(s=>({x:s.reduce((a,b)=>a+b.p.x,0)/s.length*zoom+panX,y:s.reduce((a,b)=>a+b.p.y,0)/s.length*zoom+panY}));
  const jitter=(parseInt(e.relation_id.slice(-4),16)%23-11)*.35;centers[0].x+=jitter;centers[1].y+=jitter;
  ctxp.strokeStyle=active?'#edbb5b99':'#ad99ce18';ctxp.lineWidth=active?1:.45;ctxp.beginPath();
  for(let side=0;side<2;side++)for(const a of sides[side]){ctxp.moveTo(a.p.x*zoom+panX,a.p.y*zoom+panY);ctxp.lineTo(centers[side].x,centers[side].y)}
  const a=centers[0],b=centers[1];ctxp.moveTo(a.x,a.y);if(Math.hypot(a.x-b.x,a.y-b.y)<3){ctxp.arc(a.x+5,a.y-5,7+jitter*.2,0,Math.PI*2)}else{ctxp.lineTo(b.x,b.y)}ctxp.stroke();drawn++;
 }
 for(const arr of PAIR_GROUPS.values())arr.forEach((e,i)=>{const source=e.source_entity_ids[0],target=e.target_entity_ids[0],a=positions.get(source),b=positions.get(target);if(!a||!b)throw Error('Missing canonical endpoint');const active=focusEntity&&(source===focusEntity||target===focusEntity);if(projectionFastMode&&!active)return;const x=a.x*zoom+panX,y=a.y*zoom+panY,xx=b.x*zoom+panX,yy=b.y*zoom+panY;ctxp.strokeStyle=active?'#ffdd76':e.display_mode==='same_entity'?'#61c5b03b':'#84afd270';ctxp.lineWidth=active?1.5:.6;ctxp.beginPath();if(e.display_mode==='same_entity'){const r=3+Math.sqrt(i+1)*1.6;ctxp.arc(x+r,y-r,r,0,Math.PI*2)}else{const dx=xx-x,dy=yy-y,len=Math.hypot(dx,dy)||1,off=(i-(arr.length-1)/2)*5,cx=(x+xx)/2-dy/len*off,cy=(y+yy)/2+dx/len*off;ctxp.moveTo(x,y);ctxp.quadraticCurveTo(cx,cy,xx,yy)}ctxp.stroke();drawn++});
 for(const [id,p] of positions){ctxp.fillStyle=id===focusEntity?'#fff':'#71d8ca';ctxp.beginPath();ctxp.arc(p.x*zoom+panX,p.y*zoom+panY,id===focusEntity?5:2.2,0,Math.PI*2);ctxp.fill();if(id===focusEntity){ctxp.fillStyle='#fff';ctxp.font='12px sans-serif';ctxp.fillText(name(id),p.x*zoom+panX+7,p.y*zoom+panY-8)}}
 $('projectionStatus').innerHTML=projectionFastMode?`正在平移 / 缩放：仅绘制当前实体关系，松开后恢复全部连线。`:`当前画布 ${positions.size.toLocaleString()} 个实体 · ${drawn.toLocaleString()} / ${P.normalized_relation_count.toLocaleString()} 条归一化关系已绘制。${focusEntity?button(focusEntity,'打开当前实体完整卡片','entity'):''}`;
 if(!projectionFastMode)window.projectionAudit={nodes:positions.size,drawn,normalized_relations:PE.length,source_events:P.event_count,aggregated_duplicates:P.duplicate_event_count,lost:P.normalized_relation_count-drawn};
}
document.addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;if(b.dataset.projectionKind){projectionKind=b.dataset.projectionKind;projectionPage=0;render()}else if(b.dataset.projectionPage!==undefined){projectionPage=+b.dataset.projectionPage;projectionRows()}else if(b.dataset.projectionRelation){const x=PE.find(x=>x.relation_id===b.dataset.projectionRelation);modal('<h2>归一化关系 · '+esc(x.relation)+'</h2><p>'+esc(endpointTitle(x,'source'))+' → '+esc(endpointTitle(x,'target'))+'</p><p>汇总 '+x.member_count.toLocaleString()+' 条来源事件；每条来源记录和证据仍可独立追溯。</p>'+pretty(x)+section('来源事件编号',x.member_event_ids)+section('来源记录',x.source_record_ids))}});
// Event identifiers and record identifiers are different namespaces.
const sourceEventIndex=new Map(D.relation_events.map(x=>[x.event_id,x]));
const originalRecordHTML=recordHTML;
recordHTML=function(id){const event=sourceEventIndex.get(id);return event?'<h2>原始关系事件</h2>'+pretty(event)+button(event.source_record_id,'查看来源记录'):originalRecordHTML(id)};
const baseQaResultHTML=qaResultHTML;
qaResultHTML=function(){const html=baseQaResultHTML(),g=qaResult?.graph_context;return g?.status==='fallback'&&!qaResult.reader_only?`<p style="color:#ffbd80">图谱分支异常：${esc(g.message||g.reason||'未知原因')}；未将空图谱冒充正常结果。</p>`+html:html};
function graphUpdateBanner(message,ready=false){
 let banner=document.getElementById('graphUpdateBanner');
 if(!banner){banner=document.createElement('div');banner.id='graphUpdateBanner';banner.style.cssText='position:fixed;right:18px;bottom:18px;z-index:1000;max-width:420px;padding:13px 15px;border-radius:10px;background:#122f40;color:#fff;box-shadow:0 12px 34px #10263655;font:13px/1.55 Segoe UI,Microsoft YaHei,sans-serif';document.body.appendChild(banner)}
 banner.innerHTML=`${esc(message)}${ready?' <button id="loadGraphUpdate" style="margin-left:8px">载入新实体</button>':''}`;
 if(ready)document.getElementById('loadGraphUpdate').onclick=()=>location.reload();
}
async function checkGraphUpdate(){
 try{
  const response=await fetch('/api/health',{cache:'no-store'});if(!response.ok)return;
  const state=(await response.json()).snapshot_refresh||{};
  if(!state.projection_version||state.projection_version==='unknown')return;
  if(state.projection_version===LOADED_PROJECTION_VERSION){document.getElementById('graphUpdateBanner')?.remove();return}
  if(state.state==='refreshing'||state.snapshot_version!==state.projection_version){graphUpdateBanner('检测到新增实体，正在后台生成安全快照；当前页面可以继续使用。');return}
  if(state.snapshot_version===state.projection_version)graphUpdateBanner('新增实体已经准备好，当前操作不会中断。',true);
 }catch(_error){}
}
checkGraphUpdate();setInterval(checkGraphUpdate,5000);
$('stats').innerHTML=[[P.entities,'规范实体节点'],[P.normalized_relation_count,'归一化关系']].map(([v,k])=>`<div><b>${v.toLocaleString()}</b>${k}</div>`).join('');
tab='projection';render();window.projectionReady=true;
