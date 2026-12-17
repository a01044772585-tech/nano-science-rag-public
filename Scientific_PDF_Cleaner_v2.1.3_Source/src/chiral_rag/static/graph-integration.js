// Preserve the established Answer / Evidence / verifier pipeline.
(()=>{
 const q=document.getElementById('query');if(!q)return;
 const html=x=>String(x??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
 const box=document.createElement('div');box.id='graphIntegration';box.style.cssText='padding:12px;border:1px solid #9ebbb5;border-radius:8px;margin:12px 0';
 box.innerHTML='<label for="graphEnhanced"><input type="checkbox" id="graphEnhanced" checked> 图谱增强RAG</label> <button id="graphPreview" type="button">预览图谱证据（只检索，不生成答案）</button> <a href="http://127.0.0.1:8880/index.html" target="_blank" rel="noopener">打开图谱</a><div style="font-size:12px;margin:6px 0">复用RAG现有的中英文查询规划；图谱提供实体与检索路径，原文由RAG取回，随后沿用证据审核、答案生成和逐主张核验。取消勾选即使用原有RAG。</div><div id="graphTrace" aria-live="polite"></div>';
 q.parentNode.insertBefore(box,q);
 function show(trace,evidence=[]){const root=document.getElementById('graphTrace');if(!trace?.enabled){root.textContent='本次使用原有RAG。';return}
 const labels={ok:'图谱证据已取回',merged:'已合并并重排',fallback:'图谱不可用，已回退原有检索',no_match:'未匹配到实体，沿用原有检索',no_current_evidence:'没有通过原文定位核对的图谱证据'};
 const basis=x=>x==='question_name'?'问题名称匹配':x==='rag_translated_query_overlap'?'RAG中英文规划匹配':'检索原文关联';
 root.innerHTML=`<p><strong>${html(labels[trace.status]||trace.status)}</strong> · 匹配 ${trace.matched_entities?.length||0} 个实体 · 候选 ${trace.candidate_chunks||0} 个切块 · 最终入选 ${trace.selected_graph_chunks??'预览中尚未重排'}</p><div>${(trace.matched_entities||[]).map(x=>html(x.name)+'（'+html(basis(x.match_basis))+'）').join('；')}</div><details><summary>查看实体 → 原始记录 → RAG证据路径</summary><pre style="white-space:pre-wrap;overflow-wrap:anywhere;max-height:400px;overflow:auto">${html(JSON.stringify(trace,null,2))}</pre></details>`;
 if(evidence.length)root.insertAdjacentHTML('beforeend','<details><summary>图谱原文预览</summary>'+evidence.map(e=>`<p><b>${html(e.doi)} · ${html(e.chunk_id)}</b><br>${html(e.text_clean)}</p>`).join('')+'</details>');
 }
 const originalApi=api;
 api=async function(path,options){if(['/api/answer','/api/search'].includes(path)&&options?.body){const body=JSON.parse(options.body);body.graph_enhanced=document.getElementById('graphEnhanced').checked;options={...options,body:JSON.stringify(body)}}const result=await originalApi(path,options);if(['/api/answer','/api/search'].includes(path))show(result.graph_context||result.answer?.graph_context);return result};
 document.getElementById('graphPreview').onclick=async()=>{const b=document.getElementById('graphPreview');b.disabled=true;document.getElementById('graphTrace').textContent='正在调用RAG中英文查询规划并核对图谱路径…';try{const doi=document.getElementById('doiScope').value.trim();const d=await originalApi('/api/graph-preview',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q.value,doi,top_k:8})});show(d.graph_context,d.results||[]);if(d.query_plan?.fallback)document.getElementById('graphTrace').insertAdjacentHTML('afterbegin','<p style="color:#a65b00"><b>DeepSeek 查询规划暂不可用。</b>本次仅用原问题进行本地读图和原文检索；不代表已生成回答。</p>')}catch(e){document.getElementById('graphTrace').textContent='预览失败：'+e.message}finally{b.disabled=false}};
 const params=new URLSearchParams(location.search);if(params.get('question'))q.value=params.get('question');
 window.graphIntegrationReady=true;
})();
