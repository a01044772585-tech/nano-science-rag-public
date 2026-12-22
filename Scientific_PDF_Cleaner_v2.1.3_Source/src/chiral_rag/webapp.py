from __future__ import annotations

import json
import hashlib
import subprocess
import threading
import time
import urllib.parse
import uuid
from contextvars import ContextVar
import webbrowser
import urllib.request
from .runtime_audit import VERSION, runtime_status, deepseek_open, network_route
from dataclasses import replace
from collections import Counter
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .adaptive_multihop import load_config
from .agentic_llm import audit_evidence, plan_question, prompt_manifest as agent_prompt_manifest
from .agentic_pipeline import run_agentic_rag
from .answer_execution import RequestTimings
from .request_reuse import request_scoped, reuse_summary
from .route_packets import build_route_packets, check_route_boundaries
from .claim_verifier import qautoeval_metrics
from .generator import (
    API_KEY_ENV,
    BASE_URL_ENV,
    DEFAULT_BASE_URL,
    GENERATION_PROFILES,
    env_value,
    generate_answer,
    save_env_value,
)
from .nano_prompt import active_system_prompt, prompt_manifest
from .prompt_family import prompt_family_manifest
from .synthesis_extraction import SYNTHESIS_PROMPT_ID, compliance_scores
from .synthesis_extraction import active_synthesis_instructions
from .retrieval_engine_v2 import RETRIEVAL_MODES, retrieve
from .hierarchical_retrieval import PaperIndex, load_paper_profiles, retrieve_hierarchical
from .retrieval_models import (
    DEFAULT_EMBEDDING_MODEL,
    DEFAULT_RERANKER_MODEL,
    CrossEncoderReranker,
    load_embedder,
)
from .retrieval_pipeline import build_retrieval_index
from .decision_assessment import (
    API_KEY_ENV as DECISION_API_KEY_ENV,
    BASE_URL_ENV as DECISION_BASE_URL_ENV,
    DEFAULT_BASE_URL as DECISION_DEFAULT_BASE_URL,
    DEFAULT_MODEL as DECISION_DEFAULT_MODEL,
    MODEL_ENV as DECISION_MODEL_ENV,
    WORKSPACE_ID_ENV as DECISION_WORKSPACE_ID_ENV,
    assess_answer_with_decision_model,
    decision_endpoint,
)
from .nano_prompt import infer_nano_task
from .retrieval_store import (
    archive_document, connect_retrieval, database_browser, document_catalog,
    pair_supplementary_document, retrieval_status,
)
from .generation_scheduler import shared_generation_scheduler
from .research_cache import ResearchArtifactCache
from .scheduler_evaluation import effective_scheduler_mode, load_scheduler_gate


PROJECT_ROOT = Path(__file__).resolve().parents[2]
STAGE1_ROOT = PROJECT_ROOT / "data" / "stage1"
DB_PATH = PROJECT_ROOT / "data" / "retrieval" / "scientific_rag.sqlite"
MODEL_CACHE = PROJECT_ROOT / ".retrieval-models"
ENV_PATH = PROJECT_ROOT / ".env"
PDF_UPLOAD_ROOT = PROJECT_ROOT / "data" / "pdfs"
IMPORT_SCRIPT = PROJECT_ROOT / "一键PDF到检索.ps1"
MAX_PDF_BYTES = 300 * 1024 * 1024
ANSWER_HISTORY_PATH = PROJECT_ROOT / "data" / "retrieval" / "answer_history.jsonl"
MULTIHOP_CONFIG_PATH = PROJECT_ROOT / "data" / "eval" / "multihop_thresholds.json"
GRAPH_ENHANCED = ContextVar('graph_enhanced', default=False)
EXPERT_GOLD_RELATIVE_PATH = Path("data/expert_review/expert_gold.jsonl")
COMPLEX_SYNTHESIS_SET_PATH = PROJECT_ROOT / "data" / "eval" / "complex_synthesis_design_v1.jsonl"
COMPLEX_SYNTHESIS_STATUS_PATH = PROJECT_ROOT / "data" / "evaluation_runs" / "complex_synthesis_design_latest.json"
RESEARCH_QUALITY_GATE_PATH = PROJECT_ROOT / "data" / "evaluation_runs" / "research_dual_drive_latest.json"
RESEARCH_SCHEDULER_GATE_PATH = PROJECT_ROOT / "data" / "evaluation_runs" / "research_scheduler_gate.json"
RESEARCH_SCHEDULER_ADVICE_PATH = PROJECT_ROOT / "data" / "evaluation_runs" / "research_scheduler_advice.jsonl"
RESEARCH_ARTIFACT_CACHE_PATH = PROJECT_ROOT / "data" / "retrieval" / "research_cache.sqlite"
_RESEARCH_ARTIFACT_CACHE = ResearchArtifactCache(RESEARCH_ARTIFACT_CACHE_PATH)
# Broader independent candidate pools for the expanded literature database;
# the cross encoder still removes weak matches before evidence reaches the LLM.
BM25_CANDIDATES = 160
DENSE_CANDIDATES = 160
RRF_RERANK_CANDIDATES = 100
DEFAULT_EVIDENCE_TOP_K = 12
COMPLEX_SYNTHESIS_EVIDENCE_TOP_K = 12
COMPLEX_SYNTHESIS_MAX_EVIDENCE = 96
COMPLEX_SYNTHESIS_REPAIR_TOP_K = 8
_MODEL_LOCK = threading.Lock()
_MODEL_CACHE: dict[str, object] = {}
_IMPORT_LOCK = threading.Lock()
_ANSWER_HISTORY_LOCK = threading.Lock()
_RESEARCH_ADVICE_LOCK = threading.Lock()
_IMPORT_TASK: dict[str, object] = {
    "id": None, "status": "idle", "phase": "等待导入", "progress": 0,
    "filename": None, "logs": [], "error": None,
}


INDEX_HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>纳米科学RAG</title>
<style>
:root{--ink:#17242c;--muted:#64747d;--blue:#176d75;--line:#d8e2e3;--paper:#fff;--bg:#edf3f2}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:Arial,"Microsoft YaHei",sans-serif}
main{max-width:1160px;margin:28px auto;padding:0 18px}.hero{background:linear-gradient(130deg,#163943,#16636b);color:#fff;border-radius:18px;padding:25px 30px}
.hero h1{margin:0 0 8px;font-size:27px}.hero p{margin:0;opacity:.91;line-height:1.65}.grid{display:grid;grid-template-columns:360px 1fr;gap:16px;margin-top:16px}
.card{background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:19px;box-shadow:0 2px 9px #12303c0a}.wide{grid-column:1/-1}
h2{font-size:18px;margin:0 0 13px}label{display:block;color:var(--muted);font-size:13px;margin:10px 0 6px}input,select,textarea,button{font:inherit}
select,textarea,input[type=text],input[type=number],input[type=password],input[type=file]{width:100%;border:1px solid #bdcbce;border-radius:9px;background:#fff;padding:10px}textarea{min-height:96px;resize:vertical}
button,.button{display:inline-block;border:0;border-radius:9px;background:var(--blue);color:#fff;padding:10px 15px;cursor:pointer;margin-top:11px;text-decoration:none}button.secondary,.button.secondary{background:#546970}button:disabled{opacity:.5;cursor:wait}
.status{font-size:13px;color:var(--muted);white-space:pre-wrap;line-height:1.6;margin-top:10px}.hint{font-size:12px;color:var(--muted);line-height:1.55}.controls{display:grid;grid-template-columns:2fr 1fr;gap:12px}
.result{border-top:1px solid var(--line);margin-top:14px;padding-top:14px}.result h3{font-size:15px;margin:0 0 6px}.meta,.scores{color:var(--muted);font-size:12px;line-height:1.5}.scores{color:#536d72}.result p{white-space:pre-wrap;line-height:1.68;margin:8px 0}.rank{display:inline-block;background:#e2f0ef;color:#155e65;border-radius:5px;padding:2px 6px;margin-right:6px}
.answer{display:none;margin-top:15px;border:1px solid #b8d8d6;border-left:5px solid var(--blue);background:#f6fbfa;border-radius:10px;padding:17px}.answer.insufficient{border-color:#e0c28f;border-left-color:#b5761e;background:#fffaf1}.answer-text{white-space:pre-wrap;line-height:1.8}.answer-meta{margin-top:12px;color:var(--muted);font-size:12px}.key-row{display:grid;grid-template-columns:1fr auto;gap:9px;align-items:end}.key-row button{margin:0}.badge{display:inline-block;border-radius:999px;padding:3px 8px;background:#e2f0ef;color:#155e65;font-size:12px}
.steps{display:flex;gap:8px;flex-wrap:wrap;margin-top:13px}.step{background:#ffffff1c;border:1px solid #ffffff35;border-radius:999px;padding:5px 10px;font-size:12px}.progress{height:10px;background:#e2e9e8;border-radius:99px;overflow:hidden;margin-top:12px}.progress>div{height:100%;width:0;background:linear-gradient(90deg,#1c8990,#58b2a6);transition:width .3s}.task-log{max-height:190px;overflow:auto;background:#f7faf9;border-radius:9px;padding:10px;margin-top:10px;white-space:pre-wrap;font:12px/1.55 Consolas,"Microsoft YaHei",sans-serif;color:#4c6066}.ready{color:#176d75}.bad{color:#a24832}.section-number{display:inline-grid;place-items:center;width:25px;height:25px;border-radius:50%;background:#e2f0ef;color:#155e65;margin-right:7px;font-size:13px}
.history-item{border-top:1px solid var(--line);padding:15px 0}.history-item:first-child{border-top:0}.history-question{font-weight:700;line-height:1.5}.history-answer{white-space:pre-wrap;line-height:1.65;margin:9px 0}.history-meta{font-size:12px;color:var(--muted);line-height:1.55}.history-ok{color:#176d75}.history-no{color:#a26616}.history-invalid{color:#a24832}
.doc-toolbar{display:flex;gap:9px;align-items:center;flex-wrap:wrap}.doc-toolbar input{width:min(420px,100%);border:1px solid #bdcbce;border-radius:9px;padding:10px}.doc-list{margin-top:12px;display:grid;gap:9px}.doc-row{border:1px solid var(--line);border-radius:10px;padding:12px;display:grid;grid-template-columns:minmax(0,1fr) minmax(250px,.7fr);gap:12px;align-items:center}.doc-title{font-weight:700;line-height:1.45}.doc-meta{font-size:12px;color:var(--muted);line-height:1.55;margin-top:4px}.doc-pair{display:flex;gap:7px;align-items:center}.doc-pair select{min-width:0}.doc-pair button{margin:0;white-space:nowrap}.badge.warn{background:#fff0d8;color:#995b00}.badge.manual{background:#e8e7fa;color:#4d4596}
.doc-panel{padding:0;overflow:hidden}.doc-panel>summary{list-style:none;cursor:pointer;padding:22px;display:flex;align-items:center;justify-content:space-between;gap:16px}.doc-panel>summary::-webkit-details-marker{display:none}.doc-panel>summary h2{margin:0}.doc-summary{font-size:13px;color:var(--muted);font-weight:500}.doc-panel>summary:after{content:'展开';color:var(--blue);font-size:13px}.doc-panel[open]>summary:after{content:'收起'}.doc-panel[open]>summary{border-bottom:1px solid var(--line)}.doc-panel-body{padding:18px 22px 22px}
.eval-banner{border-left:5px solid #b5761e;background:#fffaf1;padding:12px 14px;border-radius:8px;margin-bottom:14px;font-size:13px;line-height:1.65}.four-grid,.metric-grid{display:grid;gap:10px}.four-grid{grid-template-columns:repeat(4,1fr)}.metric-grid{grid-template-columns:repeat(4,1fr);margin-top:12px}.metric-tile{border:1px solid var(--line);border-radius:10px;padding:13px;background:#fbfdfc}.metric-tile.cell{border-top:4px solid var(--blue)}.metric-label{font-size:12px;color:var(--muted);line-height:1.45}.metric-value{font-size:25px;font-weight:800;margin:5px 0;color:#153f47}.metric-formula{font:12px/1.5 Consolas,"Microsoft YaHei",sans-serif;color:#536d72}.metric-note{margin-top:13px;font-size:12px;color:var(--muted);line-height:1.65}.metric-alert{color:#a24832;font-weight:700}.metric-good{color:#176d75;font-weight:700}
.complex-case{border-top:1px solid var(--line);padding:14px 0}.complex-case:first-child{border-top:0}.complex-q{font-weight:700;line-height:1.65}.complex-status{font-size:12px;color:var(--muted);line-height:1.6;margin-top:6px}.complex-case button{margin:8px 0 0;padding:7px 11px}
.retrieval-trace{display:none;margin-top:14px;border:1px solid #bfd6d8;border-left:5px solid #176d75;background:#f6fbfa;border-radius:10px;padding:14px;line-height:1.65}.trace-title{font-weight:800;margin-bottom:7px}.trace-note{font-size:12px;color:var(--muted);margin-top:8px}
.audit-table-wrap{overflow:auto;max-height:560px;margin-top:10px;border:1px solid var(--line);border-radius:8px;background:#fff}.audit-table{border-collapse:collapse;min-width:1150px;width:100%;font-size:12px}.audit-table th{position:sticky;top:0;background:#234d59;color:#fff;text-align:left;padding:8px}.audit-table td{padding:8px;border-bottom:1px solid #e4eded;vertical-align:top;line-height:1.45}.audit-table .selected_final_evidence{background:#e8f5f1}.audit-table .reranked_not_selected{background:#f6f8fb}.audit-table .not_reranked,.audit-table .not_selected{background:#fff}.audit-json{max-height:420px;overflow:auto;white-space:pre-wrap;background:#fff;border:1px solid var(--line);padding:10px;border-radius:8px;font:12px/1.5 Consolas,"Microsoft YaHei",sans-serif}
.chunk-link,.evidence-link{color:#0d6670;font-weight:700;text-decoration:underline;text-underline-offset:2px}.evidence-nav{margin:10px 0;padding:9px;background:#eaf4f3;border-radius:8px;line-height:2}
@media(max-width:780px){.grid{grid-template-columns:1fr}.wide{grid-column:auto}.controls{grid-template-columns:1fr}}
@media(max-width:780px){.doc-row{grid-template-columns:1fr}.doc-pair{align-items:stretch;flex-direction:column}.four-grid,.metric-grid{grid-template-columns:1fr 1fr}}
</style></head><body><main>
<section class="hero"><h1>纳米科学RAG</h1><a href="/spectra" style="position:relative;z-index:3;margin-left:24px;color:white">光谱提取与检索 ↗</a></section>
<section class="grid">
<div class="card wide"><h2>终审金标准评测看板</h2><div id="goldMetrics"><div class="status">正在读取100题终审金标准…</div></div><button class="secondary" onclick="loadGoldMetrics()">刷新评测</button></div>
<div class="card wide"><h2>历史放行门评测（不控制当前答案输出）</h2><div id="finalMetrics"><div class="status">正在读取历史测试…</div></div><button class="secondary" onclick="loadFinalMetrics()">刷新历史测试</button></div>
<div class="card wide"><h2>复杂合成设计测试集（12题）</h2><div class="eval-banner">这里显示真实题干和实际运行状态。每轮基础检索 Top‑12；正文/SI按文献包补全并整体重排。当前答案一律展示，百炼决策模型只给出整体把握与概率判断，不触发回答后的定向补检索。</div><div id="complexSynthesisCases"><div class="status">正在读取复杂合成题…</div></div><button class="secondary" onclick="loadComplexSynthesisCases()">刷新题目与作答状态</button></div>
<div class="card wide"><h2><span class="section-number">2</span>批量导入正文或 SI 并自动加入数据库</h2><label>一次选择多个科研 PDF（每个最大 300 MB）</label><input id="pdfFile" type="file" accept="application/pdf,.pdf" multiple><p class="hint">程序按所选顺序逐篇处理，单篇失败不会中断后续文件。属于同一 DOI 时建议先选正文、再选 SI。</p><button id="importButton" onclick="startImport()">开始批量处理并建库</button><div id="importReady" class="status">正在检查 MinerU 与检索环境…</div><div class="progress"><div id="importProgress"></div></div><div id="importStatus" class="status"></div><div id="importLog" class="task-log" style="display:none"></div></div>
<div class="card"><h2>当前数据库</h2><div id="stats" class="status">读取中…</div><button id="build" onclick="buildIndex()">扫描切片并增量建库</button><button class="secondary" onclick="refreshStatus()">刷新状态</button><a class="button secondary" href="/database">高级数据库页面</a><div id="buildStatus" class="status"></div></div>
<div class="card"><h2><span class="section-number">3</span>检索与回答设置</h2><label>任务模式</label><select id="taskMode"><option value="auto">自动识别（当前默认流程；质量门通过后可启用双驱动默认路由）</option><option value="research_design">科研构思试运行：文本 RAG＋图谱双驱动</option><option value="fact_query">普通事实问答</option><option value="recipe_reproduction">配方复现</option></select><div class="controls"><div><label>检索模式</label><select id="mode"><option value="hybrid_rrf_rerank">BM25 + Dense + RRF + 重排（推荐）</option><option value="hybrid_rrf">BM25 + Dense + RRF</option><option value="dense">仅 Dense</option><option value="bm25">仅 BM25</option></select></div><div><label>证据条数</label><input id="topK" type="number" min="1" max="30" value="12"></div></div><label>DeepSeek 回答模式</label><select id="profile"></select><p id="profileHint" class="hint"></p><p id="promptHint" class="hint"></p><p class="hint">科研构思采用文本与图谱双路发现、最多两轮有界调查、一次集中批评；事实问答和配方复现保留原流程。</p></div>
<details class="card wide doc-panel" id="documentPanel"><summary><h2><span class="section-number">5</span>已录入文章与SI配对</h2><span id="documentSummary" class="doc-summary">正在读取文章统计…</span></summary><div class="doc-panel-body"><p class="hint">这里显示数据库里的所有正文和SI。未配对SI可人工选择对应正文；保存后会更新DOI上下文，并把该SI的向量标记为待重建。</p><div class="doc-toolbar"><input id="documentFilter" placeholder="按标题、DOI或文件名筛选" oninput="renderDocuments()"><button class="secondary" onclick="loadDocuments()">刷新文章清单</button></div><div id="pairStatus" class="status"></div><div id="documentList" class="doc-list"><div class="status">读取中…</div></div></div></details>
<div class="card wide"><h2><span class="section-number">4</span>模型 API 配置</h2><div class="key-row"><div><label>DeepSeek API Key（生成答案；只保存在本机项目 .env，页面不会回显）</label><input id="apiKey" type="password" autocomplete="off" placeholder="sk-..."></div><button id="saveKey" onclick="saveKey()">保存 DeepSeek Key</button></div><div id="keyStatus" class="status"></div><div style="margin-top:14px"><label>阿里云百炼 Workspace ID（华北2·北京）</label><input id="decisionWorkspaceId" type="text" autocomplete="off" placeholder="业务空间 ID"></div><div class="key-row"><div><label>阿里云百炼 API Key（整体判断；页面不会回显）</label><input id="decisionApiKey" type="password" autocomplete="off" placeholder="DASHSCOPE API Key"></div><button id="saveDecisionConfig" onclick="saveDecisionConfig()">保存百炼配置</button></div><div id="decisionKeyStatus" class="status"></div></div>
<div class="card wide"><h2><span class="section-number">1</span>检索与问答</h2><label>问题或检索式</label><textarea id="query" placeholder="可以直接用自然语言描述目标、近似尺寸、性质或方法"></textarea><label>限定 DOI（可选；用于“这篇论文/这个研究”，填写后严格限定同一文献上下文）</label><input id="doiScope" placeholder="例如：10.0000/example"><button id="answerButton" onclick="runAnswer()">检索并生成答案</button> <button class="secondary" id="search" onclick="runSearch()">只检索，不调用模型</button><div id="searchStatus" class="status"></div><div id="retrievalTrace" class="retrieval-trace"></div><div id="answer" class="answer"><div id="answerText" class="answer-text"></div><div id="answerMeta" class="answer-meta"></div><div id="hopTrace" class="task-log" style="display:none"></div></div><h2 style="margin-top:22px">最终证据（所有 hop 共用同一 chunk 库）</h2><div id="results"></div></div>
<div class="card wide"><h2>真实调用记录</h2><p class="hint">由本机服务在每次问答完成或报错后自动写入；包含问题、结构化答案、证据编号、模型、token、费用与时间，不保存 API Key 和内部推理。</p><button class="secondary" onclick="loadAnswerHistory()">刷新记录</button><div id="answerHistory" class="status">读取中…</div></div>
</section></main><script>
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
async function api(path,options){if(path==='/api/import-pdf'&&options?.body instanceof Blob){if(!options.body.size)throw Error('所选 PDF 是 0 字节空文件，请更换完整 PDF；尚未进入切分。');const bytes=await options.body.arrayBuffer();if(bytes.byteLength!==options.body.size)throw Error('读取本地 PDF 不完整，请重新选择文件');options={...options,body:bytes}}const r=await fetch(path,options);const d=await r.json();if(!r.ok)throw Error(d.error||`HTTP ${r.status}`);return d}
const pct=v=>v==null?'—':(Number(v)*100).toFixed(1)+'%';
async function loadGoldMetrics(){const root=document.getElementById('goldMetrics');try{const d=await api('/api/gold-metrics');if(!d.available){root.innerHTML=`<div class="eval-banner">尚未找到人工终审金标准：${esc(d.message||'请先导入专家反馈')}</div>`;return}const c=d.counts,m=d.metrics,v=d.verifier||{};root.innerHTML=`<div class="eval-banner"><strong>样本性质：压力测试/专家校准集，不是线上随机抽样。</strong> ${esc(d.sampling.note)}<br><strong>坐标定义：</strong>T＝当前引用真正支持，F＝当前引用不支持/幻觉；P＝内容正确，N＝内容错误。它不是传统二分类混淆矩阵，不能直接套用传统 (TP+TN)/N 准确率。</div><div class="four-grid"><div class="metric-tile cell"><div class="metric-label">TP · 有据且正确</div><div class="metric-value">${c.TP}</div><div class="metric-formula">T + P</div></div><div class="metric-tile cell"><div class="metric-label">TN · 有据但错误</div><div class="metric-value">${c.TN}</div><div class="metric-formula">T + N</div></div><div class="metric-tile cell"><div class="metric-label">FP · 无据但内容正确</div><div class="metric-value metric-alert">${c.FP}</div><div class="metric-formula">F + P</div></div><div class="metric-tile cell"><div class="metric-label">FN · 无据且错误</div><div class="metric-value metric-alert">${c.FN}</div><div class="metric-formula">F + N</div></div></div><div class="metric-grid"><div class="metric-tile"><div class="metric-label">内容正确率</div><div class="metric-value">${pct(m.surface_accuracy)}</div><div class="metric-formula">(TP+FP)/总数 = (${c.TP}+${c.FP})/${m.total}</div></div><div class="metric-tile"><div class="metric-label">严格有据正确率</div><div class="metric-value">${pct(m.grounded_correct_rate)}</div><div class="metric-formula">TP/总数 = ${c.TP}/${m.total}</div></div><div class="metric-tile"><div class="metric-label">引用支持率</div><div class="metric-value">${pct(m.citation_support_rate)}</div><div class="metric-formula">(TP+TN)/总数 = (${c.TP}+${c.TN})/${m.total}</div></div><div class="metric-tile"><div class="metric-label">有据回答精确率</div><div class="metric-value">${pct(m.grounded_precision)}</div><div class="metric-formula">TP/(TP+TN) = ${c.TP}/(${c.TP}+${c.TN})</div></div><div class="metric-tile"><div class="metric-label">幻觉率</div><div class="metric-value metric-alert">${pct(m.hallucination_rate)}</div><div class="metric-formula">(FP+FN)/总数 = (${c.FP}+${c.FN})/${m.total}</div></div><div class="metric-tile"><div class="metric-label">内容错误率</div><div class="metric-value">${pct(m.incorrect_rate)}</div><div class="metric-formula">(TN+FN)/总数 = (${c.TN}+${c.FN})/${m.total}</div></div><div class="metric-tile"><div class="metric-label">错误幻觉率</div><div class="metric-value">${pct(m.incorrect_hallucination_rate)}</div><div class="metric-formula">FN/总数 = ${c.FN}/${m.total}</div></div><div class="metric-tile"><div class="metric-label">QAutoEval幻觉捕获率</div><div class="metric-value metric-good">${pct(v.hallucination_capture_rate)}</div><div class="metric-formula">独立冻结测试：${esc(v.hallucinations_captured??'—')}/(${esc(v.hallucinations_captured??'—')}+${esc(v.hallucinations_missed??'—')})</div></div></div><div class="metric-note">题集组成：校准题 ${d.sampling.calibration}、争议/高风险题 ${d.sampling.disputes}、自动通过抽检题 ${d.sampling.audit}。因此这里的 ${pct(m.hallucination_rate)} 是压力测试集结果，不能直接当成所有线上提问的自然发生率。数据更新时间：${esc(d.updated_at)}。</div>`}catch(e){root.innerHTML=`<div class="status bad">评测看板读取失败：${esc(e.message)}</div>`}}
async function loadFinalMetrics(){const root=document.getElementById('finalMetrics');try{const d=await api('/api/gold-metrics'),f=d.final_release;if(!f){root.innerHTML='<div class="eval-banner">尚未完成新版100题最终输出重测。这里不会拿旧候选答案冒充修复后结果。</div>';return}const s=f.scope||{},r=f.refusal_gate||{},m=f.released_answers||{},p=f.repair_funnel||{};root.innerHTML=`<div class="eval-banner"><strong>评价顺序：</strong>先检查完整语料可回答题是否被错误拒答；再只对最终放行答案计算TP/TN/FP/FN。门槛为 ${(Number(f.release_threshold)*100).toFixed(0)}%，它是放行阈值，不等于统计上已证明相同比例正确。</div><div class="metric-grid"><div class="metric-tile"><div class="metric-label">完整语料可回答</div><div class="metric-value">${s.answerable??'—'}</div></div><div class="metric-tile"><div class="metric-label">最终放行 / 拒答</div><div class="metric-value">${s.released??'—'} / ${s.refused??'—'}</div></div><div class="metric-tile"><div class="metric-label">错误拒答率</div><div class="metric-value metric-alert">${pct(r.false_refusal_rate)}</div><div class="metric-formula">错误拒答 ${r.false_refusals??'—'} / 可回答 ${s.answerable??'—'}</div></div><div class="metric-tile"><div class="metric-label">不可回答题正确拒答率</div><div class="metric-value">${pct(r.correct_refusal_rate)}</div></div></div><div class="four-grid"><div class="metric-tile cell"><div class="metric-label">最终TP</div><div class="metric-value">${m.TP??'—'}</div></div><div class="metric-tile cell"><div class="metric-label">最终TN</div><div class="metric-value">${m.TN??'—'}</div></div><div class="metric-tile cell"><div class="metric-label">最终FP</div><div class="metric-value metric-alert">${m.FP??'—'}</div></div><div class="metric-tile cell"><div class="metric-label">最终FN</div><div class="metric-value metric-alert">${m.FN??'—'}</div></div></div><div class="metric-grid"><div class="metric-tile"><div class="metric-label">最终严格有据正确率</div><div class="metric-value">${pct(m.grounded_correct_rate)}</div></div><div class="metric-tile"><div class="metric-label">最终幻觉率</div><div class="metric-value metric-alert">${pct(m.hallucination_rate)}</div></div><div class="metric-tile"><div class="metric-label">首次通过 / 修复后通过</div><div class="metric-value">${p.verified_first_pass??0} / ${p.optimized_and_verified??0}</div></div><div class="metric-tile"><div class="metric-label">低于门槛安全拒答</div><div class="metric-value">${p.refused_below_90pct_gate??p.refused_below_99pct_gate??0}</div></div></div><div class="metric-note">运行：${esc(f.run_id||'—')} · ${esc(f.created_at||'—')}。${esc(f.method_note||'')}</div>`}catch(e){root.innerHTML=`<div class="status bad">最终测试读取失败：${esc(e.message)}</div>`}}
async function loadComplexSynthesisCases(){const root=document.getElementById('complexSynthesisCases');try{const d=await api('/api/complex-synthesis-eval');root.innerHTML=`<div class="metric-grid"><div class="metric-tile"><div class="metric-label">题目总数</div><div class="metric-value">${d.total}</div></div><div class="metric-tile"><div class="metric-label">请求已完成</div><div class="metric-value">${d.completed}</div></div><div class="metric-tile"><div class="metric-label">运行失败</div><div class="metric-value metric-alert">${d.failed}</div></div><div class="metric-tile"><div class="metric-label">环境受限</div><div class="metric-value">${d.blocked??0}</div></div><div class="metric-tile"><div class="metric-label">尚未运行</div><div class="metric-value">${d.pending}</div></div></div>`+d.cases.map((c,i)=>`<article class="complex-case"><div class="complex-q">${i+1}. ${esc(c.question)}</div><div class="complex-status">状态：${esc(c.status_label)} · ${esc(c.created_at||'无运行日期')} · ${esc(c.runtime_version||'未知版本')}${c.history_id?` · <button onclick="showRun('${esc(c.history_id)}')">查看原文与核验依据</button>`:''} · 期望：${esc((c.required_sections||[]).join('、'))}${c.error?`<br><span class="bad">失败原因：${esc(c.error)}</span>`:''}${c.result?`<br>最终：${esc(c.result.answerability)} · ${c.result.released?'自动核验通过':'未通过自动核验'} · ${esc(c.result.hop_count)} Hop · 累计证据 ${esc(c.result.evidence_count??'—')} · 每Hop Top‑${esc(d.top_k_per_hop??12)} · 修复 ${esc(c.result.repair_round_count??0)}轮 · 完整性 ${esc(c.result.completeness??'—')}${(c.result.missing_information||[]).length?`<details><summary>查看未通过自动核验的关键证据缺口</summary><div class="task-log">${esc(c.result.missing_information.map((x,n)=>(n+1)+'. '+x).join('\n'))}</div></details>`:''}${c.result.answer?`<details><summary>查看最终实际输出</summary><div class="task-log">${esc(c.result.answer)}</div></details>`:''}`:''}</div><button class="secondary" onclick="useComplexQuestion(${i})">载入此题到问答框</button></article>`).join('');window.complexCases=d.cases}catch(e){root.innerHTML=`<div class="status bad">复杂题读取失败：${esc(e.message)}</div>`}}
function useComplexQuestion(i){const c=(window.complexCases||[])[i];if(!c)return;document.getElementById('query').value=c.question;document.getElementById('profile').value='expert';document.getElementById('topK').value=12;document.getElementById('query').scrollIntoView({behavior:'smooth',block:'center'})}
async function refreshStatus(){try{const d=await api('/api/status');const em=(d.embeddings||[]).map(e=>`${e.model_id}: ${e.n} × ${e.dimension}`).join('\n')||'尚无向量';document.getElementById('stats').textContent=`光谱候选 ${d.spectra?.plots||0} 组 · ${d.spectra?.curves||0} 条曲线 · ${d.spectra?.points||0} 点\nDOI上下文：${d.context_count}\nPDF文件：${d.document_count}（SI ${d.supplementary_count}）\n正文↔SI已关联：${d.linked_supplementary_count}\n未关联SI：${d.unpaired_supplementary_count}\n切片：${d.chunk_count}\nFTS：${d.fts_count}\n向量：\n${em}` }catch(e){document.getElementById('stats').textContent='读取失败：'+e.message}}
let documentCatalog=[];
async function loadDocuments(){const root=document.getElementById('documentList'),summary=document.getElementById('documentSummary');try{const d=await api('/api/documents');documentCatalog=d.documents||[];const unpaired=documentCatalog.filter(x=>x.document_role==='supplementary'&&!x.paired).length;summary.textContent=`${documentCatalog.length}篇文档${unpaired?' · '+unpaired+'篇SI待配对':' · SI均已配对'}`;renderDocuments()}catch(e){summary.textContent='文章统计读取失败';root.innerHTML=`<div class="status bad">读取文章清单失败：${esc(e.message)}</div>`}}
function renderDocuments(){const root=document.getElementById('documentList'),term=(document.getElementById('documentFilter')?.value||'').trim().toLowerCase(),items=documentCatalog.filter(d=>!term||[d.title,d.context_title,d.doi,d.source_pdf].some(v=>String(v||'').toLowerCase().includes(term))),mains=documentCatalog.filter(d=>d.document_role==='main');if(!items.length){root.innerHTML='<div class="status">没有匹配的文章。</div>';return}root.innerHTML=items.map((d,index)=>{const role=d.document_role==='supplementary'?'SI':'正文',source=d.source_pdf?String(d.source_pdf).split(/[\\/]/).pop():'未记录文件名',badge=d.document_role==='main'?'<span class="badge">正文</span>':d.paired?`<span class="badge ${d.pairing_source==='manual'?'manual':''}">${d.pairing_source==='manual'?'人工配对':'自动配对'}</span>`:'<span class="badge warn">未配对SI</span>',pair=d.document_role==='supplementary'&&!d.paired?`<div class="doc-pair"><select id="pair-main-${index}"><option value="">选择对应正文…</option>${mains.map(m=>`<option value="${esc(m.document_id)}">${esc(m.context_title||m.title)}${m.doi?' · '+esc(m.doi):''}</option>`).join('')}</select><button onclick="pairSI(${index})">保存配对</button></div>`:`<div class="doc-meta">${d.document_role==='supplementary'&&d.main_document_id?'已关联正文：'+esc((mains.find(m=>m.document_id===d.main_document_id)||{}).context_title||d.context_title||'已关联'):''}</div>`;return `<article class="doc-row"><div><div class="doc-title">${badge} ${esc(d.title||'未命名文献')}</div><div class="doc-meta">${role} · DOI ${esc(d.doi||'未识别')} · ${esc(d.chunk_count)} chunks<br>${esc(source)}</div></div>${pair}</article>`}).join('')}
async function pairSI(index){const d=documentCatalog[index],select=document.getElementById(`pair-main-${index}`),mainId=select?.value;if(!mainId){alert('请先选择对应正文');return}const status=document.getElementById('pairStatus');status.textContent='正在保存配对…';try{const result=await api('/api/pair-si',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({supplementary_document_id:d.document_id,main_document_id:mainId})});status.textContent=`配对已保存：${result.context_title}${result.doi?' · '+result.doi:''}。${result.invalidated_embedding_count}个SI向量需要重建，请点击“扫描切片并增量建库”。`;await refreshStatus();await loadDocuments()}catch(e){status.textContent='配对失败：'+e.message}}
async function loadImportConfig(){try{const d=await api('/api/import-config');const ok=d.mineru_installed&&d.retrieval_installed;document.getElementById('importReady').className='status '+(ok?'ready':'bad');document.getElementById('importReady').textContent=ok?'环境已就绪：'+d.pipeline.join(' → '):`环境未就绪：MinerU ${d.mineru_installed?'已安装':'未安装'}，检索环境 ${d.retrieval_installed?'已安装':'未安装'}`;document.getElementById('importButton').disabled=!ok}catch(e){document.getElementById('importReady').textContent='环境检查失败：'+e.message}}
function renderImportTask(d){const active=d.status==='queued'||d.status==='running';document.getElementById('importButton').disabled=active;document.getElementById('importProgress').style.width=`${Number(d.progress)||0}%`;const labels={idle:'等待导入',queued:'排队中',running:'处理中',complete:'处理完成',failed:'处理失败'};document.getElementById('importStatus').textContent=d.id?`${labels[d.status]||d.status} · ${d.filename||''}\n当前阶段：${d.phase||''}${d.error?'\n错误：'+d.error:''}`:'';const log=document.getElementById('importLog');const lines=d.logs||[];log.style.display=lines.length?'block':'none';log.textContent=lines.join('\n');log.scrollTop=log.scrollHeight;if(d.status==='complete')refreshStatus();return active}
async function pollImport(){try{const d=await api('/api/import-task');const active=renderImportTask(d);if(active)setTimeout(pollImport,1500)}catch(e){document.getElementById('importStatus').textContent='读取任务失败：'+e.message}}
async function waitForImportCompletion(){while(true){const d=await api('/api/import-task');renderImportTask(d);if(d.status!=='queued'&&d.status!=='running')return d;await new Promise(resolve=>setTimeout(resolve,1500))}}
async function startImport(){const input=document.getElementById('pdfFile');const files=Array.from(input.files||[]);if(!files.length){alert('请先选择一个或多个 PDF');return}const invalid=files.find(f=>!f.name.toLowerCase().endsWith('.pdf'));if(invalid){alert('只能选择 PDF 文件：'+invalid.name);return}const oversized=files.find(f=>f.size>300*1024*1024);if(oversized){alert('单个 PDF 不能超过 300 MB：'+oversized.name);return}const b=document.getElementById('importButton');b.disabled=true;let ok=0,failed=0;const failures=[];try{for(let i=0;i<files.length;i++){const file=files[i];document.getElementById('importStatus').textContent=`批量进度 ${i+1}/${files.length} · 正在上传：${file.name}`;try{const d=await api('/api/import-pdf',{method:'POST',headers:{'Content-Type':'application/pdf','X-Filename':encodeURIComponent(file.name)},body:file});renderImportTask(d);const done=await waitForImportCompletion();if(done.status==='complete'){ok++}else{failed++;failures.push(`${file.name}：${done.error||'处理失败'}`)}}catch(e){failed++;failures.push(`${file.name}：${e.message}`)}}document.getElementById('importProgress').style.width='100%';document.getElementById('importStatus').textContent=`批量处理完成：成功 ${ok} 篇，失败 ${failed} 篇，共 ${files.length} 篇${failures.length?'\n'+failures.join('\n'):''}`;await refreshStatus();input.value=''}finally{b.disabled=false}}
async function buildIndex(){const b=document.getElementById('build');const s=document.getElementById('buildStatus');b.disabled=true;s.textContent='正在扫描切片并增量构建数据库…';try{const d=await api('/api/build-index',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});s.textContent=`建库完成：新增向量 ${d.new_embeddings} 个，去重副本 ${d.import.duplicate_documents} 篇。`;await refreshStatus()}catch(e){s.textContent='建库失败：'+e.message}finally{b.disabled=false}}
function candidateAuditHtml(t,label){const rows=t?.candidate_audit||[];if(!rows.length)return '';const rank=x=>x==null?'—':x,score=x=>x==null?'—':Number(x).toFixed(5);return `<details><summary><strong>${esc(label)}：完整候选与淘汰记录（${rows.length} 条）</strong></summary><div class="audit-table-wrap"><table class="audit-table"><thead><tr><th>状态 / 原因</th><th>文献与切块</th><th>BM25</th><th>Dense</th><th>RRF</th><th>重排</th><th>章节 / 页码</th><th>完整原文</th></tr></thead><tbody>${rows.map(x=>`<tr class="${esc(x.selection_status)}"><td><strong>${esc(x.selection_label||x.selection_status)}</strong><br>${esc(x.selection_reason)}</td><td>${esc(x.context_title||x.title)}<br><span class="trace-note">${esc(x.doi||'未识别')} · ${esc(x.document_role==='supplementary'?'SI 补充信息':'正文')}<br><a class="chunk-link" target="_blank" href="/database?q=${encodeURIComponent(x.chunk_id)}">${esc(x.chunk_id)} ↗ 查看固定切块</a></span></td><td>名次 ${esc(rank(x.bm25_rank))}<br>分数 ${esc(score(x.bm25_score))}</td><td>名次 ${esc(rank(x.dense_rank))}<br>分数 ${esc(score(x.dense_score))}</td><td>名次 ${esc(rank(x.rrf_rank))}<br>分数 ${esc(score(x.rrf_score))}</td><td>名次 ${esc(rank(x.rerank_rank))}<br>分数 ${esc(score(x.rerank_score))}</td><td>${esc((x.section_path||[]).join(' > ')||'未识别章节')}<br>第 ${esc(x.page_start??'?')}–${esc(x.page_end??'?')} 页</td><td><details><summary>直接展开当前响应中已缓存的 ${esc(x.text_clean?.length||0)} 字符原文</summary><div class="audit-json">${esc(x.text_clean||'')}</div></details></td></tr>`).join('')}</tbody></table></div></details>`}
function renderRetrievalTrace(t,hops=[]){const root=document.getElementById('retrievalTrace');if(!t){root.style.display='none';return}const c=t.candidate_counts||{},show=x=>x==null?'未知':x,lanes=(t.query_lanes||[]).map(x=>`${x.lane}: ${x.query}`).join(' | ');const later=(hops||[]).filter(h=>Number(h.hop)>1).map(h=>candidateAuditHtml(h.retrieval_trace,`Hop ${h.hop} · 检索式：${h.query}`)).join('');root.style.display='block';root.innerHTML=`<div class="trace-title">完整检索审计窗口（不增加 LLM 调用）</div><div><strong>语义检索通道：</strong>${esc(lanes||'未知')}</div><div><strong>问题中的检索词：</strong>${esc((t.query_terms||[]).join(' · ')||'无可用词元')}</div><div><strong>BM25 实际检索表达式：</strong>${esc(t.fts_expression??'未知')}</div><div><strong>Dense 实际查询：</strong>${esc(t.dense_query??'未知')}</div><div><strong>已走过的确定性步骤：</strong>${esc((t.pipeline||[]).join(' → '))}</div><div><strong>候选数量：</strong>BM25 ${esc(show(c.bm25))} · Dense ${esc(show(c.dense))} · 融合 ${esc(show(c.merged))} · 重排 ${esc(show(c.reranked))} · 最终证据 ${esc(show(c.final))}</div><div><strong>重排输入模板：</strong>${esc(t.reranker_input_template??'未知')}</div>${candidateAuditHtml(t,'Hop 1 · 初始检索')} ${later}<div class="trace-note">${esc(t.note||'')}</div>`}
function renderEvidence(items){items=items||[];const nav=items.length?`<div class="evidence-nav"><strong>证据编号直达：</strong> ${items.map((e,i)=>`<a class="evidence-link" href="#E${i+1}">E${i+1}</a>`).join(' · ')}</div>`:'';const role=e=>e.plot_id?'谱图数值估读':e.evidence_role==='research_shared_evidence'?'双驱动共享证据':e.evidence_role==='analogical_candidate'?'类比迁移候选':e.evidence_role==='conceptual_bridge_candidate'?'机制/功能桥接候选':'目标体系直接候选';document.getElementById('results').innerHTML=nav+items.map((e,i)=>`<article class="result" id="E${i+1}"><h3><a class="rank evidence-link" href="#E${i+1}">E${i+1}</a>${esc(e.context_title||e.title||'未命名文献')}</h3><div class="meta"><span class="badge">${esc(role(e))}</span> · ${e.document_role==='supplementary'?'SI 补充信息':'正文'} · DOI ${esc(e.doi||'未识别')} · ${esc((e.section_path||[]).join(' > ')||'未识别章节')} · 第 ${esc(e.page_start??'?')}–${esc(e.page_end??'?')} 页 · <a class="chunk-link" target="_blank" href="${e.plot_id?'/spectra?id='+encodeURIComponent(e.plot_id):'/database?q='+encodeURIComponent(e.chunk_id)}">${e.plot_id?'曲线与数据表':esc(e.chunk_id)} ↗ 固定记录</a>${e.document_id?' · <a class="chunk-link original-pdf" target="_blank" rel="noopener" href="/api/source-pdf?document_id='+encodeURIComponent(e.document_id)+'&amp;chunk_id='+encodeURIComponent(e.plot_id?'':e.chunk_id||'')+'#page='+Math.max(1,Number(e.page_start)||1)+'">打开原文 PDF ↗</a>':''}</div><div class="scores">稳定来源 ${esc(e.evidence_ref_id||'—')} · BM25 ${esc(e.bm25_score)} · Dense ${esc(e.dense_score)} · RRF ${esc(e.rrf_score)} · 重排 ${esc(e.rerank_score)} · 通道 ${esc((e.retrieval_lanes||[]).join(', ')||'direct')}</div><p>${esc(e.text_clean)}</p></article>`).join('')}
function performanceHtml(p){if(!p)return '';const names={planner:'问题规划',retrieval:'本地检索',protocol_expansion:'配方补全',auditor:'证据审计',generator:'答案生成',decision_assessment:'百炼整体判断'};const totals={};for(const s of p.stages||[])totals[s.stage]=(totals[s.stage]||0)+s.duration_ms;const r=p.reuse||{},reuseLine=p.reuse?'<br>本次复用：重排 '+(r.rerank_pairs_reused||0)+' 对 · 查询向量 '+(r.query_embeddings_reused||0)+' 次 · 审计 '+(r.audit_calls_saved||0)+' 次 · 跳过重复检索 '+(r.duplicate_queries_skipped||0)+' 次':'';return '<div><strong>本次总耗时 '+(p.total_ms/1000).toFixed(1)+' 秒</strong><br>'+Object.entries(totals).map(([k,v])=>esc(names[k]||k)+' '+(v/1000).toFixed(1)+'秒').join(' · ')+reuseLine+'<br><small>模型调用时间包含网络及服务端等待；百炼判断不控制答案输出。</small></div><br>'}
function renderHopTrace(d){const root=document.getElementById('hopTrace'),hops=d.hops||[];if(!hops.length){root.style.display='none';return}const reason=(d.routing_analysis?.reasons||[]).join(', ')||'单跳证据充分',f=d.routing_analysis?.features||{},p=d.planner||{};const packet={问题:d.question,运行路线:d.route,规划器:p,确定性路由分析:d.routing_analysis,各轮检索与审计:hops.map(h=>({轮次:h.hop,检索式:h.query,检索耗时毫秒:h.retrieval_latency_ms,新增证据:h.evidence,证据审计器:h.auditor}))};root.style.display='block';root.innerHTML=`${performanceHtml(d.generation_summary?.performance)}<div><strong>可审计决策记录</strong><br>架构：问题规划/路由 → 共享切块检索 → 证据审计 → 回答生成<br>路线：${esc(d.route==='agentic_multi_hop'?'多轮检索':'单轮检索')} · 共 ${esc(d.hop_count)} 轮<br>问题规划：${esc(p.llm_called?'调用快速模型生成结构化规划':'明确单事实问题，使用确定性规划')} · 触发条件：${esc((p.condition_codes||[]).join(', ')||'无')}<br>子问题：${esc((p.subquestions||[]).map(q=>q.id+': '+q.question).join(' | ')||'无')}<br>规则触发依据：${esc(reason)}<br>Top-k：${esc(f.routing_top_k??8)} · 重排分数中位数=${esc(f.topk_rerank_median??'无')} · 第一/第二名分差=${esc(f.top1_top2_margin??'无')} · 实体累计覆盖=${esc(f.aggregate_entity_coverage??'无')}<br><br>${hops.map(h=>{const a=h.auditor||{},links=(h.evidence||[]).map(e=>`<a class="evidence-link" href="#${esc(e.evidence_id)}">${esc(e.evidence_id)}</a>：<a class="chunk-link" target="_blank" href="/database?q=${encodeURIComponent(e.chunk_id)}">${esc(e.chunk_id)}</a>`).join('，')||'无';return `<strong>第 ${esc(h.hop)} 轮 · 检索式：</strong>${esc(h.query)}<br>新增证据：${links}<br>证据审计：${esc(a.evidence_sufficient?'证据充分':'证据不足')} · 缺失：${esc((a.missing_information||[]).join('; ')||'无')} · 冲突：${esc((a.conflicts||[]).map(c=>c.statement).join('; ')||'无')}<br>下一轮检索式：${esc((a.next_queries||[]).join('; ')||'停止')}`}).join('<br><br>')}<details><summary>展开问题规划、证据输入与结构化审计输出（人类可读 JSON）</summary><div class="audit-json">${esc(JSON.stringify(packet,null,2))}</div></details></div>`}
async function loadGenerationConfig(){try{const d=await api('/api/generation-config');const select=document.getElementById('profile');select.innerHTML=d.profiles.map(p=>`<option value="${esc(p.id)}">${esc(p.label)} · ${esc(p.model)}</option>`).join('');const update=()=>{const p=d.profiles.find(x=>x.id===select.value);document.getElementById('profileHint').textContent=p?.description||''};select.onchange=update;update();const childIds=Object.values(d.prompt_family?.active_children||{}).map(x=>x.prompt_id).join('、');document.getElementById('promptHint').textContent=`稳定母提示：${d.prompt_id} · 子提示：${childIds} · 合成子提示：${d.synthesis_prompt_id}（子候选通过冻结测试后才晋升，可回滚）`;document.getElementById('keyStatus').innerHTML=d.configured?'<span class="badge">已配置</span> DeepSeek API Key 已在本机保存。':'尚未配置。请粘贴 DeepSeek API Key 后保存。';document.getElementById('decisionKeyStatus').innerHTML=d.decision?.configured?`<span class="badge">已配置</span> ${esc(d.decision.model)}（北京节点）用于整体把握判断，不控制答案输出。`:`尚未配置百炼决策模型。答案仍会输出，并显示程序可核对的依据。`;}catch(e){document.getElementById('keyStatus').textContent='读取配置失败：'+e.message}}
async function saveKey(){const key=document.getElementById('apiKey').value.trim();if(!key){alert('请输入 API Key');return}const b=document.getElementById('saveKey');b.disabled=true;try{await api('/api/generation-config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({api_key:key})});document.getElementById('apiKey').value='';await loadGenerationConfig()}catch(e){document.getElementById('keyStatus').textContent='保存失败：'+e.message}finally{b.disabled=false}}
async function saveDecisionConfig(){const key=document.getElementById('decisionApiKey').value.trim(),workspace=document.getElementById('decisionWorkspaceId').value.trim();if(!key||!workspace){alert('请输入百炼 API Key 和 Workspace ID');return}const b=document.getElementById('saveDecisionConfig');b.disabled=true;try{await api('/api/generation-config',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({decision_api_key:key,decision_workspace_id:workspace})});document.getElementById('decisionApiKey').value='';document.getElementById('decisionWorkspaceId').value='';await loadGenerationConfig()}catch(e){document.getElementById('decisionKeyStatus').textContent='保存失败：'+e.message}finally{b.disabled=false}}
function renderSpectra(response){
 const node=document.getElementById('spectraHits')||document.createElement('section')
 node.id='spectraHits'
 document.getElementById('searchStatus').after(node)
 node.replaceChildren()
 const hits=response.spectra||[]
 if(!hits.length){node.textContent=response.spectra_error||'';return}
 const head=document.createElement('h3')
 head.textContent='相关谱图 · '+hits.length+' 组候选'
 const tip=document.createElement('p')
 const refs=new Map((response.evidence||[]).map((e,i)=>[e.plot_id,'E'+(i+1)]))
 tip.textContent=hits.some(h=>h.readings)?'数值来自曲线估读。带 E 编号的读数已进入问答或科研构思证据库。点击查看原图与 CSV。':'仅展示关联候选，未向回答模型提供数值。'
 node.append(head,tip)
 const grid=document.createElement('div')
 grid.style.cssText='display:grid;grid-template-columns:repeat(auto-fit,minmax(min(270px,100%),1fr));gap:10px;max-height:340px;overflow:auto'
 for(const hit of hits){
   const link=document.createElement('a')
   link.style.cssText='border:1px solid #bfd8d6;border-radius:10px;background:#f3faf9;padding:11px;color:#11545b;text-decoration:none;overflow-wrap:anywhere'
   link.href='/spectra?id='+encodeURIComponent(hit.id)
   link.target='_blank';link.rel='noopener'
   const title=document.createElement('strong')
   title.textContent=hit.label.replace(/^自动 · /,'')+' ↗'
   const info=document.createElement('div')
   info.textContent=hit.traces+' 条 · '+hit.points+' 点 · '+(hit.engine=='vector'?'矢量':'位图')+' · '+hit.reason
   const ref=document.createElement('small')
   ref.textContent=(hit.doi||hit.title)+' · '+(hit.role=='supplementary'?'SI':'正文')+' 第 '+hit.page+' 页'
   link.append(title,info,ref)
   if(hit.readings){
     const readings=document.createElement('div')
     readings.style.cssText='white-space:pre-line;font-variant-numeric:tabular-nums;margin-top:8px;line-height:1.65'
     readings.textContent=[(refs.get(hit.id)||'检索预览')+' · '+hit.caution,...hit.readings].join(String.fromCharCode(10))
     link.append(readings)
   }
   grid.append(link)
 }
 node.append(grid)
}
async function runSearch(){renderSpectra({});const q=document.getElementById('query').value.trim();if(!q){alert('请输入问题');return}const b=document.getElementById('search');b.disabled=true;const s=document.getElementById('searchStatus');s.textContent='正在检索；首次使用时需要加载模型…';document.getElementById('answer').style.display='none';document.getElementById('results').innerHTML='';try{const d=await api('/api/search',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({query:q,doi:document.getElementById('doiScope').value.trim(),mode:document.getElementById('mode').value,top_k:Number(document.getElementById('topK').value)||12})});s.textContent=`模式：${d.mode} · 返回 ${d.results.length} 条 · 总耗时 ${Number(d.latency_ms.total).toFixed(1)} ms`;renderRetrievalTrace(d.retrieval_trace);renderEvidence(d.results);renderSpectra(d)}catch(e){s.textContent='检索失败：'+e.message}finally{b.disabled=false}}
async function runAnswer(){renderSpectra({});const q=document.getElementById('query').value.trim();if(!q){alert('请输入问题');return}const b=document.getElementById('answerButton');b.disabled=true;const s=document.getElementById('searchStatus'),box=document.getElementById('answer'),trace=document.getElementById('hopTrace');box.style.display='none';document.getElementById('results').innerHTML='';s.textContent='正在规划并执行有界检索；科研构思会并行运行文本与图谱发现…';try{const d=await api('/api/answer',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({question:q,doi:document.getElementById('doiScope').value.trim(),task_mode:document.getElementById('taskMode').value,profile:document.getElementById('profile').value||'fast',top_k:Math.min(Number(document.getElementById('topK').value)||12,20)})}),research=d.mode==='research_design';renderEvidence(d.evidence||[]);renderSpectra(d);box.className='answer';if(research){renderRetrievalTrace(null);const a=d.assessment||{},coverage=a.coverage||{};document.getElementById('answerText').textContent=`【科研构思 · 评价 ${a.status||'未配置'}】\n${d.answer?.text||''}`;document.getElementById('answerMeta').textContent=`生成型模型实际调用 ${d.generation_calls??'?'} 次 · 共享证据 ${(d.evidence||[]).length} 条 · 文本独有 ${d.lane_contributions?.text_only?.length||0} · 图谱独有 ${d.lane_contributions?.graph_only?.length||0} · 同源去重 ${d.lane_contributions?.shared?.length||0} · 已评价主张 ${coverage.evaluated_claims??0}/${coverage.total_claims??0} · 答案始终输出`;trace.style.display='block';trace.textContent=JSON.stringify({规划:d.plan,双路贡献:d.lane_contributions,调查:d.investigation,批评:d.critique,评价:d.assessment,未探索:d.research_state?.ledger?.unvisited_frontiers},null,2);s.textContent=`双驱动流程完成 · 输出 ${d.answer?.proposals?.length||0} 个方案 · 最终成文后检索 ${d.retrieval_calls_after_final||0} 次`}else{renderRetrievalTrace(d.retrieval?.trace,d.hops);renderHopTrace(d);const a=d.answer.decision_assessment||{},prob=a.decision_probability==null?'':` · 决策选择概率 ${(Number(a.decision_probability)*100).toFixed(1)}%`,basis=(a.basis||[]).map((x,i)=>`${i+1}. ${x}`).join('\n');document.getElementById('answerText').textContent=`【整体把握：${a.overall_grip||'未完成'}${prob}】\n${basis||'本次没有可显示的判断依据。'}\n\n${d.answer.text||''}`;const u=d.generation_summary?.usage||d.answer.usage||{},cost=d.generation_summary?.estimated_cost_usd;document.getElementById('answerMeta').textContent=`${d.route==='agentic_multi_hop'?'Agentic多跳':'单跳'} ${d.hop_count} hop · 模型调用 ${d.generation_summary?.calls??'?'} 次 · ${d.answer.profile?.label||'未知模式'} · 回答 ${d.answer.model||'unknown'} · 判断 ${a.model||'未调用百炼决策模型'} · 输出 ${d.answer.output_status||'unknown'} · 总输入 ${u.prompt_tokens??'?'} tokens · 总输出 ${u.completion_tokens??'?'} tokens · 总费用估算 ${cost==null?'未知':'约 $'+Number(cost).toFixed(6)}`;const invalid=d.answer.invalid_citation_ids||[];s.textContent=`${d.route==='agentic_multi_hop'?'Agent 已执行多跳':'保持单跳'} · 最终证据 ${(d.evidence||[]).length} 条 · 答案已直接输出${invalid.length?' · 警告：模型产生了无效引用 '+invalid.join(', '):''}`}box.style.display='block';loadAnswerHistory();loadComplexSynthesisCases()}catch(e){s.textContent='问答失败：'+e.message}finally{b.disabled=false;loadAnswerHistory();loadComplexSynthesisCases()}}
refreshStatus();loadDocuments();loadGenerationConfig();loadImportConfig();pollImport();loadGoldMetrics();loadFinalMetrics();loadComplexSynthesisCases();
</script></body></html>"""


DATABASE_HTML = r"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>科研切片数据库管理</title>
<style>
:root{--ink:#19272f;--muted:#65777e;--blue:#176d75;--line:#d8e2e3;--paper:#fff;--bg:#edf3f2}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font-family:Arial,"Microsoft YaHei",sans-serif}main{max-width:920px;margin:30px auto;padding:0 18px}
.hero{background:linear-gradient(130deg,#253b45,#176d75);color:#fff;border-radius:18px;padding:26px 30px}.hero h1{margin:0 0 8px;font-size:27px}.hero p{margin:0;opacity:.92;line-height:1.65}
.card{margin-top:16px;background:var(--paper);border:1px solid var(--line);border-radius:14px;padding:21px;box-shadow:0 2px 9px #12303c0a}h2{font-size:18px;margin:0 0 13px}
button,.button{display:inline-block;border:0;border-radius:9px;background:var(--blue);color:#fff;padding:10px 15px;cursor:pointer;margin:10px 8px 0 0;text-decoration:none;font:inherit}button.secondary{background:#546970}button:disabled{opacity:.5;cursor:wait}
.status{white-space:pre-wrap;line-height:1.7;color:var(--muted);font-size:14px;background:#f7faf9;border-radius:10px;padding:14px}.log{white-space:pre-wrap;line-height:1.65;color:#42555c;font-size:13px;margin-top:12px}.flow{color:var(--muted);line-height:1.7}
.controls{display:grid;grid-template-columns:1.3fr 1fr auto;gap:9px;align-items:end}.controls label{display:block;color:var(--muted);font-size:13px;margin-bottom:5px}input,select{width:100%;padding:10px;border:1px solid var(--line);border-radius:8px;font:inherit}.table-wrap{overflow:auto;margin-top:12px}.data-table{border-collapse:collapse;width:100%;min-width:950px;font-size:13px}.data-table th{background:#234d59;color:#fff;text-align:left;padding:9px;position:sticky;top:0}.data-table td{padding:9px;border-bottom:1px solid var(--line);vertical-align:top;line-height:1.5}.snippet{max-width:420px;white-space:pre-wrap}.muted{color:var(--muted);font-size:12px}.pager{display:flex;gap:9px;align-items:center;margin-top:12px}.archived{border-left:4px solid #b5761e;background:#fffaf1;padding:12px;border-radius:8px;margin-top:12px;font-size:13px;line-height:1.6}
</style></head><body><main>
<section class="hero"><h1>科研切片数据库管理</h1><p>独立负责读取第一阶段的 06_chunks.json、文献去重、FTS5 建库和 BGE 向量增量更新；这里不执行 PDF 清洗与切片。</p></section>
<section class="card"><h2>数据库状态</h2><div id="stats" class="status">读取中…</div><button id="build" onclick="buildIndex()">扫描切片并增量建库</button><button class="secondary" onclick="refreshStatus()">刷新状态</button><a class="button" href="/retrieval">进入混合检索</a><div id="log" class="log"></div></section>
<section class="card"><h2>数据流</h2><div class="flow">输入：<code>data/stage1/*/06_chunks.json</code><br>输出：<code>data/retrieval/scientific_rag.sqlite</code><br>规则：同源论文按内容哈希去重；未变化切片不会重复生成向量。</div></section>
<section class="card"><h2>可读数据库浏览器</h2><p class="flow">这里直接展示当前用于检索的文献和切片：标题、DOI、正文/SI、章节、页码、长度与清洗后的原文。仅查询 SQLite，不调用 LLM。</p><div class="controls"><div><label>文献</label><select id="docFilter" onchange="resetBrowser()"><option value="">全部文献</option></select></div><div><label>在标题、DOI、章节或切片原文中搜索</label><input id="textFilter" placeholder="例如：CTAB、85 °C、seed-mediated"></div><button onclick="resetBrowser()">查询</button></div><div id="browserStatus" class="status">读取中…</div><div class="table-wrap"><table class="data-table"><thead><tr><th>文献 / DOI</th><th>类型 / 章节 / 页码</th><th>切块信息</th><th>可读切片原文</th></tr></thead><tbody id="chunkRows"></tbody></table></div><div class="pager"><button class="secondary" id="prev" onclick="movePage(-1)">上一页</button><span id="pageInfo" class="muted"></span><button class="secondary" id="next" onclick="movePage(1)">下一页</button></div><div id="archiveList"></div></section>
</main><script>
async function api(path,options){const r=await fetch(path,options);const d=await r.json();if(!r.ok)throw Error(d.error||`HTTP ${r.status}`);return d}
const esc=s=>String(s??'').replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));let browserOffset=0,browserTotal=0,browserLimit=30;
async function refreshStatus(){try{const d=await api('/api/status');const em=(d.embeddings||[]).map(e=>`${e.model_id}: ${e.n} × ${e.dimension}`).join('\n')||'尚无向量';document.getElementById('stats').textContent=`光谱候选 ${d.spectra?.plots||0} 组 · ${d.spectra?.curves||0} 条曲线 · ${d.spectra?.points||0} 点\nDOI上下文：${d.context_count}\n当前检索PDF：${d.document_count}（SI ${d.supplementary_count}）\n归档的重复记录：${d.archived_document_count||0}\n正文↔SI已关联：${d.linked_supplementary_count}\n未关联SI：${d.unpaired_supplementary_count}\n单层切片：${d.chunk_count}\nFTS5：${d.fts_count}\n向量：\n${em}` }catch(e){document.getElementById('stats').textContent='读取失败：'+e.message}}
async function buildIndex(){const b=document.getElementById('build');const log=document.getElementById('log');b.disabled=true;log.textContent='正在扫描已有切片并增量建库；首次运行可能需要下载模型…';try{const d=await api('/api/build-index',{method:'POST',headers:{'Content-Type':'application/json'},body:'{}'});log.textContent=`完成：扫描目录 ${d.import.scanned_folders} 个，去重副本 ${d.import.duplicate_documents} 篇，新增/更新切片 ${d.import.imported_chunks} 个，新生成向量 ${d.new_embeddings} 个。`;await refreshStatus()}catch(e){log.textContent='构建失败：'+e.message}finally{b.disabled=false}}
async function loadBrowser(){const doc=document.getElementById('docFilter'),term=document.getElementById('textFilter').value.trim(),status=document.getElementById('browserStatus');status.textContent='正在读取 SQLite…';try{const d=await api(`/api/database-browser?document_id=${encodeURIComponent(doc.value)}&q=${encodeURIComponent(term)}&offset=${browserOffset}&limit=${browserLimit}`);if(doc.options.length===1){d.documents.forEach(x=>{const o=document.createElement('option');o.value=x.document_id;o.textContent=`${x.document_role==='supplementary'?'SI':'正文'} · ${x.context_title||x.title} · ${x.chunk_count}块`;doc.appendChild(o)})}browserTotal=d.total_chunks;document.getElementById('chunkRows').innerHTML=(d.chunks||[]).map(c=>`<tr><td><strong>${esc(c.context_title||c.title)}</strong><br><span class="muted">DOI ${esc(c.doi||'未识别')}</span></td><td>${c.document_role==='supplementary'?'SI 补充信息':'正文'}<br><span class="muted">${esc((c.section_path||[]).join(' > ')||'未识别章节')} · 第 ${esc(c.page_start??'?')}–${esc(c.page_end??'?')} 页</span></td><td>${esc(c.chunk_id)}<br><span class="muted">第 ${esc(c.ordinal)} 块 · ${esc(c.token_count)} tokens · ${esc(c.char_count)} 字符</span></td><td class="snippet">${esc(c.text_clean)}</td></tr>`).join('')||'<tr><td colspan="4">没有匹配的切片。</td></tr>';document.getElementById('pageInfo').textContent=`显示 ${browserTotal?browserOffset+1:0}–${Math.min(browserOffset+browserLimit,browserTotal)} / ${browserTotal} 块`;document.getElementById('prev').disabled=browserOffset===0;document.getElementById('next').disabled=browserOffset+browserLimit>=browserTotal;const a=d.archived_documents||[];document.getElementById('archiveList').innerHTML=a.length?`<div class="archived"><strong>已归档重复记录（不参与检索）</strong><br>${a.map(x=>`${esc(x.title)} · ${esc(x.doi||'无 DOI')} · ${esc(x.document_role==='supplementary'?'SI':'正文')}<br><span class="muted">${esc(x.archive_reason)} · ${esc(x.archived_at)}</span>`).join('<br><br>')}</div>`:'';status.textContent='数据库读取完成：所有内容均来自本机 SQLite；没有 LLM 调用。'}catch(e){status.textContent='读取失败：'+e.message}}
function resetBrowser(){browserOffset=0;loadBrowser()}function movePage(delta){browserOffset=Math.max(0,browserOffset+delta*browserLimit);loadBrowser()}
const initialChunkQuery=new URLSearchParams(location.search).get('q')||'';document.getElementById('textFilter').value=initialChunkQuery;refreshStatus();loadBrowser();
</script></body></html>"""


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_pdf_name(filename: str) -> str:
    name = Path(urllib.parse.unquote(filename)).name.strip()
    if not name or Path(name).suffix.lower() != ".pdf":
        raise ValueError("只能导入 PDF 文件")
    stem = "".join(
        character if character.isalnum() or character in " ._-()[]" else "_"
        for character in Path(name).stem
    ).strip(" ._")
    if not stem:
        stem = "paper"
    return f"{stem[:90]}.pdf"


def _public_import_task() -> dict:
    with _IMPORT_LOCK:
        return {
            key: value for key, value in _IMPORT_TASK.items()
            if key not in {"pdf_path", "process_id", "log_file"}
        }


def _update_import_task(**changes) -> None:
    with _IMPORT_LOCK:
        _IMPORT_TASK.update(changes)


def _append_import_log(line: str) -> None:
    clean = line.strip()
    if not clean:
        return
    with _IMPORT_LOCK:
        logs = list(_IMPORT_TASK.get("logs", []))
        logs.append(clean)
        _IMPORT_TASK["logs"] = logs[-60:]


def _decode_mixed_process_log(data: bytes) -> str:
    lines: list[str] = []
    for raw_line in data.splitlines():
        try:
            lines.append(raw_line.decode("utf-8"))
        except UnicodeDecodeError:
            lines.append(raw_line.decode("gb18030", errors="replace"))
    return "\n".join(lines)


def _refresh_import_log(log_path: Path) -> str:
    if not log_path.exists():
        return ""
    text = _decode_mixed_process_log(log_path.read_bytes())
    clean_lines = [line.strip() for line in text.replace("\r", "\n").splitlines() if line.strip()]
    with _IMPORT_LOCK:
        _IMPORT_TASK["logs"] = clean_lines[-60:]
    if "Importing stage-one chunks" in text or "增量写入" in text:
        _update_import_task(phase="增量构建检索数据库", progress=80)
    elif "Completed. Open:" in text:
        _update_import_task(phase="清洗切片完成，准备建库", progress=70)
    return text


def _run_import_task(task_id: str, pdf_path: Path) -> None:
    try:
        _update_import_task(
            status="running", phase="MinerU 解析、正文清洗与切片", progress=15,
            started_at=_utc_now(), error=None,
        )
        command = [
            "powershell.exe", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass",
            "-File", str(IMPORT_SCRIPT), "-PdfPath", str(pdf_path), "-SkipOpen",
        ]
        creation_flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        log_path = STAGE1_ROOT / f".import-{task_id}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        with log_path.open("wb", buffering=0) as log_handle:
            process = subprocess.Popen(
                command, cwd=PROJECT_ROOT, stdout=log_handle, stderr=subprocess.STDOUT,
                creationflags=creation_flags,
            )
            _update_import_task(process_id=process.pid)
            while process.poll() is None:
                _refresh_import_log(log_path)
                time.sleep(1)
            return_code = int(process.returncode or 0)
        final_log = _refresh_import_log(log_path)
        if return_code != 0:
            raise RuntimeError(f"PDF 处理进程退出，代码 {return_code}")
        connection = connect_retrieval(DB_PATH)
        try:
            database = retrieval_status(connection)
        finally:
            connection.close()
        _update_import_task(
            status="complete", phase="已完成并加入数据库", progress=100,
            completed_at=_utc_now(), database=database, process_id=None,
            log_file=str(log_path), summary_detected=("成功 1 篇" in final_log),
        )
        try:
            from .spectra import imported
            imported(pdf_path)  # Queue OCR independently of text retrieval.
        except Exception as exc:
            _append_import_log(f"光谱扫描排队失败：{exc}")
    except Exception as error:
        _append_import_log(f"失败：{type(error).__name__}: {error}")
        _update_import_task(
            status="failed", phase="处理失败", progress=100,
            completed_at=_utc_now(), error=f"{type(error).__name__}: {error}", process_id=None,
        )


def _ingested_pdf_for_digest(digest: str) -> dict | None:
    """Find a successfully indexed upload with the same binary digest suffix."""
    if not DB_PATH.exists():
        return None
    connection = connect_retrieval(DB_PATH)
    try:
        for row in connection.execute(
            "SELECT document_id, title, source_pdf FROM documents WHERE source_pdf IS NOT NULL"
        ):
            source_pdf = str(row["source_pdf"] or "")
            if Path(source_pdf).stem.casefold().endswith(f"-{digest}".casefold()):
                return dict(row)
    finally:
        connection.close()
    return None


def _start_import(filename: str, content: bytes) -> dict:
    if len(content) > MAX_PDF_BYTES:
        raise ValueError("PDF 超过 300 MB 限制")
    if not content.startswith(b"%PDF-"):
        raise ValueError("文件内容不是有效 PDF")
    safe_name = _safe_pdf_name(filename)
    digest = hashlib.sha256(content).hexdigest()[:10]
    destination = PDF_UPLOAD_ROOT / f"{Path(safe_name).stem}-{digest}.pdf"
    already_ingested = _ingested_pdf_for_digest(digest)
    duplicate_task: dict | None = None
    with _IMPORT_LOCK:
        if _IMPORT_TASK.get("status") in {"queued", "running"}:
            raise RuntimeError("已有 PDF 正在处理，请完成后再导入下一篇")
        if already_ingested is not None:
            _IMPORT_TASK.clear()
            _IMPORT_TASK.update({
                "id": uuid.uuid4().hex, "status": "complete",
                "phase": "检测到相同PDF，已跳过重复录入", "progress": 100,
                "filename": safe_name, "stored_name": Path(
                    str(already_ingested.get("source_pdf") or "")
                ).name,
                "size_bytes": len(content), "created_at": _utc_now(),
                "started_at": None, "completed_at": _utc_now(), "logs": [
                    f"数据库中已存在：{already_ingested.get('title') or safe_name}"
                ],
                "error": None, "duplicate": True,
                "existing_document_id": already_ingested.get("document_id"),
            })
            duplicate_task = {
                key: value for key, value in _IMPORT_TASK.items()
                if key not in {"pdf_path", "process_id", "log_file"}
            }
        else:
            PDF_UPLOAD_ROOT.mkdir(parents=True, exist_ok=True)
            # The destination name contains the content digest, so an existing file
            # is already the same upload. Reusing it avoids an overwrite on Windows.
            if not destination.exists():
                destination.write_bytes(content)
            task_id = uuid.uuid4().hex
            _IMPORT_TASK.clear()
            _IMPORT_TASK.update({
                "id": task_id, "status": "queued", "phase": "已上传，准备处理", "progress": 5,
                "filename": safe_name, "stored_name": destination.name, "size_bytes": len(content),
                "created_at": _utc_now(), "started_at": None, "completed_at": None,
                "logs": [], "error": None, "pdf_path": str(destination), "process_id": None,
                "duplicate": False,
            })
    if duplicate_task is not None:
        return duplicate_task
    worker = threading.Thread(
        target=_run_import_task, args=(task_id, destination), daemon=True,
        name=f"pdf-import-{task_id[:8]}",
    )
    worker.start()
    return _public_import_task()


def _import_config() -> dict:
    return {
        "max_pdf_bytes": MAX_PDF_BYTES,
        "mineru_installed": (PROJECT_ROOT / ".mineru-venv" / "Scripts" / "mineru.exe").exists(),
        "retrieval_installed": (PROJECT_ROOT / ".retrieval-env" / "Scripts" / "python.exe").exists(),
        "pipeline": ["MinerU", "正文/SI自适应清洗", "摘要弱指导单层切片", "DOI上下文绑定", "增量建库"],
    }


def _append_answer_history(
    question: str, generated: dict, evidence: list[dict], *, test_case: str = "",
    route: str = "single_hop", hops: list[dict] | None = None,
    routing_analysis: dict | None = None, planner: dict | None = None,
    source_scope: dict | None = None,
    history_metadata: dict | None = None,
) -> dict:
    from .evidence_handoff import EvidenceHandoff
    evidence = EvidenceHandoff.bind_stable_ids(evidence)
    record = {
        "id": uuid.uuid4().hex,
        "runtime": runtime_status(),
        "created_at": _utc_now(),
        "test_case": test_case.strip(),
        "question": question,
        "source_scope": source_scope or {},
        "pipeline": "共享Chunks + BM25 + Dense + RRF + Cross Encoder + 自适应多跳 + DeepSeek",
        "route": route,
        "planner": planner or {},
        "hops": hops or [],
        "routing_analysis": routing_analysis or {},
        "answer": generated,
        "evidence": [
            {
                key: item.get(key) for key in (
                    "evidence_id", "chunk_id", "document_id", "title", "doi", "context_id", "document_role",
                    "section_path", "page_start", "page_end", "retrieval_hop", "expansion_stage", "expansion_stages",
                    "evidence_role", "retrieval_lanes", "query_provenance",
                    "route_packet_id", "route_context", "source_branch_hint", "branch_assignment",
                    "source_branch_labels", "source_branch_segments", "protocol_fields",
                    "critical_protocol_evidence", "critical_evidence_group_id",
                    "evidence_ref_id", "source_text_hash", "source_ordinal", "packet_budget_omitted", "selection_reason",
                    "source_quality_flags", "graph_provenance", "plot_id",
                    "text_clean", "bm25_score", "dense_score", "rrf_score", "rerank_score",
                )
            }
            for item in evidence
        ],
    }
    # Only trusted callers supply these persistence fields; HTTP input is not
    # merged into the record. Imported runs retain their original provenance.
    for key in ("id", "created_at", "runtime", "pipeline", "research", "evaluation"):
        if history_metadata and key in history_metadata:
            record[key] = history_metadata[key]
    from .answer_metrics import build_answer_metrics
    record['quantitative_evaluation'] = build_answer_metrics(record)
    ANSWER_HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    serialized = json.dumps(record, ensure_ascii=False)
    with _ANSWER_HISTORY_LOCK:
        if history_metadata and history_metadata.get("id") and ANSWER_HISTORY_PATH.exists():
            with ANSWER_HISTORY_PATH.open(encoding="utf-8") as existing:
                for line in existing:
                    try:
                        saved = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if isinstance(saved, dict) and saved.get("id") == record["id"]:
                        return saved
        with ANSWER_HISTORY_PATH.open("a", encoding="utf-8", newline="\n") as handle:
            handle.write(serialized + "\n")
    return record


def _append_research_history(
    question: str, result: dict, *, test_case: str = "",
    elapsed_seconds: float | None = None, evaluation: dict | None = None,
    imported: bool = False,
) -> dict:
    """Save a complete research response without generating or re-evaluating it."""
    from .research_history import research_history_fields
    generated, metadata = research_history_fields(
        result, elapsed_seconds=elapsed_seconds, evaluation=evaluation, imported=imported,
    )
    evidence = result.get("evidence") or _research_evidence_for_ui(result.get("research_state") or {})
    return _append_answer_history(
        question, generated, evidence,
        test_case=test_case or str(result.get("evaluation_case_id") or ""),
        route="research_design", planner=result.get("plan") or {},
        source_scope=((result.get("research_state") or {}).get("run") or {}).get("user_scope") or {},
        history_metadata=metadata,
    )


def _load_answer_history(limit: int = 20) -> list[dict]:
    if not ANSWER_HISTORY_PATH.exists():
        return []
    with _ANSWER_HISTORY_LOCK:
        lines = ANSWER_HISTORY_PATH.read_text(encoding="utf-8").splitlines()
    records: list[dict] = []
    for line in reversed(lines):
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            records.append(value)
        if len(records) >= limit:
            break
    return records


def _answer_history_summary(record: dict) -> dict:
    """Small list item; full evidence and research state remain at answer-record."""
    answer = record.get("answer") or {}
    text = str(answer.get("text") or "")
    return {
        "id": record.get("id"), "created_at": record.get("created_at"),
        "test_case": record.get("test_case"), "question": record.get("question"),
        "runtime": record.get("runtime") or {},
        "evaluation": {key: (record.get("evaluation") or {}).get(key)
                       for key in ("suite_id", "case_id", "category", "variant")},
        "research": {"present": True} if record.get("research") else None,
        "answer": {
            "output_status": answer.get("output_status"),
            "released": answer.get("released"),
            "error": answer.get("error"),
            "text": text[:600],
            "release_gate": answer.get("release_gate"),
        },
    }


def _source_document_metadata(document_id: str, chunk_id: str = "") -> dict | None:
    """Resolve a cited source through the retrieval DB; never accept a client path."""
    document_id = str(document_id or "").strip()
    chunk_id = str(chunk_id or "").strip()
    if not document_id:
        return None
    connection = connect_retrieval(DB_PATH)
    try:
        document = connection.execute(
            """SELECT document_id, title, doi, document_role, source_pdf
               FROM documents WHERE document_id = ?""",
            (document_id,),
        ).fetchone()
        if document is None:
            return None
        page_start = page_end = None
        if chunk_id:
            chunk = connection.execute(
                """SELECT page_start, page_end FROM chunks
                   WHERE document_id = ? AND chunk_id = ?""",
                (document_id, chunk_id),
            ).fetchone()
            if chunk is not None:
                page_start, page_end = chunk["page_start"], chunk["page_end"]
        source_pdf = PROJECT_ROOT / str(document["source_pdf"] or "")
        original = originals.manifest().get(document_id)
        local_pdf = source_pdf.is_file() and source_pdf.suffix.lower() == ".pdf"
        if original and not local_pdf:
            source_pdf = PDF_UPLOAD_ROOT / original['name']
            local_pdf = source_pdf.is_file()
        return {
            "document_id": document["document_id"],
            "title": document["title"],
            "doi": document["doi"],
            "document_role": document["document_role"],
            "chunk_id": chunk_id,
            "page_start": page_start,
            "page_end": page_end,
            "pdf_available": local_pdf or bool(original),
            "pdf_local": local_pdf,
            "pdf_download": originals.BASE + document_id + ".pdf" if original else None,
            "_pdf_path": source_pdf,
        }
    finally:
        connection.close()


def _load_models(mode: str):
    embedder = None
    reranker = None
    with _MODEL_LOCK:
        if mode != "bm25":
            key = f"embedder:{DEFAULT_EMBEDDING_MODEL}"
            if key not in _MODEL_CACHE:
                _MODEL_CACHE[key] = load_embedder(
                    DEFAULT_EMBEDDING_MODEL, cache_dir=MODEL_CACHE, device="cpu"
                )
            embedder = _MODEL_CACHE[key]
        if mode == "hybrid_rrf_rerank":
            key = f"reranker:{DEFAULT_RERANKER_MODEL}"
            if key not in _MODEL_CACHE:
                _MODEL_CACHE[key] = CrossEncoderReranker(
                    DEFAULT_RERANKER_MODEL, cache_dir=MODEL_CACHE, device="cpu"
                )
            reranker = _MODEL_CACHE[key]
    return embedder, reranker


def _load_paper_index(connection, embedder) -> PaperIndex:
    signature_rows = connection.execute(
        "SELECT document_id,source_hash,context_id,stage1_folder FROM documents ORDER BY document_id"
    ).fetchall()
    signature = hashlib.sha256(json.dumps(
        [tuple(row) for row in signature_rows], ensure_ascii=False,
    ).encode("utf-8")).hexdigest()
    key = f"paper-index:{signature}"
    with _MODEL_LOCK:
        cached = _MODEL_CACHE.get(key)
        if cached is not None:
            return cached
        profiles = load_paper_profiles(connection)
        paper_index = PaperIndex(profiles, embedder, batch_size=8)
        for old_key in [value for value in _MODEL_CACHE if value.startswith("paper-index:")]:
            _MODEL_CACHE.pop(old_key, None)
        _MODEL_CACHE[key] = paper_index
        return paper_index


def _retrieval_source_version() -> str:
    """Fingerprint immutable retrieval sources, excluding query-log writes."""
    connection = connect_retrieval(DB_PATH)
    try:
        documents = [tuple(row) for row in connection.execute(
            "SELECT document_id,source_hash,context_id,document_role FROM documents ORDER BY document_id"
        ).fetchall()]
        index = connection.execute(
            "SELECT index_version,embedding_model,model_revision,chunk_count,document_count "
            "FROM index_runs ORDER BY run_id DESC LIMIT 1"
        ).fetchone()
    finally:
        connection.close()
    return hashlib.sha256(json.dumps(
        {"documents":documents, "index":tuple(index) if index else None},
        ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")).hexdigest()


def _retrieve_report(
    query: str, mode: str, top_k: int, *, doi_filter: str = "",
    query_variants: list[dict] | None = None,
    paper_routing: bool = False,
) -> dict:
    rag_version = _retrieval_source_version()
    cache_key = {
        "query":query, "mode":mode, "top_k":int(top_k), "doi_filter":doi_filter,
        "query_variants":query_variants or [], "paper_routing":bool(paper_routing),
        "rag_version":rag_version, "embedding_model":DEFAULT_EMBEDDING_MODEL,
        "reranker_model":DEFAULT_RERANKER_MODEL,
        "candidate_limits":[BM25_CANDIDATES,DENSE_CANDIDATES,RRF_RERANK_CANDIDATES],
    }
    report = _RESEARCH_ARTIFACT_CACHE.get_text_result(cache_key)
    cache_hit = report is not None
    embedder = reranker = None
    if report is None:
        embedder, reranker = _load_models(mode)
        connection = connect_retrieval(DB_PATH)
        try:
            if paper_routing and mode == "hybrid_rrf_rerank" and not doi_filter:
                paper_index = _load_paper_index(connection, embedder)
                report = retrieve_hierarchical(
                    connection, query, mode="soft_abstract_fallback", paper_index=paper_index,
                    embedder=embedder, reranker=reranker, model_id=DEFAULT_EMBEDDING_MODEL,
                    query_variants=query_variants, paper_candidates=20, chunks_per_paper=2,
                    bm25_candidates=BM25_CANDIDATES, dense_candidates=DENSE_CANDIDATES,
                    rrf_candidates=RRF_RERANK_CANDIDATES, top_k=top_k, rrf_k=60,
                    rerank_batch_size=4, max_chunks_per_context=2, log_query=True,
                )
            else:
                report = retrieve(
                    connection, query, mode, embedder=embedder, reranker=reranker,
                    model_id=DEFAULT_EMBEDDING_MODEL, bm25_candidates=BM25_CANDIDATES,
                    dense_candidates=DENSE_CANDIDATES, rrf_candidates=RRF_RERANK_CANDIDATES, rrf_k=60,
                    rerank_batch_size=4, top_k=top_k, doi_filter=doi_filter,
                    query_variants=query_variants,
                )
        finally:
            connection.close()
        _RESEARCH_ARTIFACT_CACHE.put_text_result(cache_key, report, rag_version=rag_version)
    report = dict(report)
    trace = dict(report.get("retrieval_trace") or {})
    trace["query_cache"] = {"hit":cache_hit, "rag_version":rag_version, "persistent":True}
    report["retrieval_trace"] = trace
    if GRAPH_ENHANCED.get():
        from .graph_bridge import augment_report
        if reranker is None:
            try:
                _, reranker = _load_models('hybrid_rrf_rerank')
            except Exception:
                pass
        graph_lanes=[str(item.get('query') or '').strip() for item in (query_variants or [])
                     if isinstance(item, dict) and item.get('lane') in {'direct','conceptual_bridge'}]
        graph_query=' '.join(dict.fromkeys([query,*[value for value in graph_lanes if value]]))
        report = augment_report(
            report, query, DB_PATH, doi=doi_filter, top_k=top_k,
            reranker=reranker, graph_query=graph_query,
            artifact_cache=_RESEARCH_ARTIFACT_CACHE,
        )
    return report


def _expand_protocol_report(report: dict, *, max_total: int = COMPLEX_SYNTHESIS_MAX_EVIDENCE) -> dict:
    from .design_routing import document_seeds
    seeds = document_seeds(report)
    connection = connect_retrieval(DB_PATH)
    try:
        _, reranker = _load_models('hybrid_rrf_rerank')
        results, expansion = build_route_packets(
            connection, seeds, question=report.get('packet_query', ''),
            scorer=lambda q, docs: reranker.score(q, docs, batch_size=4), max_total=max_total, max_routes=min(12, max_total),
            max_chars=160000 if max_total > 48 else 100000,
            analysis_cache=_RESEARCH_ARTIFACT_CACHE,
        )
    finally:
        connection.close()
    report = dict(report)
    report['candidate_seeds'] = seeds
    report["results"] = results
    report["protocol_context_expansion"] = expansion
    trace = dict(report.get("retrieval_trace") or {})
    trace["protocol_context_expansion"] = expansion
    report["retrieval_trace"] = trace
    return report


def _should_use_research_design(question: str, requested_mode: str, task_type: str) -> bool:
    if requested_mode == "research_design":
        return True
    if requested_mode in {"fact_query", "recipe_reproduction"}:
        return False
    research_language = any(value in question.casefold() for value in (
        "科研构思", "研究方案", "研究假说", "提出假说", "创新方案", "新机制",
        "research hypothesis", "research design", "novel mechanism",
    ))
    requested = (env_value(ENV_PATH, "CHIRAL_RESEARCH_DESIGN_ENABLED") or "0").strip().casefold() in {
        "1", "true", "yes", "on",
    }
    gate = _research_quality_gate()
    enabled = requested and bool(gate.get("default_switch_allowed"))
    return enabled and (task_type == "synthesis_design" or research_language)


def _research_quality_gate() -> dict:
    if not RESEARCH_QUALITY_GATE_PATH.exists():
        return {"status":"missing", "default_switch_allowed":False}
    try:
        payload = json.loads(RESEARCH_QUALITY_GATE_PATH.read_text(encoding="utf-8"))
        gate = payload.get("quality_gate") if isinstance(payload, dict) else None
        if isinstance(gate, dict):
            return {**gate, "default_switch_allowed":bool(
                gate.get("passed") and gate.get("default_switch_allowed")
            )}
    except (OSError, ValueError):
        pass
    return {"status":"invalid_or_not_run", "default_switch_allowed":False}


def _research_scheduler_settings() -> dict:
    requested = env_value(ENV_PATH, "CHIRAL_RESEARCH_BAILIAN_MODE") or "shadow"
    gate = load_scheduler_gate(RESEARCH_SCHEDULER_GATE_PATH)
    return {"requested":requested, "effective":effective_scheduler_mode(requested, gate),
            "gate":gate}


def _record_scheduler_advice(state, output: dict) -> None:
    """Append shadow/active recommendations for later independent human labeling."""
    rows = []
    for round_row in output.get("rounds") or []:
        advice = dict(round_row.get("advice") or {})
        recommended = list(advice.get("actions") or [])
        executed = list(round_row.get("actions") or [])
        first_recommended = dict(recommended[0]) if recommended and isinstance(recommended[0], dict) else {}
        first_executed = dict((executed[0].get("request") or {})) if executed and isinstance(executed[0], dict) else {}
        rows.append({
            "schema_version":"research-scheduler-advice-v1",
            "case_id":f"{state.run.request_id}:R{round_row.get('round')}",
            "created_at":_utc_now(), "goal":state.run.goal,
            "state_fingerprint":state.state_fingerprint(),
            "decision_mode":output.get("decision_mode"),
            "advice_status":advice.get("status"),
            "bailian_action":advice.get("global_choice") or first_recommended.get("action") or "UNCERTAIN",
            "executed_action":first_executed.get("action"),
            "candidate_ids":list(output.get("selected_hypothesis_ids") or []),
            "human_action":None, "unsafe_recommendation":None,
        })
    if not rows:
        return
    RESEARCH_SCHEDULER_ADVICE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with _RESEARCH_ADVICE_LOCK:
        with RESEARCH_SCHEDULER_ADVICE_PATH.open("a", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _research_evidence_for_ui(state: dict) -> list[dict]:
    output = []
    for row in (state.get("evidence") or {}).values():
        output.append({
            "evidence_ref_id": row.get("evidence_ref_id"),
            "chunk_id": row.get("chunk_id"), "document_id": row.get("document_id"),
            "doi": row.get("doi"), "context_id": row.get("context_id"),
            "context_title": row.get("doi") or row.get("context_id") or row.get("document_id"),
            "document_role": "source", "section_path": [],
            "text_clean": row.get("text"), "retrieval_lanes": row.get("source_lanes") or [],
            "evidence_role": "research_shared_evidence",
            **({"plot_id": row["span"]["plot_id"], "document_role": row.get("document_role"),
                "page_start": row["span"]["page"], "page_end": row["span"]["page"],
                "section_path": ["谱图数值", row["span"]["axes"]], "evidence_role":"spectrum_estimate"}
               if "spectra" in row.get("source_lanes", []) and isinstance(row.get("span"),dict)
               and row["span"].get("plot_id") else {}),
        })
    return output


def _run_research_design(question: str, *, doi_filter: str = "", variant: str = "dual_drive",
                         evaluation_case_id: str = "") -> dict:
    from .agentic_llm import (
        critique_research_hypotheses, draft_research_hypotheses, plan_research_question,
    )
    from .decision_assessment import (
        assess_research_answer_with_decision_model, choose_research_actions_with_decision_model,
    )
    from .generator import generate_research_answer
    from .graph_bridge import graph_context
    from .research_controller import ControllerConfig, ResearchAction, ResearchController
    from .research_discovery import discover_graph_operators, discover_text_subquestions
    from .research_pipeline import ResearchPipelineServices, run_research_pipeline
    from .research_state import ResearchStateStore

    api_key = env_value(ENV_PATH, API_KEY_ENV)
    if not api_key:
        raise ValueError("尚未配置 DeepSeek API Key，请先在页面保存")
    base_url = env_value(ENV_PATH, BASE_URL_ENV) or DEFAULT_BASE_URL
    decision_api_key = env_value(ENV_PATH, DECISION_API_KEY_ENV)
    decision_base_url = env_value(ENV_PATH, DECISION_BASE_URL_ENV) or DECISION_DEFAULT_BASE_URL
    decision_workspace = env_value(ENV_PATH, DECISION_WORKSPACE_ID_ENV)
    decision_model = env_value(ENV_PATH, DECISION_MODEL_ENV) or DECISION_DEFAULT_MODEL
    if variant not in {"text_rag", "graph_ideas_rag", "dual_drive"}:
        raise ValueError(f"未知科研对照变体：{variant}")

    def planner(prompt):
        plan_started = time.perf_counter()
        plan_key = {
            "evaluation_case_id":evaluation_case_id, "question":prompt,
            "doi_filter":doi_filter, "model":"deepseek-v4-flash",
            "prompt_version":"nano-research-planner-v1",
        }
        if evaluation_case_id:
            cached = _RESEARCH_ARTIFACT_CACHE.get_evaluation_plan(plan_key)
            if cached is not None:
                cached = dict(cached)
                cached["shared_plan_cost"] = {
                    "api_calls": cached.get("api_calls", 1),
                    "usage": dict(cached.get("usage") or {}),
                    "latency_ms": cached.get("latency_ms", 0),
                    "accounting": "original shared plan; excluded from this run's actual cost",
                }
                cached["evaluation_plan_cache"] = "hit"
                cached["logical_generation_stages"] = 1
                cached["api_calls"] = 0
                cached["llm_called"] = False
                cached["usage"] = {}
                cached["latency_ms"] = round((time.perf_counter() - plan_started) * 1000, 3)
                return cached
        result = plan_research_question(prompt, api_key=api_key, base_url=base_url)
        result["logical_generation_stages"] = 1
        if doi_filter:
            result.setdefault("hard_constraints", []).append(f"strict DOI scope: {doi_filter}")
        if evaluation_case_id:
            stored = dict(result)
            stored["evaluation_plan_cache"] = "miss"
            _RESEARCH_ARTIFACT_CACHE.put_evaluation_plan(plan_key, stored)
            result = stored
        return result

    def retrieve_for_research(*args, **kwargs):
        # A surrounding request can enable graph augmentation. Enforce the
        # ablation inside each worker, where retrieval actually executes.
        token = GRAPH_ENHANCED.set(False) if variant == "text_rag" else None
        try:
            return _retrieve_report(*args, **kwargs)
        finally:
            if token is not None:
                GRAPH_ENHANCED.reset(token)

    def text_discover(plan, subquestions):
        def retrieve_research_text(query, limit):
            report = retrieve_for_research(
                query, "hybrid_rrf_rerank", limit, doi_filter=doi_filter,
                paper_routing=not bool(doi_filter),
            )
            report["packet_query"] = query
            return _expand_protocol_report(report, max_total=min(96, max(24, limit)))
        return discover_text_subquestions(
            subquestions, retrieve_research_text,
            reranked_per_question=60, max_pairs=240,
        )

    def graph_discover(plan):
        if variant == "text_rag":
            return {"results":[], "graph_context":{"status":"disabled_for_text_rag_control",
                    "unvisited_frontier":[]}}
        return discover_graph_operators(
            question, plan, DB_PATH, max_scientific_depth=2,
            max_paths_per_operator=12, max_visited_total=1500, doi=doi_filter,
            artifact_cache=_RESEARCH_ARTIFACT_CACHE,
        )

    def investigate(state, selected):
        scheduler_settings = _research_scheduler_settings()
        controller = ResearchController(ControllerConfig(
            max_rounds=2, max_actions_per_round=2,
            decision_mode=scheduler_settings["effective"],
        ))

        def search_text(request):
            def retrieve_followup(query, limit):
                report = retrieve_for_research(
                    query, "hybrid_rrf_rerank", limit, doi_filter=doi_filter,
                    paper_routing=not bool(doi_filter),
                )
                report["packet_query"] = query
                return _expand_protocol_report(report, max_total=min(96, max(24, limit)))
            return {"text_result": discover_text_subquestions(
                [{"id":"followup", "purpose":"directed_gap", "query":request.query}],
                retrieve_followup, reranked_per_question=120, max_pairs=120,
            )}

        def expand_graph(request):
            if variant == "text_rag":
                return {"status": "failed", "error": "EXPAND_GRAPH disabled for text_rag control"}
            return {"graph_result": graph_context(
                f"{request.graph_entry} {request.path_pattern} {request.gap}", DB_PATH,
                doi=doi_filter, max_hops=4, max_chunks=12,
                artifact_cache=_RESEARCH_ARTIFACT_CACHE,
            )}

        def read_source(request):
            evidence = state.evidence.get(request.source_id)
            if not evidence:
                return {"status":"source_not_found", "evidence":[]}
            connection = connect_retrieval(DB_PATH)
            try:
                from .retrieval_engine_v2 import _make_hits
                hit = _make_hits(connection, [evidence.chunk_id], [], [], [])
                seeds = [value.to_dict() for value in hit]
                expanded, _ = build_route_packets(
                    connection, seeds, question=request.field, max_total=24, max_routes=1,
                    analysis_cache=_RESEARCH_ARTIFACT_CACHE,
                )
            finally:
                connection.close()
            return {"status":"complete", "evidence":expanded}

        def check_prior_art(request):
            from .prior_art import check_external_prior_art
            report = retrieve_for_research(
                request.query, "hybrid_rrf_rerank", 24, doi_filter=doi_filter,
                paper_routing=not bool(doi_filter),
            )
            local_matches = []
            seen = set()
            for row in report.get("results") or []:
                key = str(row.get("doi") or row.get("document_id") or row.get("chunk_id") or "")
                if not key or key in seen:
                    continue
                seen.add(key)
                local_matches.append({
                    "source":"local_corpus", "doi":str(row.get("doi") or ""),
                    "title":str(row.get("title") or row.get("context_title") or ""),
                    "chunk_id":str(row.get("chunk_id") or ""),
                    "evidence_status":"local_source_candidate",
                })
                if len(local_matches) >= 5:
                    break
            external = check_external_prior_art(request.query, rows=5)
            matches = [*local_matches, *(external.get("matches") or [])]
            status = "external_checked" if external.get("status") == "external_checked" else "local_only"
            scope = f"local corpus snapshot; checked {_utc_now()}"
            if status == "external_checked":
                scope += "; " + str(external.get("scope") or "Crossref metadata")
            return {"status":"complete", "text_result":report,
                    "prior_art":{"status":status, "scope":scope, "matches":matches,
                                 "gap":str(external.get("gap") or "")}}

        executors = {
            ResearchAction.READ_SOURCE.value: read_source,
            ResearchAction.SEARCH_TEXT.value: search_text,
            ResearchAction.EXPAND_GRAPH.value: expand_graph,
            ResearchAction.CHECK_PRIOR_ART.value: check_prior_art,
        }
        def advise(current, candidates):
            advice = choose_research_actions_with_decision_model(
                current, candidates, api_key=decision_api_key,
                base_url=decision_base_url, workspace_id=decision_workspace,
                model=decision_model,
            )
            if variant == "text_rag":
                advice = dict(advice)
                actions = advice.get("actions") or []
                excluded = [action for action in actions if isinstance(action, dict)
                            and str(action.get("action", "")).upper() == ResearchAction.EXPAND_GRAPH.value]
                if excluded:
                    advice["excluded_variant_actions"] = excluded
                    advice["actions"] = [action for action in actions if action not in excluded]
                    advice["variant_constraint"] = "text_rag: graph investigation disabled; use text fallback"
            return advice

        output = controller.run(
            state, selected, executors,
            decision_advisor=advise,
        )
        output["scheduler_gate"] = scheduler_settings
        _record_scheduler_advice(state, output)
        return output

    spectral_panel = {}
    def spectra_discover(state):
        panel, hits = numerical_spectra(question, [
            dict(doi=e.doi, chunk_id=e.chunk_id) for e in state.evidence.values()
        ], doi_filter)
        spectral_panel.update(panel)
        return [dict(h, span=dict(plot_id=h["plot_id"], page=h["page_start"],
                     axes=h["section_path"][-1]), source_quality_flags=["curve_estimate"]) for h in hits]

    services = ResearchPipelineServices(
        spectra_discover=spectra_discover,
        planner=planner,
        text_discover=text_discover,
        graph_discover=graph_discover,
        draft_hypotheses=lambda context: draft_research_hypotheses(
            question, context, api_key=api_key, base_url=base_url,
        ),
        investigate=investigate,
        critique=lambda context: critique_research_hypotheses(
            context, api_key=api_key, base_url=base_url,
        ),
        final_writer=lambda context: generate_research_answer(
            context, api_key=api_key, base_url=base_url,
        ),
        final_assessment=lambda state, answer: assess_research_answer_with_decision_model(
            state, answer, api_key=decision_api_key, base_url=decision_base_url,
            workspace_id=decision_workspace, model=decision_model,
        ),
        generation_scheduler=shared_generation_scheduler(),
        variant=variant,
    )
    result = run_research_pipeline(
        question, services,
        versions={"runtime":VERSION, "retrieval_schema":"retrieval-v2-doi-context",
                  "graph_contract":"graph-reader-v2", "research_prompts":"v1"},
        user_scope={"doi":doi_filter or None, "strict":bool(doi_filter)},
        store=ResearchStateStore(PROJECT_ROOT / "data" / "retrieval" / "research_runs.sqlite"),
    )
    result.update(spectral_panel)
    result["evidence"] = _research_evidence_for_ui(result["research_state"])
    result["answer"]["decision_assessment"] = result["assessment"]
    result["research_artifact_cache"] = _RESEARCH_ARTIFACT_CACHE.stats()
    result["evaluation_case_id"] = evaluation_case_id or None
    return result


def _generation_config() -> dict:
    prompt_id, _ = active_system_prompt(PROJECT_ROOT)
    synthesis_prompt_id, _ = active_synthesis_instructions(PROJECT_ROOT)
    quality_gate = _research_quality_gate()
    scheduler_settings = _research_scheduler_settings()
    auto_requested = (env_value(ENV_PATH, "CHIRAL_RESEARCH_DESIGN_ENABLED") or "0").strip().casefold() in {"1","true","yes","on"}
    return {
        "configured": bool(env_value(ENV_PATH, API_KEY_ENV)),
        "provider": "DeepSeek",
        "base_url": env_value(ENV_PATH, BASE_URL_ENV) or DEFAULT_BASE_URL,
        "decision": {
            "configured": bool(
                env_value(ENV_PATH, DECISION_API_KEY_ENV)
                and decision_endpoint(
                    env_value(ENV_PATH, DECISION_BASE_URL_ENV) or DECISION_DEFAULT_BASE_URL,
                    env_value(ENV_PATH, DECISION_WORKSPACE_ID_ENV),
                )
            ),
            "provider": "阿里云百炼",
            "region": "华北2（北京）",
            "model": env_value(ENV_PATH, DECISION_MODEL_ENV) or DECISION_DEFAULT_MODEL,
            "role": "有限调查动作建议；仅在人类对照门禁通过且显式请求 active 后控制调度；最终评价不控制答案输出",
            "scheduler": scheduler_settings,
        },
        "profiles": [profile.public_dict() for profile in GENERATION_PROFILES.values()],
        "prompt_id": prompt_id,
        "synthesis_prompt_id": synthesis_prompt_id,
        "research_design": {
            "preview_available": True,
            "auto_route_requested": auto_requested,
            "auto_route_enabled": bool(auto_requested and quality_gate.get("default_switch_allowed")),
            "feature_flag": "CHIRAL_RESEARCH_DESIGN_ENABLED",
            "default_switch_requires_quality_gate": True,
            "quality_gate": quality_gate,
            "artifact_cache": _RESEARCH_ARTIFACT_CACHE.stats(),
            "generation_scheduler": shared_generation_scheduler().metrics(),
        },
        "synthesis_optimization": {
            "optimizer": "DSPy GEPA",
            "feedback_queue": "data/prompt_optimization/synthesis/human_review_queue.jsonl",
            "dataset": "data/prompt_optimization/synthesis/synthesis_seedset_v0.1.jsonl",
            "promotion_requires_domain_review": True,
            "frozen_test_minimum": 6,
        },
        "prompt_manifest": prompt_manifest(),
        "prompt_family": prompt_family_manifest(PROJECT_ROOT),
        "agent_prompts": agent_prompt_manifest(),
    }


def _gold_evaluation_metrics() -> dict:
    """Return live metrics derived from the current human final-gold JSONL."""
    path = PROJECT_ROOT / EXPERT_GOLD_RELATIVE_PATH
    if not path.exists():
        return {"available": False, "message": str(EXPERT_GOLD_RELATIVE_PATH)}
    rows: list[dict] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(value, dict):
            rows.append(value)
    counts = Counter(str(row.get("expert_final_label") or "") for row in rows)
    tp, tn, fp, fn = (counts.get(name, 0) for name in ("TP", "TN", "FP", "FN"))
    metrics = qautoeval_metrics(tp, tn, fp, fn)
    total = metrics["total"]
    ratio = lambda numerator: None if not total else round(numerator / total, 6)
    metrics.update({
        "citation_support_rate": ratio(tp + tn),
        "incorrect_rate": ratio(tn + fn),
    })

    verifier: dict = {
        "hallucinations_captured": None, "hallucinations_missed": None,
        "hallucination_capture_rate": None, "source": "not_evaluated",
    }
    run_root = PROJECT_ROOT / "data" / "prompt_optimization" / "runs"
    reports = sorted(run_root.glob("verifier_gold_*/report.json"), reverse=True) if run_root.exists() else []
    if reports:
        try:
            report = json.loads(reports[0].read_text(encoding="utf-8"))
            frozen = report.get("candidate_test") or {}
            verifier.update({
                "hallucinations_captured": frozen.get("hallucinations_captured"),
                "hallucinations_missed": frozen.get("hallucinations_missed"),
                "hallucination_capture_rate": frozen.get("hallucination_capture_rate"),
                "accuracy": frozen.get("accuracy"),
                "source": "doi_disjoint_frozen_test",
            })
        except (OSError, ValueError, TypeError):
            pass
    final_release = None
    final_path = PROJECT_ROOT / "data/evaluation_runs/latest_final_release_report.json"
    if final_path.exists():
        try:
            final_report = json.loads(final_path.read_text(encoding="utf-8"))
            final_release = {
                "run_id": final_report.get("run_id"),
                "created_at": final_report.get("created_at"),
                "release_threshold": final_report.get("release_threshold"),
                **(final_report.get("metrics") or {}),
            }
        except (OSError, ValueError, TypeError):
            final_release = None
    return {
        "available": True,
        "counts": {name: counts.get(name, 0) for name in ("TP", "TN", "FP", "FN")},
        "metrics": metrics,
        "verifier": verifier,
        "final_release": final_release,
        "sampling": {
            "type": "expert_calibration_and_stress_test",
            "calibration": 48, "disputes": 32, "audit": 20,
            "note": (
                "48题用于四格校准，32题富集争议/高风险案例，20题用于自动通过抽检；"
                "因此不代表线上自然问题分布，但能真实暴露被选样本中的引用与正确性问题。"
            ),
        },
        "updated_at": datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat(),
        "source": str(EXPERT_GOLD_RELATIVE_PATH).replace("\\", "/"),
    }


def _complex_synthesis_evaluation() -> dict:
    cases = [json.loads(line) for line in COMPLEX_SYNTHESIS_SET_PATH.read_text(encoding="utf-8").splitlines() if line.strip()] if COMPLEX_SYNTHESIS_SET_PATH.exists() else []
    history = _load_answer_history(1000000)
    linked_ids = {}
    if COMPLEX_SYNTHESIS_STATUS_PATH.exists():
        try:
            snapshot = json.loads(COMPLEX_SYNTHESIS_STATUS_PATH.read_text(encoding="utf-8"))
            linked_ids = {x.get("case_id"): x.get("history_id") for x in snapshot.get("cases", [])}
        except (OSError, ValueError):
            pass
    output = []
    for case in cases:
        record = next((r for r in history if r.get("id") == linked_ids.get(case["case_id"]) or r.get("test_case") == "complex_" + case["case_id"] or r.get("question", "").strip() == case["question"].strip()), None)
        item = {**case, "status": "pending", "status_label": "尚无可追溯作答记录"}
        if record:
            answer = record.get("answer") or {}
            released = bool(answer.get("released"))
            assessed = (answer.get("decision_assessment") or {}).get("status") == "complete"
            failed = answer.get("output_status") == "execution_failed"
            item.update({"status": "failed" if failed else "completed",
                         "status_label": "运行失败" if failed else "答案已输出，百炼判断完成" if assessed else "答案已输出，百炼判断未完成",
                         "history_id": record["id"], "created_at": record.get("created_at"),
                         "runtime_version": (record.get("runtime") or {}).get("version", "历史版本未知"),
                         "error": answer.get("error"), "result": {
                             "answerability": answer.get("answerability"), "released": released,
                             "overall_grip": (answer.get("decision_assessment") or {}).get("overall_grip"),
                             "hop_count": len(record.get("hops") or []), "evidence_count": len(record.get("evidence") or []),
                             "repair_round_count": len(answer["repair_rounds"]) if "repair_rounds" in answer else "未记录",
                             "completeness": ((answer.get("structured_response") or {}).get("design_completeness") or {}).get("score"),
                             "answer": answer.get("text"),
                             "missing_information": (answer.get("structured_response") or {}).get("missing_information", []),
                         }})
        output.append(item)
    return {"total": len(output), "cases": output, "top_k_per_hop": COMPLEX_SYNTHESIS_EVIDENCE_TOP_K,
            "completed": sum(x["status"] == "completed" for x in output),
            "verified": sum(bool((x.get("result") or {}).get("released")) for x in output),
            "failed": sum(x["status"] == "failed" for x in output), "blocked": 0,
            "pending": sum(x["status"] == "pending" for x in output)}


from .spectra.numeric import collect as numerical_spectra
from .spectra.catalog import statistics as spectrum_statistics
from . import originals

class RAGRequestHandler(BaseHTTPRequestHandler):
    server_version = "ScientificRAGWorkbench/" + VERSION

    def _json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _body_json(self) -> dict:
        length = min(int(self.headers.get("Content-Length", "0")), 1024 * 1024)
        return json.loads(self.rfile.read(length).decode("utf-8") or "{}")

    def _body_bytes(self, maximum: int) -> bytes:
        from .upload_body import read_upload
        return read_upload(self.rfile, self.headers, maximum)

    @staticmethod
    def _status() -> dict:
        connection = connect_retrieval(DB_PATH)
        try:
            return retrieval_status(connection)
        finally:
            connection.close()

    def do_GET(self) -> None:  # noqa: N802
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path == "/spectra":
            data = (PROJECT_ROOT / "src/chiral_rag/spectra/index.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        from .readable_science import readable_html
        if parsed.path == '/reports/completeness':
            report_path = PROJECT_ROOT / 'data/reports/database_completeness_remaining_20260910.html'
            if not report_path.exists():
                self.send_error(404)
                return
            data = readable_html(report_path.read_text(encoding='utf-8')).encode('utf-8')
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers();self.wfile.write(data)
            return
        if parsed.path == '/reports/full-recheck':
            report_path = PROJECT_ROOT / 'data/reports/full_corpus_recheck_20260908.html'
            if not report_path.exists():
                self.send_error(404)
                return
            page = report_path.read_text(encoding='utf-8')
            records_path = PROJECT_ROOT / 'data/repair_backups/full_recheck_20260908/results.json'
            for record in json.loads(records_path.read_text(encoding='utf-8')):
                if record.get('folder'):
                    page=page.replace((Path(record['folder'])/'09_verified_chunks.html').as_uri(),'/reports/recheck-chunks?sha='+record['sha256'])
            data=page.encode('utf-8')
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers();self.wfile.write(data)
            return
        if parsed.path == '/reports/recheck-chunks':
            sha=urllib.parse.parse_qs(parsed.query).get('sha',[''])[0]
            records_path=PROJECT_ROOT/'data/repair_backups/full_recheck_20260908/results.json'
            records=json.loads(records_path.read_text(encoding='utf-8')) if records_path.exists() else []
            record=next((r for r in records if r['sha256']==sha),None)
            if not record or not record.get('folder'):
                self.send_error(404);return
            artifact=Path(record['folder'])/'09_verified_chunks.html'
            if not artifact.exists():
                self.send_error(404);return
            page=artifact.read_text(encoding='utf-8').replace((Path(__file__).parent/'static').as_uri()+'/', '/static/science/')
            data=page.encode('utf-8')
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers();self.wfile.write(data)
            return
        if parsed.path in {'/static/science/tex-svg-full.js', '/static/science/readable-science.js', '/static/science/workbench-audit.js', '/static/science/graph-integration.js', '/static/science/workbench-ui.js'}:
            asset = Path(__file__).parent / 'static' / parsed.path.rsplit('/', 1)[-1]
            data = asset.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'application/javascript; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path in {"/", "/retrieval"}:
            data = readable_html(INDEX_HTML.replace("</body>", '<script src="/static/science/workbench-audit.js"></script><script src="/static/science/graph-integration.js"></script><script src="/static/science/workbench-ui.js"></script></body>')).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path == "/database":
            report_links = '<p><a href="/reports/completeness" target="_blank">查看数据库完整性终审</a> · <a href="/reports/full-recheck" target="_blank">查看全目录逐篇重切记录</a></p>'
            data = readable_html(DATABASE_HTML.replace('<h2>数据流</h2>', report_links+'<h2>数据流</h2>')).encode("utf-8")
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        if parsed.path == "/api/model-ready":
            try:
                _load_models("hybrid_rrf_rerank")
            except Exception as exc:
                self._json({"ready": False, "error": str(exc)}, 503)
                return
            self._json({"ready": True})
            return
        if parsed.path == "/api/health":
            self._json({"status": "ok", "app": "scientific-retrieval", **runtime_status()})
            return
        if parsed.path == "/api/answer-record":
            record_id = urllib.parse.parse_qs(parsed.query).get("id", [""])[0]
            record = next((r for r in _load_answer_history(1000000) if r.get("id") == record_id), None)
            from .answer_metrics import build_answer_metrics, VERSION as METRICS_VERSION
            if record and (record.get('quantitative_evaluation') or {}).get('schema_version') != METRICS_VERSION:
                record['quantitative_evaluation'] = build_answer_metrics(record)
                record['quantitative_evaluation']['historical_recalculation'] = True
            self._json(record or {"error": "记录不存在"}, 200 if record else 404)
            return
        if parsed.path in {"/api/source-metadata", "/api/source-pdf"}:
            parameters = urllib.parse.parse_qs(parsed.query)
            metadata = _source_document_metadata(
                parameters.get("document_id", [""])[0],
                parameters.get("chunk_id", [""])[0],
            )
            if metadata is None:
                self._json({"error": "未找到对应文献"}, 404)
                return
            if parsed.path == "/api/source-metadata":
                self._json({key: value for key, value in metadata.items() if key != "_pdf_path"})
                return
            pdf_path = metadata["_pdf_path"]
            if not metadata["pdf_available"]:
                self._json({"error": "该文献没有可用的本地 PDF"}, 404)
                return
            if metadata['pdf_download'] and (not metadata['pdf_local'] or pdf_path.parent == PDF_UPLOAD_ROOT):
                try:
                    pdf_path = originals.obtain(metadata['document_id'], PDF_UPLOAD_ROOT)
                except (OSError, ValueError):
                    self._json({"error": "无法取得校验通过的 PDF，请检查网络或同名文件。",
                                "download": metadata['pdf_download']}, 502)
                    return
            size = pdf_path.stat().st_size
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "application/pdf")
            self.send_header("Content-Disposition", f'inline; filename="{metadata["document_id"]}.pdf"')
            self.send_header("Cache-Control", "private, max-age=300")
            self.send_header("Content-Length", str(size))
            self.end_headers()
            with pdf_path.open("rb") as handle:
                while block := handle.read(1024 * 1024):
                    self.wfile.write(block)
            return
        if parsed.path == "/api/generation-config":
            self._json(_generation_config())
            return
        if parsed.path == "/api/deepseek-check":
            path = PROJECT_ROOT / "data" / "retrieval" / "connection_check.json"
            self._json(json.loads(path.read_text(encoding="utf-8")) if path.exists() else {"note": "尚未检测"})
            return
        if parsed.path == "/api/gold-metrics":
            self._json(_gold_evaluation_metrics())
            return
        if parsed.path == "/api/complex-synthesis-eval":
            self._json(_complex_synthesis_evaluation())
            return
        if parsed.path == "/api/import-config":
            self._json(_import_config())
            return
        if parsed.path == "/api/import-task":
            self._json(_public_import_task())
            return
        if parsed.path == "/api/answer-history":
            parameters = urllib.parse.parse_qs(parsed.query)
            limit = min(max(int(parameters.get("limit", [20])[0]), 1), 100)
            self._json({"records": [_answer_history_summary(row)
                                   for row in _load_answer_history(limit)]})
            return
        if parsed.path == "/api/documents":
            connection = connect_retrieval(DB_PATH)
            try:
                self._json({"documents": document_catalog(connection)})
            finally:
                connection.close()
            return
        if parsed.path == "/api/database-browser":
            parameters = urllib.parse.parse_qs(parsed.query)
            document_id = str(parameters.get("document_id", [""])[0])
            term = str(parameters.get("q", [""])[0])
            offset = max(int(parameters.get("offset", [0])[0]), 0)
            limit = min(max(int(parameters.get("limit", [50])[0]), 1), 100)
            connection = connect_retrieval(DB_PATH)
            try:
                self._json(database_browser(connection, document_id, term, offset, limit))
            finally:
                connection.close()
            return
        if parsed.path == "/api/status":
            try:
                self._json({**self._status(), "spectra": spectrum_statistics()})
            except Exception as error:
                self._json({"error": f"{type(error).__name__}: {error}"}, 500)
            return
        self.send_error(404)

    @request_scoped
    def do_POST(self) -> None:  # noqa: N802
        payload = {}
        try:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/api/import-pdf":
                filename = self.headers.get("X-Filename", "")
                if not filename:
                    raise ValueError("缺少 PDF 文件名")
                content = self._body_bytes(MAX_PDF_BYTES)
                self._json(_start_import(filename, content), HTTPStatus.ACCEPTED)
                return
            payload = self._body_json()
            if parsed.path == "/api/spectra":
                from .spectra import api
                try:
                    if self.headers.get_content_type() != "application/json":
                        raise ValueError("请使用 JSON")
                    self._json(api(payload))
                except Exception as exc:
                    self._json({"error": str(exc)}, 400)
                return
            if self.path == '/api/graph-preview':
                question = str(payload.get('question') or payload.get('query') or '').strip()
                if not question:
                    raise ValueError('问题不能为空')
                api_key = env_value(ENV_PATH, API_KEY_ENV)
                if not api_key:
                    raise ValueError('尚未配置 DeepSeek API Key，无法复用 RAG 中英文查询规划器')
                doi_filter = str(payload.get('doi') or '').strip()
                top_k = min(max(int(payload.get('top_k', 8)), 3), 20)
                planner_error = None
                try:
                    plan = plan_question(question, api_key=api_key,
                        base_url=env_value(ENV_PATH, BASE_URL_ENV) or DEFAULT_BASE_URL,
                        project_root=PROJECT_ROOT)
                except Exception as error:
                    # A preview is a read-only diagnostic and must remain useful
                    # when the paid planner is temporarily unavailable.  The
                    # original question still goes through local retrieval and
                    # graph matching; no generated answer is fabricated.
                    planner_error = f'{type(error).__name__}: {error}'
                    plan = {
                        'task_type': 'planner_unavailable', 'entities': [],
                        'retrieval_lanes': [], 'prompt_id': None,
                    }
                lanes = list(plan.get('retrieval_lanes') or [])
                token = GRAPH_ENHANCED.set(True)
                try:
                    report = _retrieve_report(question, 'hybrid_rrf_rerank', top_k,
                                              doi_filter=doi_filter, query_variants=lanes)
                finally:
                    GRAPH_ENHANCED.reset(token)
                self._json({
                    'results': report.get('results') or [],
                    'graph_context': report.get('graph_context') or {},
                    'query_plan': {
                        'task_type': plan.get('task_type'),
                        'entities': plan.get('entities') or [],
                        'retrieval_lanes': lanes,
                        'prompt_id': plan.get('prompt_id'),
                        'fallback': planner_error is not None,
                        'error': planner_error,
                    },
                })
                return
            if self.path == '/api/graph-context':
                from .graph_bridge import graph_context
                question = str(payload.get('question') or payload.get('query') or '').strip()
                if not question:
                    raise ValueError('问题不能为空')
                self._json(graph_context(
                    question, DB_PATH, doi=str(payload.get('doi') or '').strip(),
                    max_hops=payload.get('max_hops', 2), max_chunks=payload.get('top_k', 12),
                    artifact_cache=_RESEARCH_ARTIFACT_CACHE,
                ))
                return
            if self.path == '/api/synthesis-success-estimate':
                from .content_quality import success_estimate
                if payload.get('comparable_independent_trials') is not True or not str(payload.get('criterion') or '').strip():
                    self._json({'error':'请给出成功标准，并确认条件可比、独立试验且包含全部失败记录'}, 400)
                    return
                try:
                    result = success_estimate(payload.get('successes'), payload.get('trials'))
                except ValueError as error:
                    self._json({'error':str(error)}, 400)
                    return
                self._json({**result, 'criterion':str(payload['criterion'])})
                return
            if self.path == "/api/deepseek-check":
                base = env_value(ENV_PATH, BASE_URL_ENV) or DEFAULT_BASE_URL
                key = env_value(ENV_PATH, API_KEY_ENV)
                started = time.perf_counter()
                result = {"checked_at": _utc_now(), "endpoint": base, "route": network_route(base), "runtime": runtime_status()}
                try:
                    request = urllib.request.Request(base.rstrip("/") + "/models", headers={"Authorization": "Bearer " + key})
                    with deepseek_open(request, timeout=15) as response:
                        result.update({"ok": True, "http_status": response.status, "models": [m.get("id") for m in json.load(response).get("data", [])]})
                except Exception as error:
                    result.update({"ok": False, "error": str(error).replace(key, "[redacted]") if key else str(error)})
                result["elapsed_ms"] = round((time.perf_counter() - started) * 1000)
                path = PROJECT_ROOT / "data" / "retrieval" / "connection_check.json"
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
                self._json(result)
                return
            if self.path == "/api/build-index":
                report = build_retrieval_index(
                    STAGE1_ROOT, DB_PATH, model_id=DEFAULT_EMBEDDING_MODEL,
                    model_cache=MODEL_CACHE, batch_size=2, device="cpu",
                )
                self._json(report)
                return
            if self.path == "/api/pair-si":
                supplementary_document_id = str(
                    payload.get("supplementary_document_id", "")
                )
                main_document_id = str(payload.get("main_document_id", ""))
                connection = connect_retrieval(DB_PATH)
                try:
                    result = pair_supplementary_document(
                        connection, supplementary_document_id, main_document_id,
                    )
                    result["status"] = retrieval_status(connection)
                    self._json(result)
                finally:
                    connection.close()
                return
            if self.path == "/api/archive-document":
                document_id = str(payload.get("document_id", ""))
                reason = str(payload.get("reason", "人工确认重复：保留新版解析"))
                connection = connect_retrieval(DB_PATH)
                try:
                    result = archive_document(connection, document_id, reason)
                    result["status"] = retrieval_status(connection)
                    self._json(result)
                finally:
                    connection.close()
                return
            if self.path == "/api/synthesis-compliance":
                records = payload.get("records")
                if not isinstance(records, list):
                    raise ValueError("records 必须是包含标准1/标准2人工标签的数组")
                result = compliance_scores(records)
                result["prompt_id"] = SYNTHESIS_PROMPT_ID
                result["standard2_label_note"] = "N=未包含表征数据（符合）；Y=包含表征数据（不符合）"
                self._json(result)
                return
            if self.path == "/api/qautoeval-metrics":
                self._json(qautoeval_metrics(
                    int(payload.get("tp", 0)), int(payload.get("tn", 0)),
                    int(payload.get("fp", 0)), int(payload.get("fn", 0)),
                    hallucinations_captured=(
                        int(payload["hallucinations_captured"])
                        if payload.get("hallucinations_captured") is not None else None
                    ),
                    hallucinations_missed=(
                        int(payload["hallucinations_missed"])
                        if payload.get("hallucinations_missed") is not None else None
                    ),
                ))
                return
            if self.path == "/api/search":
                GRAPH_ENHANCED.set(payload.get('graph_enhanced') is True)
                query = str(payload.get("query", "")).strip()
                if not query:
                    raise ValueError("问题不能为空")
                mode = str(payload.get("mode", "hybrid_rrf_rerank"))
                if mode not in RETRIEVAL_MODES:
                    raise ValueError(f"未知检索模式：{mode}")
                top_k = min(max(int(payload.get("top_k", DEFAULT_EVIDENCE_TOP_K)), 1), 30)
                doi_filter = str(payload.get("doi", "")).strip()
                report = _retrieve_report(query, mode, top_k, doi_filter=doi_filter)
                self._json({**report, **numerical_spectra(query, report.get("results", []), doi_filter)[0]})
                return
            if self.path == "/api/generation-config":
                api_key = str(payload.get("api_key", "")).strip()
                decision_api_key = str(payload.get("decision_api_key", "")).strip()
                decision_workspace_id = str(payload.get("decision_workspace_id", "")).strip()
                if not api_key and not decision_api_key and not decision_workspace_id:
                    raise ValueError("没有提供要保存的模型配置")
                if api_key:
                    if len(api_key) < 10 or any(character.isspace() for character in api_key):
                        raise ValueError("DeepSeek API Key 格式不正确")
                    save_env_value(ENV_PATH, API_KEY_ENV, api_key)
                if decision_api_key:
                    if len(decision_api_key) < 10 or any(character.isspace() for character in decision_api_key):
                        raise ValueError("百炼 API Key 格式不正确")
                    save_env_value(ENV_PATH, DECISION_API_KEY_ENV, decision_api_key)
                if decision_workspace_id:
                    if not (3 <= len(decision_workspace_id) <= 128) or any(
                        not (character.isalnum() or character in "-_")
                        for character in decision_workspace_id
                    ):
                        raise ValueError("百炼 Workspace ID 格式不正确")
                    save_env_value(ENV_PATH, DECISION_WORKSPACE_ID_ENV, decision_workspace_id)
                decision_configured = bool(
                    env_value(ENV_PATH, DECISION_API_KEY_ENV)
                    and env_value(ENV_PATH, DECISION_WORKSPACE_ID_ENV)
                )
                self._json({
                    "saved": True,
                    "configured": bool(env_value(ENV_PATH, API_KEY_ENV)),
                    "decision_configured": decision_configured,
                })
                return
            if self.path == "/api/answer":
                GRAPH_ENHANCED.set(payload.get('graph_enhanced') is True)
                timings = RequestTimings()
                evidence = []
                question = str(payload.get("question", "")).strip()
                if not question:
                    raise ValueError("问题不能为空")
                requested_profile_id = str(payload.get("profile", "fast"))
                task_type = infer_nano_task(question)
                requested_task_mode = str(payload.get("task_mode", "auto"))
                if requested_task_mode not in {"auto", "research_design", "fact_query", "recipe_reproduction"}:
                    raise ValueError(f"未知任务模式：{requested_task_mode}")
                synthesis_design = task_type == "synthesis_design"
                synthesis_task = task_type in {"synthesis_design", "synthesis_conditions"}
                doi_filter = str(payload.get("doi", "")).strip()
                if _should_use_research_design(question, requested_task_mode, task_type):
                    research_variant = str(payload.get("research_variant", "dual_drive"))
                    research_result = timings.call("research_design", _run_research_design,
                        question, doi_filter=doi_filter, variant=research_variant,
                        evaluation_case_id=str(payload.get("evaluation_case_id") or ""),
                    )
                    history_record = _append_research_history(
                        question, research_result, test_case=str(payload.get("test_case") or ""),
                        elapsed_seconds=timings.summary()["total_ms"] / 1000,
                    )
                    research_result["history_id"] = history_record["id"]
                    self._json(research_result)
                    return
                profile_id = requested_profile_id
                if profile_id not in GENERATION_PROFILES:
                    raise ValueError(f"未知回答模式：{profile_id}")
                api_key = env_value(ENV_PATH, API_KEY_ENV)
                if not api_key:
                    raise ValueError("尚未配置 DeepSeek API Key，请先在页面保存")
                # Obvious single-hop questions skip the Planner LLM. Complex questions
                # are planned before retrieval; every reranked hop is audited separately.
                top_k = min(max(int(payload.get("top_k", DEFAULT_EVIDENCE_TOP_K)), 3), 20)
                if synthesis_design:
                    top_k = COMPLEX_SYNTHESIS_EVIDENCE_TOP_K
                base_url = env_value(ENV_PATH, BASE_URL_ENV) or DEFAULT_BASE_URL
                plan = timings.call("planner", plan_question,
                    question, api_key=api_key, base_url=base_url, project_root=PROJECT_ROOT,
                )
                if doi_filter:
                    constraints = dict(plan.get("constraints") or {})
                    constraints["doi"] = [doi_filter]
                    plan["constraints"] = constraints
                    plan["source_scope"] = {"doi": doi_filter, "strict": True}
                from .design_routing import task_contract, document_seeds
                task_type = plan.get('task_type') or task_type
                synthesis_design = task_type == 'synthesis_design'
                synthesis_task = task_type in ('synthesis_design', 'synthesis_conditions')
                plan['task_contract'] = task_contract(question, plan)
                plan['task_contract'].update({
                    'question_type': plan.get('question_type'),
                    'hop_type': plan.get('hop_type'),
                })
                evidence_budget = COMPLEX_SYNTHESIS_MAX_EVIDENCE if synthesis_design else 48
                plan['task_contract']['budget_policy'] = {
                    'mode': 'quality_first' if synthesis_design else 'standard',
                    'max_evidence_chunks': evidence_budget,
                    'max_evidence_characters': 160000 if synthesis_design else 100000,
                    'max_answer_tokens': 16000 if synthesis_design else 8000,
                    'note': '上限不是必须填满；按实际候选补全使用。保留独立核验，不以预算增加认定方案完整。',
                }
                retrieval_lanes = list(plan.get("retrieval_lanes") or [])
                if doi_filter:
                    # A strict single-paper scope is intentionally not widened
                    # to other material systems.
                    retrieval_lanes = [item for item in retrieval_lanes if item.get("lane") == "direct"]
                initial_query = question
                retrieval_report = timings.call("retrieval", _retrieve_report,
                    initial_query, "hybrid_rrf_rerank", top_k, doi_filter=doi_filter,
                    query_variants=retrieval_lanes, paper_routing=synthesis_design,
                )
                retrieval_report["executed_queries"] = [
                    str(item.get("query") or "").strip()
                    for item in (retrieval_report.get("retrieval_trace") or {}).get("query_lanes") or []
                    if str(item.get("query") or "").strip()
                ]
                if synthesis_task:
                    retrieval_report['packet_query'] = ' '.join(x.get('query','') for x in retrieval_lanes) or question
                    retrieval_report = timings.call("protocol_expansion", _expand_protocol_report, retrieval_report, max_total=evidence_budget)
                packet_reports = [retrieval_report.get('protocol_context_expansion')] if synthesis_task else []
                def organize_packets(items):
                    report = timings.call('protocol_expansion', _expand_protocol_report, {
                        'results': items, 'packet_query': retrieval_report.get('packet_query', question)}, max_total=evidence_budget)
                    packet_reports.append(report.get('protocol_context_expansion'))
                    return report
                from .evidence_handoff import EvidenceHandoff
                handoff = EvidenceHandoff()
                repair_evidence_audits = []
                initial_audit = timings.call("auditor", audit_evidence,
                    question, plan, retrieval_report["results"], api_key=api_key,
                    base_url=base_url, project_root=PROJECT_ROOT,
                )
                handoff.record(retrieval_report['results'], initial_audit)
                def retrieve_hop(query: str, hop_top_k: int) -> dict:
                    report = timings.call("retrieval", _retrieve_report,
                        query, "hybrid_rrf_rerank", hop_top_k, doi_filter=doi_filter,
                        paper_routing=synthesis_design,
                    )
                    if synthesis_task:
                        report['candidate_seeds'] = document_seeds(report)
                    return report

                def audit_hop(query: str, hop_plan: dict, hop_evidence: list[dict]) -> dict:
                    audit = timings.call("auditor", audit_evidence,
                        query, hop_plan, hop_evidence, api_key=api_key,
                        base_url=base_url, project_root=PROJECT_ROOT,
                    )
                    return handoff.record(hop_evidence, audit)

                numerical_panel = {}
                def generate_final(query: str, hop_evidence: list[dict], *, stage='generator', reviewer_feedback=None) -> dict:
                    nonlocal evidence, numerical_panel
                    if not any(e.get('plot_id') for e in hop_evidence):
                        numerical_panel, readings = numerical_spectra(question, hop_evidence, doi_filter)
                        hop_evidence.extend(readings)
                    # Preserve retrieved sources even if the final model call fails
                    # before run_agentic_rag can return its result.
                    evidence = EvidenceHandoff.bind_stable_ids(hop_evidence)
                    def refresh_audit():
                        audit = timings.call('auditor', audit_evidence, query, plan, hop_evidence,
                            api_key=api_key, base_url=base_url, project_root=PROJECT_ROOT)
                        repair_evidence_audits.append(audit)
                        return audit
                    audit = handoff.before_answer(hop_evidence, refresh_audit)
                    feedback = dict(reviewer_feedback or {})
                    feedback['evidence_llm_handoff'] = {
                        key: value for key, value in audit.items()
                        if key not in {'audit_input', 'raw_evidence', 'evidence'}
                    }
                    feedback['task_contract'] = plan['task_contract']
                    result = timings.call(stage, generate_answer,
                        query, hop_evidence, profile_id, api_key=api_key,
                        base_url=base_url,
                        project_root=PROJECT_ROOT, prompt_variant="active", reviewer_feedback=feedback,
                    )
                    result['task_contract'] = plan['task_contract']
                    return result

                multihop_config = load_config(MULTIHOP_CONFIG_PATH)
                if synthesis_task:
                    multihop_config = replace(
                        # Three focused hops retain the original multi-hop
                        # evidence design while keeping a provisional synthesis
                        # draft responsive enough for interactive use.
                        multihop_config, max_hops=(2 if doi_filter else 4), per_hop_top_k=COMPLEX_SYNTHESIS_EVIDENCE_TOP_K,
                        max_final_evidence=evidence_budget, unresolved_relation_threshold=1,
                    )
                adaptive = run_agentic_rag(
                    question, plan, retrieval_report, initial_audit,
                    retrieve_hop, audit_hop, generate_final, multihop_config,
                    **({'organize_fn': organize_packets} if synthesis_task else {}),
                )
                evidence = EvidenceHandoff.bind_stable_ids(adaptive["evidence"])
                generated = adaptive["answer"]
                generated["task_mode"] = requested_task_mode
                generation_usages = [generated.get("usage") or {}]
                generation_call_count = int(generated.get("api_calls", 1))
                evaluated_claims = list((generated.get('structured_response') or {}).get('claims') or [])
                route_boundaries = check_route_boundaries(generated, evidence)
                generated['route_boundary_check'] = route_boundaries
                decision_api_key = env_value(ENV_PATH, DECISION_API_KEY_ENV)
                decision_assessment = timings.call(
                    "decision_assessment", assess_answer_with_decision_model,
                    question, generated, evidence,
                    api_key=decision_api_key,
                    base_url=env_value(ENV_PATH, DECISION_BASE_URL_ENV) or DECISION_DEFAULT_BASE_URL,
                    workspace_id=env_value(ENV_PATH, DECISION_WORKSPACE_ID_ENV),
                    model=env_value(ENV_PATH, DECISION_MODEL_ENV) or DECISION_DEFAULT_MODEL,
                    evidence_audit=handoff.audit,
                    route_boundaries=route_boundaries,
                )
                generated["decision_assessment"] = decision_assessment
                generated["overall_grip"] = decision_assessment.get("overall_grip")
                generated["assessment_basis"] = decision_assessment.get("basis") or []
                generated["released"] = True
                generated["output_status"] = (
                    "released_with_decision_assessment"
                    if decision_assessment.get("status") == "complete"
                    else "released_assessment_unavailable"
                )
                generated["release_policy"] = {
                    "released": True,
                    "policy": "always_release_generated_answer",
                    "judgement_controls_release": False,
                    "post_answer_targeted_retrieval": False,
                    "post_answer_regeneration": False,
                }
                generated["hallucination_repaired"] = False
                generated["hallucination_repair_status"] = "disabled_by_policy"
                generated['evaluated_claims'] = evaluated_claims
                handoff.events.append({
                    'role': 'DecisionAssessment',
                    'evidence_sha256': handoff.signature,
                    'status': decision_assessment.get('status'),
                    'overall_grip': decision_assessment.get('overall_grip'),
                    'controls_release': False,
                })
                generated['role_handoff'] = {
                    'policy': 'Evidence -> Answer -> Bailian decision assessment -> Always release',
                    'events': handoff.events,
                    'final_evidence_audit': handoff.audit,
                    'answer_self_assessment_is_release_authority': False,
                    'decision_assessment_is_release_authority': False,
                }
                generated["repair_rounds"] = []

                agent_usages = [plan.get("usage") or {}]
                agent_usages.extend(a.get('usage') or {} for a in repair_evidence_audits)
                agent_usages.extend((hop.get("auditor") or {}).get("usage") or {}
                                    for hop in adaptive["hops"] if not hop.get("audit_reused"))
                deepseek_usages = agent_usages + generation_usages
                deepseek_prompt_tokens = sum(int(usage.get("prompt_tokens") or 0) for usage in deepseek_usages)
                deepseek_completion_tokens = sum(int(usage.get("completion_tokens") or 0) for usage in deepseek_usages)
                decision_usage = decision_assessment.get("usage") or {}
                decision_input_tokens = int(decision_usage.get("input_tokens") or 0)
                decision_output_tokens = int(decision_usage.get("output_tokens") or 0)
                total_prompt_tokens = deepseek_prompt_tokens + decision_input_tokens
                total_completion_tokens = deepseek_completion_tokens + decision_output_tokens
                support_prompt_tokens = sum(int(usage.get("prompt_tokens") or 0) for usage in agent_usages)
                support_completion_tokens = sum(int(usage.get("completion_tokens") or 0) for usage in agent_usages)
                support_cost = (
                    support_prompt_tokens * GENERATION_PROFILES["fast"].input_usd_per_million / 1_000_000
                    + support_completion_tokens * GENERATION_PROFILES["fast"].output_usd_per_million / 1_000_000
                )
                answer_profile = GENERATION_PROFILES[profile_id]
                generation_cost = sum(
                    int(usage.get("prompt_tokens") or 0) * answer_profile.input_usd_per_million / 1_000_000
                    + int(usage.get("completion_tokens") or 0) * answer_profile.output_usd_per_million / 1_000_000
                    for usage in generation_usages
                )
                # decision-model-preview is currently listed as limited-time free.
                decision_cost = 0.0
                total_cost = round(support_cost + generation_cost + decision_cost, 6)
                performance = timings.summary()
                performance['reuse'] = reuse_summary()
                generated["performance"] = performance
                generated['graph_context'] = retrieval_report.get('graph_context', {'enabled': False})
                generated['route_packet_reports'] = [r for r in packet_reports if r]
                final_ids = {x.get('chunk_id'): f'E{i}' for i, x in enumerate(evidence, 1)}
                for hop in adaptive['hops']:
                    hop['evidence_numbering_notice'] = '审计编号对应该轮输入；final_evidence_id才是本次最终答案编号。'
                    for entry in hop.get('evidence') or []:
                        entry['final_evidence_id'] = final_ids.get(entry.get('chunk_id'))
                generated["total_usage"] = {
                    "prompt_tokens": total_prompt_tokens,
                    "completion_tokens": total_completion_tokens,
                    "deepseek_prompt_tokens": deepseek_prompt_tokens,
                    "deepseek_completion_tokens": deepseek_completion_tokens,
                    "decision_input_tokens": decision_input_tokens,
                    "decision_output_tokens": decision_output_tokens,
                }
                generated["total_estimated_cost_usd"] = total_cost
                history_record = _append_answer_history(
                    question, generated, evidence,
                    test_case=str(payload.get("test_case", "")),
                    route=adaptive["route"], hops=adaptive["hops"],
                    routing_analysis=adaptive["routing_analysis"],
                    planner=adaptive["planner"],
                    source_scope={"doi": doi_filter, "strict": bool(doi_filter)},
                )
                repair_summary = {
                    "status": "disabled_by_policy",
                    "targeted_retrieval_attempted": False,
                    "targeted_retrieval_triggered": False,
                    "added_evidence_count": 0,
                    "regeneration_performed": False,
                    "repair_round_count": 0,
                    "repair_round_budget": 0,
                    "final_released": True,
                }
                model_call_count = (
                    int(plan.get("api_calls", int(bool(plan.get("llm_called")))))
                    + sum(
                        int((hop.get("auditor") or {}).get("api_calls", int(bool((hop.get("auditor") or {}).get("llm_called")))))
                        for hop in adaptive["hops"] if not hop.get("audit_reused")
                    )
                    + generation_call_count
                    + int(decision_assessment.get("api_calls") or 0)
                )
                self._json({
                    **numerical_panel,
                    "question": question,
                    "source_scope": {"doi": doi_filter or None, "strict": bool(doi_filter)},
                    "pipeline": "共享Chunks + 混合检索重排 + 自适应多跳 + DeepSeek回答 + 百炼决策判断 + 一律输出",
                    "route": adaptive["route"],
                    "planner": adaptive["planner"],
                    "hop_count": adaptive["hop_count"],
                    "hops": adaptive["hops"],
                    "routing_analysis": adaptive["routing_analysis"],
                    "shared_chunk_store": True,
                    "graph_context": retrieval_report.get('graph_context', {'enabled': False}),
                    "retrieval": {
                        "mode": retrieval_report["mode"],
                        "latency_ms": retrieval_report["latency_ms"],
                        "candidate_counts": retrieval_report["candidate_counts"],
                        "trace": retrieval_report.get("retrieval_trace"),
                    },
                    "generation_summary": {
                        "calls": model_call_count,
                        "usage": {
                            "prompt_tokens": total_prompt_tokens,
                            "completion_tokens": total_completion_tokens,
                            "decision_input_tokens": decision_input_tokens,
                            "decision_output_tokens": decision_output_tokens,
                        },
                        "estimated_cost_usd": total_cost,
                        "estimated_cost_components_usd": {
                            "deepseek_support": round(support_cost, 6),
                            "deepseek_answer": round(generation_cost, 6),
                            "decision_assessment": round(decision_cost, 6),
                        },
                        "performance": performance,
                    },
                    "answer": generated,
                    "evidence": evidence,
                    "hallucination_repair": repair_summary,
                    "history_id": history_record["id"],
                })
                return
            self.send_error(404)
        except Exception as error:
            message = f"{type(error).__name__}: {error}"
            key = env_value(ENV_PATH, API_KEY_ENV)
            if key:
                message = message.replace(key, "[redacted]")
            decision_key = env_value(ENV_PATH, DECISION_API_KEY_ENV)
            if decision_key:
                message = message.replace(decision_key, "[redacted]")
            result = {"error": message}
            if self.path == "/api/answer" and payload.get("question"):
                record = _append_answer_history(str(payload["question"]), {
                    "output_status": "execution_failed", "released": False,
                    "error": message, "text": "", "answerability": "invalid",
                    "diagnostics": getattr(error, "diagnostics", {}),
                    "task_mode": str(payload.get("task_mode") or "auto"),
                    "performance": timings.summary() if "timings" in locals() else {},
                    "route_packet_reports": locals().get('packet_reports') or [],
                }, locals().get("evidence") or [], test_case=str(payload.get("test_case", "")),
                    route=(locals().get("adaptive") or {}).get("route",
                        "generation_failed" if locals().get("evidence") else "failed_before_route"),
                    hops=(locals().get("adaptive") or {}).get("hops", []),
                    planner=locals().get("plan") or {},
                    source_scope={"doi": str(payload.get("doi") or "")})
                result["history_id"] = record["id"]
            self._json(result, 400)

    def log_message(self, format: str, *args) -> None:
        print(f"[web] {self.address_string()} - {format % args}")


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = False) -> None:
    restore = PROJECT_ROOT.parent / "restore_corpus.py"
    if restore.is_file() and (not DB_PATH.exists() or not DB_PATH.with_name("spectra.sqlite").exists()):
        import subprocess, sys
        subprocess.run([sys.executable, str(restore)], check=True)
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    MODEL_CACHE.mkdir(parents=True, exist_ok=True)
    url = f"http://{host}:{port}"
    connect_retrieval(DB_PATH).close()
    server = ThreadingHTTPServer((host, port), RAGRequestHandler)
    print(f"科研文献 RAG 工作台已启动：{url}")
    print("关闭时请在此窗口按 Ctrl+C。")
    if open_browser:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
