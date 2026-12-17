param(
    [ValidateSet("database", "retrieval")][string]$View = "retrieval",
    [switch]$NoOpen
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$taskPython = Join-Path $projectRoot ".retrieval-env\Scripts\python.exe"
$modelCache = Join-Path $projectRoot ".retrieval-models"
$baseUrl = "http://127.0.0.1:8765"
$graphRoot = Join-Path (Split-Path -Parent $projectRoot) "纳米文献知识图谱"
$graphServer = Join-Path $graphRoot "server.py"
$graphDatabase = Join-Path $graphRoot "data\current_candidate.sqlite"
$graphUrl = "http://127.0.0.1:8880"
$expectedVersion = "3.7.0"
$targetUrl = if ($View -eq "database") { "$baseUrl/database" } else { "$baseUrl/retrieval" }

if (-not (Test-Path -LiteralPath $taskPython)) {
    throw "尚未安装检索环境。请先双击 7_安装检索环境.cmd"
}
New-Item -ItemType Directory -Force -Path $modelCache | Out-Null
$env:PYTHONPATH = Join-Path $projectRoot "src"
$env:PYTHONUTF8 = "1"
& $taskPython (Join-Path (Split-Path -Parent $projectRoot) "restore_corpus.py")
if ($LASTEXITCODE -ne 0) { throw "论文数据库恢复失败，请检查 corpus 文件及磁盘空间。" }
$env:HF_HOME = $modelCache
$env:HF_HUB_DISABLE_SYMLINKS_WARNING = "1"

function Get-RetrievalHealth {
    try {
        return Invoke-RestMethod -Uri "$baseUrl/api/health" -TimeoutSec 2
    } catch {
        return $null
    }
}

function Test-RetrievalService {
    $health = Get-RetrievalHealth
    return ($null -ne $health -and $health.status -eq "ok" -and $health.app -eq "scientific-retrieval" -and $health.source_root -eq $projectRoot -and $health.version -eq $expectedVersion -and $health.disk_matches_loaded -ne $false)
}

function Get-GraphHealth {
    try {
        return Invoke-RestMethod -Uri "$graphUrl/api/health" -TimeoutSec 2
    } catch {
        return $null
    }
}

function Test-GraphService {
    $health = Get-GraphHealth
    if ($null -eq $health -or $health.ok -ne $true) { return $false }
    try {
        return ([System.IO.Path]::GetFullPath([string]$health.database) -eq
                [System.IO.Path]::GetFullPath($graphDatabase))
    } catch {
        return $false
    }
}

function Get-RetrievalListenerPids {
    $pids = @(Get-NetTCPConnection -LocalPort 8765 -State Listen -ErrorAction SilentlyContinue |
        Select-Object -ExpandProperty OwningProcess -Unique)
    if ($pids.Count -eq 0) {
        $pids = @(netstat -ano -p tcp | Select-String '127\.0\.0\.1:8765\s+\S+\s+LISTENING\s+(\d+)' |
            ForEach-Object { if ($_.Matches.Count) { [int]$_.Matches[0].Groups[1].Value } } |
            Sort-Object -Unique)
    }
    return $pids
}

$existingHealth = Get-RetrievalHealth
if ($null -ne $existingHealth -and
    $existingHealth.status -eq "ok" -and
    $existingHealth.app -eq "scientific-retrieval" -and $existingHealth.source_root -eq $projectRoot -and
    ($existingHealth.version -ne $expectedVersion -or $existingHealth.disk_matches_loaded -eq $false)) {
    Write-Host "检测到服务版本或源码已变化，正在重新启动 $expectedVersion……" -ForegroundColor Yellow
    $oldListenerPids = @(Get-RetrievalListenerPids)
    foreach ($listenerPid in $oldListenerPids) {
        if ($listenerPid -eq $existingHealth.pid) { Stop-Process -Id $listenerPid -Force -ErrorAction SilentlyContinue }
    }
    for ($attempt = 0; $attempt -lt 20; $attempt++) {
        if (-not (Get-RetrievalHealth)) { break }
        Start-Sleep -Milliseconds 250
    }
}

if (-not (Test-RetrievalService)) {
    $listenerPids = @(Get-RetrievalListenerPids)
    if ($listenerPids.Count -gt 0) {
        for ($i = 0; $i -lt 12; $i++) {
            if (Test-RetrievalService) { break }
            Start-Sleep -Milliseconds 400
        }
        if (-not (Test-RetrievalService)) { throw "端口 8765 被占用或响应超时，未关闭其他程序。请检查 PID $listenerPids" }
    }
    else {
        $logRoot = Join-Path $projectRoot "data\retrieval"
        New-Item -ItemType Directory -Force -Path $logRoot | Out-Null
        $outLog = Join-Path $logRoot "web.out.log"
        $errLog = Join-Path $logRoot "web.err.log"
        Start-Process -FilePath $taskPython -ArgumentList @(
            "-m", "chiral_rag", "serve", "--host", "127.0.0.1", "--port", "8765"
        ) -WorkingDirectory $projectRoot -WindowStyle Hidden `
          -RedirectStandardOutput $outLog -RedirectStandardError $errLog | Out-Null

        $ready = $false
        for ($attempt = 0; $attempt -lt 120; $attempt++) {
            if (Test-RetrievalService) { $ready = $true; break }
            Start-Sleep -Milliseconds 500
        }
        if (-not $ready) {
            throw "检索服务启动失败，请查看 $errLog"
        }
    }
}
$page = Invoke-WebRequest -UseBasicParsing -Uri $targetUrl -TimeoutSec 10
if ($page.StatusCode -ne 200 -or $page.Content -notmatch 'id="stats"') { throw "页面内容异常 $targetUrl" }
$status = Invoke-RestMethod -Uri "$baseUrl/api/status" -TimeoutSec 15
if ($null -eq $status.chunk_count) { throw "无法读取数据库状态" }
if ($View -eq "retrieval") {
    if ($page.Content -notmatch 'id="query"') { throw "检索输入框缺失" }
    foreach ($script in @("workbench-audit.js","graph-integration.js","workbench-ui.js")) {
        $js = Invoke-WebRequest -UseBasicParsing -Uri "$baseUrl/static/science/$script" -TimeoutSec 10
        if ($js.RawContentLength -lt 100 -or $js.Headers["Content-Type"] -notmatch "javascript") { throw "脚本加载异常 $script" }
    }
}

if (-not $NoOpen) {
    $browserCandidates = @(
        "${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe",
        "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe",
        "$env:LOCALAPPDATA\Microsoft\Edge\Application\msedge.exe",
        "$env:ProgramFiles\Google\Chrome\Application\chrome.exe",
        "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe"
    )
    $browserExe = $browserCandidates | Where-Object {
        $_ -and (Test-Path -LiteralPath $_)
    } | Select-Object -First 1
    if (-not $browserExe) {
        throw "没有找到 Edge 或 Chrome。服务已经启动，请手动打开 $targetUrl"
    }
    Start-Process -FilePath $browserExe -ArgumentList @("--new-tab", $targetUrl)
    Write-Host "已请求浏览器打开：$targetUrl" -ForegroundColor Green
} else {
    Write-Host "页面和数据库检查通过：$targetUrl" -ForegroundColor Green
}

# The graph link is part of the RAG page, so keep its read-only viewer ready as
# part of the same launch operation. Failure here must not disable text RAG.
if ((Test-Path -LiteralPath $graphServer) -and (Test-Path -LiteralPath $graphDatabase)) {
    if (-not (Test-GraphService)) {
        $graphListener = @(Get-NetTCPConnection -LocalPort 8880 -State Listen -ErrorAction SilentlyContinue)
        if ($graphListener.Count -gt 0) {
            Write-Warning "端口 8880 已被其他程序占用，图谱浏览器未自动启动。"
        } else {
            $graphOutLog = Join-Path $graphRoot "viewer_from_rag.out.log"
            $graphErrLog = Join-Path $graphRoot "viewer_from_rag.err.log"
            Start-Process -FilePath $taskPython -ArgumentList @(
                ('"' + $graphServer + '"'), "--db", ('"' + $graphDatabase + '"'), "--port", "8880", "--no-browser"
            ) -WorkingDirectory $graphRoot -WindowStyle Hidden `
              -RedirectStandardOutput $graphOutLog -RedirectStandardError $graphErrLog | Out-Null
            for ($attempt = 0; $attempt -lt 80; $attempt++) {
                if (Test-GraphService) { break }
                Start-Sleep -Milliseconds 250
            }
            if (-not (Test-GraphService)) {
                Write-Warning "图谱浏览器启动失败，请查看 $graphErrLog；文本 RAG 仍可使用。"
            }
        }
    }
    if (Test-GraphService) {
        Write-Host "知识图谱已就绪：$graphUrl/index.html" -ForegroundColor Green
    }
} else {
    Write-Warning "未找到知识图谱程序或数据库；文本 RAG 仍可使用。"
}

if ($View -eq "retrieval" -and $status.chunk_count -gt 0) {
    try {
        $check = Invoke-RestMethod -Uri "$baseUrl/api/model-ready" -TimeoutSec 100
        if (-not $check.ready) { throw "模型未就绪" }
    } catch {
        Write-Warning "混合检索模型加载失败，请先选择仅 BM25。$($_.Exception.Message)"
    }
}


