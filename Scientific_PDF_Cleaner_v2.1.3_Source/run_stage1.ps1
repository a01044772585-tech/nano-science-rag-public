param(
    [Parameter(Mandatory=$true)][string]$PdfPath,
    [switch]$Force,
    [switch]$ForceOcr,
    [string]$OutputDirectory,
    [string]$Doi,
    [ValidateSet('auto','main','supplementary')][string]$DocumentRole = 'auto',
    [string]$ContextTitle,
    [string]$ContextGuidance
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
Set-Location -LiteralPath $projectRoot
$env:PYTHONPATH = Join-Path $projectRoot "src"
$env:PYTHONIOENCODING = "utf-8"
$env:PYTHONUTF8 = "1"
$pipelineVersion = "2.6.8"

# Codex Desktop and a few Windows launchers can inject both `Path` and `PATH`.
# PowerShell treats environment lookup as case-insensitive but Start-Process
# builds a case-sensitive dictionary and then fails on the duplicate. Collapse
# both spellings before any child process is launched.
$normalizedProcessPath = [Environment]::GetEnvironmentVariable("Path", [EnvironmentVariableTarget]::Process)
if ($null -ne $normalizedProcessPath) {
    [Environment]::SetEnvironmentVariable("PATH", $null, [EnvironmentVariableTarget]::Process)
    [Environment]::SetEnvironmentVariable("Path", $normalizedProcessPath, [EnvironmentVariableTarget]::Process)
}

function Write-JsonFile([string]$Path, [hashtable]$Payload) {
    $Payload | ConvertTo-Json -Depth 8 | Set-Content -LiteralPath $Path -Encoding UTF8
}

function Get-SafeOutputName([string]$Name) {
    if ($Name.Length -le 72) { return $Name }
    $sha = [System.Security.Cryptography.SHA256]::Create()
    try {
        $bytes = [System.Text.Encoding]::UTF8.GetBytes($Name)
        $hash = ([System.BitConverter]::ToString($sha.ComputeHash($bytes))).Replace('-', '').Substring(0, 8).ToLowerInvariant()
    } finally {
        $sha.Dispose()
    }
    return ($Name.Substring(0, 60).TrimEnd(' ', '.', '-') + '-' + $hash)
}

function Resolve-PhysicalDirectory([string]$Path) {
    $item = Get-Item -LiteralPath $Path -Force
    if ($item.LinkType -and $item.Target) {
        $target = @($item.Target)[0]
        if ($target) { return [System.IO.Path]::GetFullPath([string]$target) }
    }
    return $item.FullName
}

function Remove-GeneratedVisualArtifacts([string]$Root) {
    # Visual files are never inputs to text cleaning/chunking/retrieval. This
    # is limited to the known MinerU cache; original PDFs and text/JSON remain.
    if (-not (Test-Path -LiteralPath $Root)) { return }
    $safeRoot = [IO.Path]::GetFullPath($Root).TrimEnd([IO.Path]::DirectorySeparatorChar, [IO.Path]::AltDirectorySeparatorChar)
    $prefix = $safeRoot + [IO.Path]::DirectorySeparatorChar
    $visualDirectories = @(
        Get-ChildItem -LiteralPath $safeRoot -Directory -Recurse -Force -ErrorAction SilentlyContinue |
        Where-Object { $_.Name -ieq 'images' -and -not $_.LinkType }
    )
    foreach ($directory in $visualDirectories) {
        $candidate = [IO.Path]::GetFullPath($directory.FullName)
        if ($candidate.StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)) {
            Remove-Item -LiteralPath $candidate -Recurse -Force -ErrorAction Stop
        }
    }
    Get-ChildItem -LiteralPath $safeRoot -File -Recurse -Force -ErrorAction SilentlyContinue |
        Where-Object {
            -not $_.LinkType -and $_.Name -match '_(?:layout|span)\.pdf$' -and
            [IO.Path]::GetFullPath($_.FullName).StartsWith($prefix, [StringComparison]::OrdinalIgnoreCase)
        } |
        Remove-Item -Force -ErrorAction Stop
}

function Stop-ProcessTree([int]$RootProcessId) {
    if ($RootProcessId -le 0) { return }
    # MinerU already installs psutil.  Use it first because sandboxed Windows
    # sessions can deny both taskkill /T and CIM even for same-user children.
    # Kill descendants before the root so multiprocessing workers cannot remain.
    if ($script:MineruTreePython -and (Test-Path -LiteralPath $script:MineruTreePython)) {
        try {
            & $script:MineruTreePython -c 'import psutil,sys; pid=int(sys.argv[1]); root=psutil.Process(pid); descendants=root.children(recursive=True); [(p.kill()) for p in reversed(descendants) if p.is_running()]; root.kill(); psutil.wait_procs(descendants+[root], timeout=5)' $RootProcessId 2>$null
            if (-not (Get-Process -Id $RootProcessId -ErrorAction SilentlyContinue)) { return }
        } catch {}
    }
    # WMI/CIM child enumeration can be denied on locked-down Windows hosts.
    # taskkill asks the OS to terminate the whole tree while parent-child
    # relationships still exist, preventing orphaned MinerU OCR workers.
    try {
        & "$env:SystemRoot\System32\taskkill.exe" /PID $RootProcessId /T /F 2>$null | Out-Null
        if ($LASTEXITCODE -eq 0) { return }
    } catch {}
    $processIds = @($RootProcessId)
    try {
        do {
            $children = @(
                Get-CimInstance Win32_Process -ErrorAction SilentlyContinue |
                Where-Object {
                    $processIds -contains [int]$_.ParentProcessId -and
                    $processIds -notcontains [int]$_.ProcessId
                } |
                Select-Object -ExpandProperty ProcessId
            )
            if ($children.Count -gt 0) { $processIds += $children }
        } while ($children.Count -gt 0)
    } catch {}
    [array]::Reverse($processIds)
    foreach ($processId in $processIds) {
        Stop-Process -Id $processId -Force -ErrorAction SilentlyContinue
    }
}

$projectVenv = Resolve-PhysicalDirectory (Join-Path $projectRoot ".venv")
$projectPython = Join-Path $projectVenv "Scripts\python.exe"
$bundledPython = Join-Path $env:USERPROFILE ".cache\codex-runtimes\codex-primary-runtime\dependencies\python\python.exe"
if (Test-Path -LiteralPath $projectPython) {
    $taskPython = $projectPython
} elseif (Test-Path -LiteralPath $bundledPython) {
    $taskPython = $bundledPython
    $env:PYTHONPATH = Join-Path $projectRoot "src"
} else {
    throw "Python environment is missing. Run 1_install first."
}

$resolvedPdf = (Resolve-Path -LiteralPath $PdfPath).Path
if ([System.IO.Path]::GetExtension($resolvedPdf).ToLowerInvariant() -ne ".pdf") {
    throw "The input file is not a PDF: $resolvedPdf"
}

$mineruVenv = Resolve-PhysicalDirectory (Join-Path $projectRoot ".mineru-venv")
$script:MineruTreePython = Join-Path $mineruVenv "Scripts\python.exe"
$mineruModelRoot = Resolve-PhysicalDirectory (Join-Path $projectRoot ".mineru-models")
$env:MINERU_EXE = Join-Path $mineruVenv "Scripts\mineru.exe"
$env:MINERU_MODEL_SOURCE = "modelscope"
$env:MODELSCOPE_CACHE = Join-Path $mineruModelRoot "modelscope"
$env:MODELSCOPE_CREDENTIALS_PATH = Join-Path $mineruModelRoot "credentials"
$env:HF_HOME = Join-Path $mineruModelRoot "huggingface"

$stem = [System.IO.Path]::GetFileNameWithoutExtension($resolvedPdf)
foreach ($char in [System.IO.Path]::GetInvalidFileNameChars()) {
    $stem = $stem.Replace($char, '_')
}
$stageRoot = Join-Path $projectRoot "data\stage1"
$legacyOutput = Join-Path $stageRoot $stem
$output = Join-Path $stageRoot (Get-SafeOutputName $stem)
if ($OutputDirectory) {
    $resolvedStageRoot = [IO.Path]::GetFullPath($stageRoot).TrimEnd('\')
    $requestedOutput = [IO.Path]::GetFullPath($OutputDirectory).TrimEnd('\')
    if (-not $requestedOutput.StartsWith($resolvedStageRoot + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "OutputDirectory must be a child of the project's data\stage1 directory."
    }
    $output = $requestedOutput
}

if (-not $Force) {
    foreach ($candidate in @($legacyOutput, $output) | Select-Object -Unique) {
        $candidateSummary = Join-Path $candidate "00_summary.json"
        if (Test-Path -LiteralPath $candidateSummary) {
            try {
                $completedResult = Get-Content -LiteralPath $candidateSummary -Raw -Encoding UTF8 | ConvertFrom-Json
                $sameRole = ($DocumentRole -eq 'auto') -or ($completedResult.document_role -eq $DocumentRole)
                $sameDoi = (-not $Doi) -or ($completedResult.doi -eq $Doi.ToLowerInvariant())
                if ($completedResult.pipeline_version -eq $pipelineVersion -and $sameRole -and $sameDoi) {
                    Write-Host "Already completed with program v$pipelineVersion; skipped: $candidate"
                    return
                }
                Write-Host "An older cleaning result was found. Re-cleaning with program v$pipelineVersion."
            } catch {
                Write-Host "The previous summary is unreadable. Rebuilding this result."
            }
        }
    }
}

New-Item -ItemType Directory -Path $output -Force | Out-Null
$statusPath = Join-Path $output "stage1_status.json"
$sha256 = [System.Security.Cryptography.SHA256]::Create()
try {
    $pdfStream = [System.IO.File]::OpenRead($resolvedPdf)
    try {
        $pdfHash = -join ($sha256.ComputeHash($pdfStream) | ForEach-Object { $_.ToString("x2") })
    } finally {
        $pdfStream.Dispose()
    }
} finally {
    $sha256.Dispose()
}

function Invoke-MineruClient([string[]]$Arguments) {
    # Windows Application Control can block the small console-script shim
    # (.mineru-venv\Scripts\mineru.exe) even though the signed/allowed Python
    # interpreter and the MinerU package are usable.  Invoke the console entry
    # point as a module so web imports do not depend on that generated EXE.
    if (-not $script:MineruTreePython -or -not (Test-Path -LiteralPath $script:MineruTreePython)) {
        throw "MinerU Python environment is missing. Run the MinerU installer first."
    }
    & $script:MineruTreePython -m mineru.cli.client @Arguments | Out-Host
    $exitCode = $LASTEXITCODE
    return $exitCode
}
$cacheRoot = Join-Path $projectRoot ("data\mineru_cache\" + $pdfHash.Substring(0, 20))
New-Item -ItemType Directory -Path $cacheRoot -Force | Out-Null
$cacheMarker = Join-Path $cacheRoot "complete.json"
$mineruCacheVersion = "adaptive-page-profile-v6-rotated-noise-filter"

$markdown = $null
$server = $null
$port = $null
$serverErr = $null
$attemptRoot = $null

Write-JsonFile $statusPath @{
    status = "running"
    pipeline_version = $pipelineVersion
    updated_at = (Get-Date).ToString("o")
    source_pdf = $resolvedPdf
    doi = $Doi
    document_role = $DocumentRole
    output = $output
    mineru_cache = $cacheRoot
}

try {
    # A completed MinerU cache survives cleaning/chunking failures and app
    # restarts.  A later run resumes here instead of reconverting the PDF.
    if (-not $ForceOcr -and (Test-Path -LiteralPath $cacheMarker)) {
        try {
            $cached = Get-Content -LiteralPath $cacheMarker -Raw -Encoding UTF8 | ConvertFrom-Json
            if ($cached.cache_version -eq $mineruCacheVersion -and $cached.markdown -and (Test-Path -LiteralPath $cached.markdown)) {
                $markdown = Get-Item -LiteralPath $cached.markdown
                Write-Host "Resuming from completed MinerU cache: $($markdown.FullName)"
            }
        } catch {
            $markdown = $null
        }
    }

    # Re-cleaning after a program update does not require another MinerU run.
    # Reuse the canonical Markdown already stored beside an older result.
    $existingSegmentContent = Get-ChildItem -LiteralPath (Join-Path $cacheRoot "segmented_result") -Recurse -File -Filter '*_content_list.json' -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $ForceOcr -and -not $markdown -and -not $existingSegmentContent) {
        foreach ($candidate in @($output, $legacyOutput) | Select-Object -Unique) {
            $existingRaw = Join-Path $candidate "01_mineru_raw.md"
            $previousWasNativeFastPath = $false
            $previousSummaryPath = Join-Path $candidate "00_summary.json"
            if (Test-Path -LiteralPath $previousSummaryPath) {
                try {
                    $previousSummary = Get-Content -LiteralPath $previousSummaryPath -Raw -Encoding UTF8 | ConvertFrom-Json
                    $previousWasNativeFastPath = [string]$previousSummary.mineru.markdown_path -match 'native_text_result'
                } catch {}
            }
            $existingRawFailsQuality = $false
            if (Test-Path -LiteralPath $existingRaw) {
                $existingRawText = [IO.File]::ReadAllText($existingRaw, [Text.Encoding]::UTF8)
                $existingRawFailsQuality = [regex]::Matches($existingRawText, '(?im)(?:\b[A-Za-z]\s+){4,}').Count -gt 2
            }
            if ((Test-Path -LiteralPath $existingRaw) -and -not $previousWasNativeFastPath -and -not $existingRawFailsQuality) {
                $markdown = Get-Item -LiteralPath $existingRaw
                Write-Host "Reusing existing MinerU Markdown: $($markdown.FullName)"
                Write-JsonFile $cacheMarker @{
                    status = "complete"
                    created_at = (Get-Date).ToString("o")
                    source_name = [System.IO.Path]::GetFileName($resolvedPdf)
                    source_sha256 = $pdfHash
                    markdown = $markdown.FullName
                    attempt = "reused-from-older-program-result"
                    cache_version = $mineruCacheVersion
                }
                break
            }
        }
    }

    # Pure-text PDFs do not need the expensive MinerU vision/layout model.
    # This path intentionally ignores raster images and keeps page markers.
    if (-not $ForceOcr -and -not $markdown) {
        $preflightPath = Join-Path $cacheRoot "pdf_preflight.json"
        & $taskPython -m chiral_rag.pdf_preflight --pdf $resolvedPdf --output $preflightPath
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $preflightPath)) {
            throw "PDF preflight failed."
        }
        $preflight = Get-Content -LiteralPath $preflightPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if ([int]$preflight.ocr_page_count -eq 0) {
            $nativeFolder = Join-Path $cacheRoot "native_text_result"
            $nativeMarkdown = Join-Path $nativeFolder "full.md"
            New-Item -ItemType Directory -Path $nativeFolder -Force | Out-Null
            & $taskPython -m chiral_rag.native_pdf_markdown --pdf $resolvedPdf --output $nativeMarkdown
            if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $nativeMarkdown)) {
                throw "Native PDF text extraction failed."
            }
            $expectedNativeChars = [double](($preflight.profiles | Measure-Object -Property native_chars -Sum).Sum)
            $nativeText = [IO.File]::ReadAllText($nativeMarkdown, [Text.Encoding]::UTF8)
            $actualNativeChars = [double](($nativeText -replace '\s', '').Length)
            $nativeCoverage = if ($expectedNativeChars -gt 0) { $actualNativeChars / $expectedNativeChars } else { 0 }
            $scrambledRuns = [regex]::Matches($nativeText, '(?im)(?:\b[A-Za-z]\s+){4,}').Count
            $nativeTitle = if ($nativeText -match '(?m)^#\s+(.+)$') { $Matches[1].Trim() } else { '' }
            $genericTitle = $nativeTitle -match '^(?i:Supporting Information|Supplementary Information|Nanoscale|Nature Materials|Article)$'
            if ($nativeCoverage -lt 0.90 -or $scrambledRuns -gt 2 -or $genericTitle) {
                Write-Host ("Native fast path rejected for quality: coverage={0:P1}, scrambled-runs={1}, title='{2}'. Falling back to MinerU." -f $nativeCoverage, $scrambledRuns, $nativeTitle) -ForegroundColor Yellow
            } else {
                $markdown = Get-Item -LiteralPath $nativeMarkdown
                Write-Host ("Fast native-text path: {0} pages; images skipped; OCR not needed; text coverage {1:P1}." -f $preflight.page_count, $nativeCoverage)
                Write-JsonFile $cacheMarker @{
                status = "complete"
                created_at = (Get-Date).ToString("o")
                source_name = [System.IO.Path]::GetFileName($resolvedPdf)
                source_sha256 = $pdfHash
                markdown = $markdown.FullName
                attempt = "native-text-fast-path"
                cache_version = $mineruCacheVersion
                page_count = [int]$preflight.page_count
                segment_count = 1
                txt_page_count = [int]$preflight.txt_page_count
                ocr_page_count = 0
                    mean_native_chars = [double]$preflight.mean_native_chars
                    native_text_coverage = [math]::Round($nativeCoverage, 4)
                    scrambled_text_runs = $scrambledRuns
                }
            }
        }
    }

    if (-not $markdown) {
        $attemptRoot = Join-Path $cacheRoot ("attempt-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
        New-Item -ItemType Directory -Path $attemptRoot -Force | Out-Null
        $shortPdf = Join-Path $attemptRoot "input.pdf"
        Copy-Item -LiteralPath $resolvedPdf -Destination $shortPdf
        $apiOutput = Join-Path $attemptRoot "api"
        # Segment outputs live in the stable PDF-hash cache rather than the
        # one-off attempt directory. If a long SI fails later, every completed
        # page segment is reused on the next run.
        $mineruResult = Join-Path $cacheRoot $(if ($ForceOcr) { "targeted_ocr_result" } else { "segmented_result" })
        $serverOut = Join-Path $attemptRoot "server.out.log"
        $serverErr = Join-Path $attemptRoot "server.err.log"

        $listener = [System.Net.Sockets.TcpListener]::new([System.Net.IPAddress]::Loopback, 0)
        $listener.Start()
        $port = ([System.Net.IPEndPoint]$listener.LocalEndpoint).Port
        $listener.Stop()
        $env:MINERU_API_OUTPUT_ROOT = $apiOutput
        $mineruPython = Join-Path $mineruVenv "Scripts\python.exe"
        # Some desktop hosts provide both Path and PATH in the inherited
        # environment. Windows PowerShell's Start-Process then crashes while
        # building its environment dictionary. Start a clean child PowerShell
        # and explicitly pass only MinerU's required environment variables.
        function Quote-PowerShellLiteral([string]$Value) {
            return "'" + $Value.Replace("'", "''") + "'"
        }
        $serverScriptPath = Join-Path $attemptRoot "start_mineru_server.ps1"
        $serverScriptLines = @(
            ('$env:MINERU_API_OUTPUT_ROOT=' + (Quote-PowerShellLiteral $apiOutput)),
            ('$env:MINERU_MODEL_SOURCE=' + (Quote-PowerShellLiteral $env:MINERU_MODEL_SOURCE)),
            ('$env:MODELSCOPE_CACHE=' + (Quote-PowerShellLiteral $env:MODELSCOPE_CACHE)),
            ('$env:MODELSCOPE_CREDENTIALS_PATH=' + (Quote-PowerShellLiteral $env:MODELSCOPE_CREDENTIALS_PATH)),
            ('$env:HF_HOME=' + (Quote-PowerShellLiteral $env:HF_HOME)),
            ('& ' + (Quote-PowerShellLiteral $mineruPython) +
                ' -m mineru.cli.fast_api --host 127.0.0.1 --port ' + $port)
        )
        [IO.File]::WriteAllLines($serverScriptPath, $serverScriptLines, [Text.UTF8Encoding]::new($true))
        $server = Start-Process -FilePath 'powershell.exe' -ArgumentList @(
            '-NoProfile', '-NonInteractive', '-ExecutionPolicy', 'Bypass',
            '-File', ('"' + $serverScriptPath + '"')
        ) -WorkingDirectory $projectRoot -WindowStyle Hidden `
          -RedirectStandardOutput $serverOut -RedirectStandardError $serverErr -PassThru

        $ready = $false
        for ($healthAttempt = 0; $healthAttempt -lt 180; $healthAttempt++) {
            if ($server.HasExited) {
                throw "MinerU API exited before becoming healthy. See $serverErr"
            }
            try {
                $health = Invoke-RestMethod -Uri ("http://127.0.0.1:" + $port + "/health") -TimeoutSec 2
                if ($health.status -eq 'healthy') { $ready = $true; break }
            } catch {}
            Start-Sleep -Seconds 1
        }
        if (-not $ready) { throw "MinerU API did not become healthy. See $serverErr" }

        $preflightPath = Join-Path $cacheRoot "pdf_preflight.json"
        & $taskPython -m chiral_rag.pdf_preflight --pdf $shortPdf --output $preflightPath
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path -LiteralPath $preflightPath)) {
            throw "PDF preflight failed."
        }
        $preflight = Get-Content -LiteralPath $preflightPath -Raw -Encoding UTF8 | ConvertFrom-Json
        $pageCount = [int]$preflight.page_count
        if ($ForceOcr) {
            # Expert-directed OCR is resumable in four-page units. This keeps
            # memory bounded and never OCRs documents outside the approved queue.
            $segmentPlan = @(
                for ($ocrStart = 1; $ocrStart -le $pageCount; $ocrStart += 4) {
                    [PSCustomObject]@{
                        start_page = $ocrStart
                        end_page = [Math]::Min($ocrStart + 3, $pageCount)
                        method = 'ocr'
                    }
                }
            )
        } else {
            $segmentPlan = @($preflight.segments)
        }
        if ($pageCount -lt 1 -or $segmentPlan.Count -lt 1) { throw "PDF preflight produced no pages." }
        $reportedOcrPages = if ($ForceOcr) { $pageCount } else { [int]$preflight.ocr_page_count }
        Write-Host ("PDF pages: {0}; txt pages: {1}; OCR pages: {2}; segments: {3}" -f $pageCount, $preflight.txt_page_count, $reportedOcrPages, $segmentPlan.Count)
        $segmentMarkdown = @()
        $segmentNumber = 0
        foreach ($plannedSegment in $segmentPlan) {
            $segmentStart = [int]$plannedSegment.start_page - 1
            $segmentEnd = [int]$plannedSegment.end_page - 1
            $mineruMethod = [string]$plannedSegment.method
            $segmentNumber++
            $segmentFolder = Join-Path $mineruResult ("pages_{0:D4}_{1:D4}-{2}" -f ($segmentStart + 1), ($segmentEnd + 1), $mineruMethod)
            $segmentMd = Get-ChildItem -LiteralPath $segmentFolder -Recurse -File -Filter '*.md' -ErrorAction SilentlyContinue | Select-Object -First 1
            if ($segmentMd) {
                Write-Host ("Reusing MinerU segment {0}/{1}: pages {2}-{3}, method={4}" -f $segmentNumber, $segmentPlan.Count, ($segmentStart + 1), ($segmentEnd + 1), $mineruMethod)
            } else {
                New-Item -ItemType Directory -Path $segmentFolder -Force | Out-Null
                Write-Host ("MinerU segment {0}/{1}: pages {2}-{3}, method={4}" -f $segmentNumber, $segmentPlan.Count, ($segmentStart + 1), ($segmentEnd + 1), $mineruMethod)
                $mineruExitCode = Invoke-MineruClient @(
                    '-p', $shortPdf, '-o', $segmentFolder, '-b', 'pipeline', '-m', $mineruMethod,
                    '-s', [string]$segmentStart, '-e', [string]$segmentEnd,
                    '--api-url', ("http://127.0.0.1:" + $port)
                )
                if ($mineruExitCode -ne 0) {
                    $retryMethod = "auto"
                    $retryFolder = Join-Path $mineruResult ("pages_{0:D4}_{1:D4}-retry-{2}" -f ($segmentStart + 1), ($segmentEnd + 1), $retryMethod)
                    New-Item -ItemType Directory -Path $retryFolder -Force | Out-Null
                    Write-Host ("Primary method failed; retrying pages {0}-{1} with {2}." -f ($segmentStart + 1), ($segmentEnd + 1), $retryMethod)
                    $retryExitCode = Invoke-MineruClient @(
                        '-p', $shortPdf, '-o', $retryFolder, '-b', 'pipeline', '-m', $retryMethod,
                        '-s', [string]$segmentStart, '-e', [string]$segmentEnd,
                        '--api-url', ("http://127.0.0.1:" + $port)
                    )
                    if ($retryExitCode -ne 0) { throw "MinerU segment pages $($segmentStart + 1)-$($segmentEnd + 1) failed with both $mineruMethod and $retryMethod. Completed segments will be reused. See $serverErr" }
                    $segmentFolder = $retryFolder
                    $mineruMethod = $retryMethod
                }
                $segmentMd = Get-ChildItem -LiteralPath $segmentFolder -Recurse -File -Filter '*.md' | Select-Object -First 1
                if (-not $segmentMd) { throw "MinerU segment pages $($segmentStart + 1)-$($segmentEnd + 1) did not produce Markdown. See $serverErr" }
            }
            $segmentContentList = Get-ChildItem -LiteralPath $segmentFolder -Recurse -File -Filter '*_content_list.json' | Select-Object -First 1
            $segmentMarkdown += [PSCustomObject]@{
                StartPage = $segmentStart + 1
                EndPage = $segmentEnd + 1
                Markdown = $segmentMd.FullName
                ContentList = if ($segmentContentList) { $segmentContentList.FullName } else { $null }
                Method = $mineruMethod
            }
            Write-JsonFile (Join-Path $cacheRoot "segment_progress.json") @{
                status = "running"
                page_count = $pageCount
                completed_segments = $segmentMarkdown.Count
                total_segments = $segmentPlan.Count
                completed_through_page = $segmentEnd + 1
                updated_at = (Get-Date).ToString("o")
            }
        }

        $combinedFolder = Join-Path $mineruResult "combined"
        New-Item -ItemType Directory -Path $combinedFolder -Force | Out-Null
        $combinedMarkdown = Join-Path $combinedFolder "full.md"
        if (@($segmentMarkdown | Where-Object { -not $_.ContentList }).Count -eq 0) {
            $manifestPath = Join-Path $combinedFolder "segment_manifest.json"
            $manifest = @($segmentMarkdown | ForEach-Object {
                @{ start_page = $_.StartPage; end_page = $_.EndPage; content_list = $_.ContentList }
            })
            $manifestJson = ConvertTo-Json -InputObject @($manifest) -Depth 4
            [IO.File]::WriteAllText($manifestPath, $manifestJson, [Text.UTF8Encoding]::new($false))
            & $taskPython -m chiral_rag.mineru_segments --manifest $manifestPath `
              --output-md $combinedMarkdown `
              --output-content-list (Join-Path $combinedFolder "full_content_list.json")
            if ($LASTEXITCODE -ne 0) { throw "Could not merge MinerU segment content lists." }
        } else {
            $combinedParts = foreach ($segment in $segmentMarkdown) {
                "<!-- page: $($segment.StartPage) -->`n`n" +
                [IO.File]::ReadAllText($segment.Markdown, [Text.Encoding]::UTF8).Trim([char]0xFEFF, "`r", "`n") +
                "`n"
            }
            [IO.File]::WriteAllText($combinedMarkdown, ($combinedParts -join "`n"), [Text.UTF8Encoding]::new($false))
        }
        $markdown = Get-Item -LiteralPath $combinedMarkdown

        Write-JsonFile $cacheMarker @{
            status = "complete"
            created_at = (Get-Date).ToString("o")
            source_name = [System.IO.Path]::GetFileName($resolvedPdf)
            source_sha256 = $pdfHash
            markdown = $markdown.FullName
            attempt = if ($ForceOcr) { "expert-targeted-ocr" } else { $attemptRoot }
            cache_version = $mineruCacheVersion
            page_count = $pageCount
            segment_count = $segmentMarkdown.Count
            txt_page_count = [int]$preflight.txt_page_count
            ocr_page_count = $reportedOcrPages
            mean_native_chars = [double]$preflight.mean_native_chars
        }
    }

    # Markdown is already merged above; remove figures and diagnostic preview
    # PDFs before cleaning so no visual asset accumulates in the cache.
    Remove-GeneratedVisualArtifacts $cacheRoot

    $preprocessArgs = @(
        '-m', 'chiral_rag', 'preprocess',
        '--input', $markdown.FullName,
        '--source-pdf', $resolvedPdf,
        '--output', $output,
        '--document-role', $DocumentRole,
        '--object-lexicon', (Join-Path $projectRoot "config\objects.chiral_gold.json")
    )
    if ($Doi) { $preprocessArgs += @('--doi', $Doi) }
    if ($ContextTitle) { $preprocessArgs += @('--context-title', $ContextTitle) }
    if ($ContextGuidance) { $preprocessArgs += @('--context-guidance', $ContextGuidance) }
    & $taskPython @preprocessArgs
    if ($LASTEXITCODE -ne 0) { throw "Cleaning and chunking failed." }

    Write-JsonFile $statusPath @{
        status = "complete"
        pipeline_version = $pipelineVersion
        updated_at = (Get-Date).ToString("o")
        source_pdf = $resolvedPdf
        doi = $Doi
        document_role = $DocumentRole
        output = $output
        mineru_cache = $cacheRoot
        audit_html = (Join-Path $output "07_chunk_audit.html")
    }
    Write-Host "Completed. Open: $output\07_chunk_audit.html"
} catch {
    Write-JsonFile $statusPath @{
        status = "failed"
        pipeline_version = $pipelineVersion
        updated_at = (Get-Date).ToString("o")
        source_pdf = $resolvedPdf
        doi = $Doi
        document_role = $DocumentRole
        output = $output
        mineru_cache = $cacheRoot
        mineru_log = $serverErr
        error = $_.Exception.Message
        resume_hint = "Run the same PDF again; completed MinerU output will be reused."
    }
    throw
} finally {
    if ($port) {
        $portOwners = @(
            Get-NetTCPConnection -LocalPort $port -State Listen -ErrorAction SilentlyContinue |
            Select-Object -ExpandProperty OwningProcess -Unique
        )
        # Get-NetTCPConnection may return nothing in restricted desktop hosts;
        # netstat still exposes the listening PID and gives us a reliable fallback.
        if ($portOwners.Count -eq 0) {
            $portOwners = @(
                & "$env:SystemRoot\System32\netstat.exe" -ano -p tcp |
                Select-String (":$port\s+.*LISTENING\s+(\d+)\s*$") |
                ForEach-Object { if ($_.Matches.Count) { [int]$_.Matches[0].Groups[1].Value } } |
                Sort-Object -Unique
            )
        }
        foreach ($portOwner in $portOwners) { Stop-ProcessTree ([int]$portOwner) }
    }
    if ($server) { Stop-ProcessTree ([int]$server.Id) }
}
