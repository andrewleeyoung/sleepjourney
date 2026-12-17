<#
  sleepjourney setup for Windows (NVIDIA GPU).

  Installs the free local toolchain, downloads models, and runs health checks.
  Safe to run again: every step skips work that is already done, and model
  downloads resume where they stopped.

  Usage (normally through setup.bat):
    setup.bat                      full setup, asks for the install folder
    setup.bat -Root "D:\SleepJourney"
    setup.bat -CheckOnly           only run the health checks and report
    setup.bat -SkipQuality         skip the large Wan 2.2 14B video models
    setup.bat -SkipSmokeTest       skip the ComfyUI and Ollama generation tests
#>
[CmdletBinding()]
param(
    [string]$Root,
    [switch]$CheckOnly,
    [switch]$SkipQuality,
    [switch]$SkipSmokeTest
)

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'   # makes Invoke-WebRequest far faster in Windows PowerShell

# ---------------------------------------------------------------- constants
$ComfyVersion   = 'v0.43.0'
$ComfyUrl       = "https://github.com/Comfy-Org/ComfyUI/releases/download/$ComfyVersion/ComfyUI_windows_portable_nvidia.7z"
$OllamaModel    = 'qwen3:8b'
$MinDriver      = 580       # CUDA 13.0 builds of ComfyUI need an R580 or newer driver
$RecommendedGB  = 150
$RepoRoot       = Split-Path -Parent $PSScriptRoot
$ConfigDir      = Join-Path $env:LOCALAPPDATA 'sleepjourney'
$ConfigFile     = Join-Path $ConfigDir 'config.json'
$TokenFile      = Join-Path $ConfigDir 'hf_token.dat'
$Script:Results = New-Object System.Collections.ArrayList

# ---------------------------------------------------------------- helpers
function Write-Step($text) { Write-Host ""; Write-Host "==> $text" -ForegroundColor Cyan }
function Write-Ok($text)   { Write-Host "    OK   $text" -ForegroundColor Green }
function Write-Warn2($text){ Write-Host "    WARN $text" -ForegroundColor Yellow }
function Write-Bad($text)  { Write-Host "    FAIL $text" -ForegroundColor Red }

function Add-Result($area, $status, $detail) {
    [void]$Script:Results.Add([pscustomobject]@{ Area = $area; Status = $status; Detail = $detail })
    switch ($status) {
        'OK'   { Write-Ok "$area - $detail" }
        'WARN' { Write-Warn2 "$area - $detail" }
        default { Write-Bad "$area - $detail" }
    }
}

function Update-SessionPath {
    $machine = [Environment]::GetEnvironmentVariable('Path', 'Machine')
    $user    = [Environment]::GetEnvironmentVariable('Path', 'User')
    # winget's shim folder and Ollama's per-user folder are not always on PATH in a running session
    $extra = @((Join-Path $env:LOCALAPPDATA 'Microsoft\WinGet\Links'), (Join-Path $env:LOCALAPPDATA 'Programs\Ollama'))
    $env:Path = (@($machine, $user) + ($extra | Where-Object { Test-Path $_ })) -join ';'
}

function Test-Command($name) { return [bool](Get-Command $name -ErrorAction SilentlyContinue) }

function Get-FreeGB($path) {
    $drive = (Get-Item $path).PSDrive.Name
    $d = Get-PSDrive -Name $drive
    return [math]::Round($d.Free / 1GB, 1)
}

# ---------------------------------------------------------------- install folder (Andrew decides)
function Select-Root {
    if ($Root) { return $Root }
    if (Test-Path $ConfigFile) {
        $saved = (Get-Content $ConfigFile -Raw | ConvertFrom-Json).root
        if ($saved) {
            $answer = Read-Host "Use the saved sleepjourney folder '$saved'? [Y/n]"
            if ($answer -eq '' -or $answer -match '^[Yy]') { return $saved }
        }
    }
    Write-Host ""
    Write-Host "Choose the folder where sleepjourney will keep ComfyUI, models, renders and logs."
    Write-Host "It needs about $RecommendedGB GB free, ideally on an SSD. Example: D:\SleepJourney"
    try {
        Add-Type -AssemblyName System.Windows.Forms
        $dlg = New-Object System.Windows.Forms.FolderBrowserDialog
        $dlg.Description = 'Choose (or create) the sleepjourney working folder'
        $dlg.ShowNewFolderButton = $true
        if ($dlg.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) { return $dlg.SelectedPath }
    } catch { }
    return (Read-Host "Type the full folder path")
}

# ---------------------------------------------------------------- steps
function Test-Prerequisites {
    Write-Step "Checking this PC"
    if (Test-Command 'nvidia-smi') {
        $line = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader | Select-Object -First 1)
        $parts = $line.Split(',') | ForEach-Object { $_.Trim() }
        $drv = [double]($parts[1].Split('.')[0])
        if ($drv -ge $MinDriver) { Add-Result 'GPU' 'OK' "$($parts[0]), driver $($parts[1]), $($parts[2])" }
        else { Add-Result 'GPU' 'FAIL' "$($parts[0]) driver $($parts[1]) is older than $MinDriver. Update it in the NVIDIA App, then rerun." }
    } else {
        Add-Result 'GPU' 'FAIL' 'nvidia-smi not found. Install or update the NVIDIA driver, then rerun.'
    }
    $ramGB = [math]::Round((Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory / 1GB)
    $Script:RamGB = $ramGB
    if ($ramGB -ge 48) { Add-Result 'RAM' 'OK' "$ramGB GB" }
    else { Add-Result 'RAM' 'WARN' "$ramGB GB. Fine for everything except the 14B video model, which will use the smaller Q4 files." }
    $free = Get-FreeGB $Script:RootPath
    if ($free -ge $RecommendedGB) { Add-Result 'Disk' 'OK' "$free GB free at $Script:RootPath" }
    elseif ($free -ge 80) { Add-Result 'Disk' 'WARN' "$free GB free. Enough to install, but tight for long renders ($RecommendedGB GB recommended)." }
    else { Add-Result 'Disk' 'FAIL' "$free GB free. Need at least 80 GB to install." }
}

function Find-7Zip {
    # winget may install 7-Zip per-machine or per-user, and PATH is not always refreshed.
    $candidates = @()
    foreach ($base in @($env:ProgramFiles, ${env:ProgramFiles(x86)}, (Join-Path $env:LOCALAPPDATA 'Programs'))) {
        if ($base) { $candidates += (Join-Path $base '7-Zip\7z.exe') }
    }
    foreach ($key in 'HKLM:\SOFTWARE\7-Zip', 'HKCU:\SOFTWARE\7-Zip', 'HKLM:\SOFTWARE\WOW6432Node\7-Zip') {
        try {
            $p = (Get-ItemProperty -Path $key -ErrorAction Stop).Path
            if ($p) { $candidates += (Join-Path $p '7z.exe') }
        } catch { }
    }
    $cmd = Get-Command '7z.exe' -ErrorAction SilentlyContinue
    if ($cmd) { $candidates += $cmd.Source }
    $own = Join-Path $Script:RootPath 'downloads\7zr.exe'
    $candidates += $own
    foreach ($c in $candidates) { if ($c -and (Test-Path $c)) { return $c } }
    return $null
}

function Get-7Zip {
    $exe = Find-7Zip
    if ($exe) { return $exe }
    # Last resort: the official standalone console extractor (7zr.exe), which handles .7z archives.
    $own = Join-Path $Script:RootPath 'downloads\7zr.exe'
    Write-Host "    7-Zip not found after install; downloading the standalone extractor from 7-zip.org"
    [void](Invoke-Download -Url 'https://www.7-zip.org/a/7zr.exe' -Dest $own -Headers @{})
    return $own
}

function Install-BaseTools {
    Write-Step "Installing base tools with winget (7-Zip, Git, Python 3.12, FFmpeg, Ollama)"
    if (-not (Test-Command 'winget')) {
        throw "winget is not available. Install 'App Installer' from the Microsoft Store, then rerun."
    }
    $packages = @(
        @{ Id = '7zip.7zip';          Check = { [bool](Find-7Zip) } },
        @{ Id = 'Git.Git';            Check = { Test-Command 'git' } },
        @{ Id = 'Python.Python.3.12'; Check = { (Test-Command 'py') -and ((& py -3.12 --version 2>$null) -match '3\.12') } },
        @{ Id = 'Gyan.FFmpeg';        Check = { Test-Command 'ffmpeg' } },
        @{ Id = 'Ollama.Ollama';      Check = { Test-Command 'ollama' } }
    )
    foreach ($p in $packages) {
        if (& $p.Check) { Write-Ok "$($p.Id) already installed"; continue }
        Write-Host "    installing $($p.Id) ..."
        & winget install --id $p.Id -e --silent --accept-source-agreements --accept-package-agreements | Out-Host
        Update-SessionPath
        if (& $p.Check) { Write-Ok "$($p.Id) installed" }
        else { Write-Warn2 "$($p.Id) may need a new terminal to be found. If a later step fails, close this window and run setup.bat again." }
    }
}

function Install-ComfyUI {
    Write-Step "Installing ComfyUI $ComfyVersion (portable, NVIDIA)"
    $Script:ComfyRoot = Join-Path $Script:RootPath 'ComfyUI_windows_portable'
    $Script:ComfyPy   = Join-Path $Script:ComfyRoot 'python_embeded\python.exe'
    $Script:ComfyDir  = Join-Path $Script:ComfyRoot 'ComfyUI'
    if (Test-Path $Script:ComfyPy) { Write-Ok "ComfyUI already present at $Script:ComfyRoot" }
    else {
        $archive = Join-Path $Script:RootPath 'downloads\ComfyUI_windows_portable_nvidia.7z'
        New-Item -ItemType Directory -Force -Path (Split-Path $archive) | Out-Null
        [void](Invoke-Download -Url $ComfyUrl -Dest $archive -Headers @{})
        Write-Host "    extracting (a few minutes) ..."
        $sevenZip = Get-7Zip
        & $sevenZip x $archive "-o$($Script:RootPath)" -y | Out-Null
        if ($LASTEXITCODE -ne 0 -or -not (Test-Path $Script:ComfyPy)) {
            throw "ComfyUI extraction failed (7-Zip exit $LASTEXITCODE). Delete $archive and rerun if the download was incomplete."
        }
        Write-Ok "ComfyUI extracted"
    }
    # Custom nodes: ComfyUI-Manager (maintenance) and ComfyUI-GGUF (14B video model loader)
    $nodes = @(
        @{ Name = 'ComfyUI-Manager'; Url = 'https://github.com/Comfy-Org/ComfyUI-Manager' },
        @{ Name = 'ComfyUI-GGUF';    Url = 'https://github.com/city96/ComfyUI-GGUF' }
    )
    foreach ($n in $nodes) {
        $dir = Join-Path $Script:ComfyDir "custom_nodes\$($n.Name)"
        if (-not (Test-Path $dir)) {
            & git clone --depth 1 $n.Url $dir | Out-Host
        }
        $req = Join-Path $dir 'requirements.txt'
        if (Test-Path $req) { & $Script:ComfyPy -s -m pip install -q -r $req | Out-Host }
        Write-Ok "$($n.Name) ready"
    }
}

function Get-HfToken {
    if (Test-Path $TokenFile) {
        try {
            $sec = Get-Content $TokenFile | ConvertTo-SecureString
            return [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec))
        } catch { }
    }
    Write-Host ""
    Write-Host "Two models need a free Hugging Face account and a one-time license click:" -ForegroundColor Yellow
    Write-Host "  1. Sign in at https://huggingface.co"
    Write-Host "  2. Accept the license at https://huggingface.co/stabilityai/stable-audio-open-1.0"
    Write-Host "  3. Open https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8 and accept if asked"
    Write-Host "  4. Create a 'Read' token at https://huggingface.co/settings/tokens"
    $sec = Read-Host "Paste the token here (input is hidden; saved encrypted for your Windows account only)" -AsSecureString
    New-Item -ItemType Directory -Force -Path $ConfigDir | Out-Null
    $sec | ConvertFrom-SecureString | Set-Content $TokenFile
    return [Runtime.InteropServices.Marshal]::PtrToStringAuto([Runtime.InteropServices.Marshal]::SecureStringToBSTR($sec))
}

function Invoke-Download([string]$Url, [string]$Dest, [hashtable]$Headers) {
    if (Test-Path $Dest) { return 'present' }
    $part = "$Dest.part"
    New-Item -ItemType Directory -Force -Path (Split-Path $Dest) | Out-Null
    $curlArgs = @('-L', '--fail', '--retry', '5', '--retry-delay', '5', '-C', '-', '-o', $part, '--progress-bar')
    foreach ($k in $Headers.Keys) { $curlArgs += @('-H', "${k}: $($Headers[$k])") }
    $curlArgs += $Url
    & curl.exe @curlArgs
    if ($LASTEXITCODE -ne 0) {
        # 22 = HTTP error (401/403 usually means license not accepted or bad token)
        throw "Download failed (curl exit $LASTEXITCODE): $Url"
    }
    Move-Item -Force $part $Dest
    return 'downloaded'
}

function Install-Models {
    Write-Step "Downloading models (resumable; roughly 40 to 60 GB)"
    $manifest = Get-Content (Join-Path $PSScriptRoot 'models.json') -Raw | ConvertFrom-Json
    $quant = 'Q5_K_M'
    if ($Script:RamGB -lt 48) { $quant = 'Q4_K_M' }
    $token = $null
    $modelsDir = Join-Path $Script:ComfyDir 'models'
    foreach ($m in $manifest.models) {
        if ($m.profile -eq 'quality' -and $SkipQuality) { continue }
        $file = $m.file.Replace('{QUANT}', $quant)
        $dest = Join-Path $modelsDir ($m.dest.Replace('{QUANT}', $quant).Replace('/', '\'))
        if (Test-Path $dest) { Write-Ok "$($m.name) already downloaded"; continue }
        $headers = @{}
        if ($m.gated) {
            if (-not $token) { $token = Get-HfToken }
            $headers['Authorization'] = "Bearer $token"
        }
        $url = "https://huggingface.co/$($m.repo)/resolve/main/$file"
        Write-Host "    $($m.name) (~$($m.approx_gb) GB)"
        try {
            [void](Invoke-Download -Url $url -Dest $dest -Headers $headers)
            Write-Ok "$($m.name)"
        } catch {
            if ($m.gated) {
                Add-Result 'Models' 'FAIL' "$($m.name): access refused. Accept the license at https://huggingface.co/$($m.repo) and check the token. To re-enter the token, delete $TokenFile and rerun."
            } else {
                Add-Result 'Models' 'FAIL' "$($m.name): $($_.Exception.Message). Rerun setup.bat to resume."
            }
        }
    }
}

function Install-Ollama {
    Write-Step "Setting up the local LLM ($OllamaModel)"
    $ollamaDir = Join-Path $Script:RootPath 'ollama-models'
    New-Item -ItemType Directory -Force -Path $ollamaDir | Out-Null
    if ([Environment]::GetEnvironmentVariable('OLLAMA_MODELS', 'User') -ne $ollamaDir) {
        [Environment]::SetEnvironmentVariable('OLLAMA_MODELS', $ollamaDir, 'User')
        $env:OLLAMA_MODELS = $ollamaDir
        # restart the Ollama server so it uses the new model folder
        Get-Process -Name 'ollama*' -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue
        Start-Sleep -Seconds 2
    }
    if (-not (Test-OllamaUp)) {
        Start-Process -FilePath 'ollama' -ArgumentList 'serve' -WindowStyle Hidden
        for ($i = 0; $i -lt 30 -and -not (Test-OllamaUp); $i++) { Start-Sleep -Seconds 1 }
    }
    if (-not (Test-OllamaUp)) { Add-Result 'Ollama' 'FAIL' 'Server did not start. Open the Ollama app once, then rerun.'; return }
    & ollama pull $OllamaModel | Out-Host
    Write-Ok "$OllamaModel ready (models stored in $ollamaDir)"
}

function Test-OllamaUp {
    try { Invoke-RestMethod -Uri 'http://127.0.0.1:11434/api/version' -TimeoutSec 2 | Out-Null; return $true } catch { return $false }
}

function Install-PipelineVenv {
    Write-Step "Creating the sleepjourney Python environment"
    $venv = Join-Path $Script:RootPath 'venv'
    $py = Join-Path $venv 'Scripts\python.exe'
    if (-not (Test-Path $py)) { & py -3.12 -m venv $venv | Out-Host }
    & $py -m pip install -q --upgrade pip | Out-Host
    & $py -m pip install -q -r (Join-Path $RepoRoot 'requirements.txt') | Out-Host
    Write-Ok "Python environment at $venv"
}

# ---------------------------------------------------------------- health checks
function Test-Encoder {
    Write-Step "Testing AV1 hardware encoding"
    if (-not (Test-Command 'ffmpeg')) { Add-Result 'FFmpeg' 'FAIL' 'ffmpeg not found'; return }
    $out = Join-Path $Script:RootPath 'logs\nvenc_test.mp4'
    $sw = [Diagnostics.Stopwatch]::StartNew()
    & ffmpeg -hide_banner -loglevel error -y -f lavfi -i 'testsrc2=size=1920x1080:rate=30' -t 20 -c:v av1_nvenc -cq 32 $out
    $sw.Stop()
    if ($LASTEXITCODE -eq 0 -and (Test-Path $out)) {
        $fps = [math]::Round(600 / $sw.Elapsed.TotalSeconds)
        Add-Result 'AV1 NVENC' 'OK' "20 s of 1080p encoded in $([math]::Round($sw.Elapsed.TotalSeconds,1)) s (about $fps fps)"
    } else {
        Add-Result 'AV1 NVENC' 'FAIL' 'av1_nvenc test failed. Update the NVIDIA driver and FFmpeg.'
    }
}

function Test-ComfyUI {
    Write-Step "Starting ComfyUI headless and generating a 30 s rain clip"
    if (-not (Test-Path $Script:ComfyPy)) { Add-Result 'ComfyUI' 'FAIL' 'not installed'; return }
    $log = Join-Path $Script:RootPath 'logs\comfyui_smoketest.log'
    $proc = Start-Process -FilePath $Script:ComfyPy -WorkingDirectory $Script:ComfyRoot -PassThru -NoNewWindow `
        -ArgumentList @('-s', 'ComfyUI\main.py', '--windows-standalone-build', '--disable-auto-launch', '--port', '8188') `
        -RedirectStandardOutput $log -RedirectStandardError "$log.err"
    try {
        $up = $false
        for ($i = 0; $i -lt 180; $i++) {
            try { $stats = Invoke-RestMethod 'http://127.0.0.1:8188/system_stats' -TimeoutSec 2; $up = $true; break } catch { Start-Sleep -Seconds 1 }
        }
        if (-not $up) { Add-Result 'ComfyUI' 'FAIL' "did not start within 3 minutes; see $log.err"; return }
        $dev = $stats.devices | Select-Object -First 1
        Add-Result 'ComfyUI' 'OK' "running on $($dev.name), $([math]::Round($dev.vram_total/1GB,1)) GB VRAM"

        $wf = Get-Content (Join-Path $PSScriptRoot 'workflows\smoketest_stable_audio.json') -Raw | ConvertFrom-Json
        $body = @{ prompt = $wf; client_id = 'sleepjourney-setup' } | ConvertTo-Json -Depth 20
        $sw = [Diagnostics.Stopwatch]::StartNew()
        try {
            $resp = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8188/prompt' -Body $body -ContentType 'application/json'
        } catch {
            Add-Result 'Stable Audio test' 'FAIL' "ComfyUI rejected the workflow: $($_.ErrorDetails.Message)"
            return
        }
        $id = $resp.prompt_id
        $done = $false
        for ($i = 0; $i -lt 600; $i++) {
            Start-Sleep -Seconds 1
            $hist = Invoke-RestMethod "http://127.0.0.1:8188/history/$id"
            if ($hist.$id) {
                $status = $hist.$id.status
                if ($status.status_str -eq 'error') {
                    Add-Result 'Stable Audio test' 'FAIL' "generation error; see $log.err"
                    return
                }
                if ($status.completed) { $done = $true; break }
            }
        }
        $sw.Stop()
        if ($done) {
            $outDir = Join-Path $Script:ComfyDir 'output\sleepjourney_smoketest'
            Add-Result 'Stable Audio test' 'OK' "30 s clip in $([math]::Round($sw.Elapsed.TotalSeconds)) s. Listen: $outDir"
        } else {
            Add-Result 'Stable Audio test' 'FAIL' 'timed out after 10 minutes'
        }
    } finally {
        if ($proc -and -not $proc.HasExited) { Stop-Process -Id $proc.Id -Force }
    }
}

function Test-Ollama {
    Write-Step "Testing the local LLM (scene plan as JSON)"
    if (-not (Test-OllamaUp)) { Add-Result 'Ollama' 'FAIL' 'server not running'; return }
    $req = @{
        model = $OllamaModel
        prompt = 'Return JSON with keys "layers" (list of 6 short sound layer descriptions) and "visual" (one sentence) for: Appalachian midnight train ride, drizzle storm.'
        format = 'json'
        stream = $false
        keep_alive = 0
    } | ConvertTo-Json
    $sw = [Diagnostics.Stopwatch]::StartNew()
    try {
        $r = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:11434/api/generate' -Body $req -ContentType 'application/json' -TimeoutSec 300
        $sw.Stop()
        $parsed = $r.response | ConvertFrom-Json
        $n = @($parsed.layers).Count
        Add-Result 'Ollama test' 'OK' "valid JSON plan with $n layers in $([math]::Round($sw.Elapsed.TotalSeconds)) s"
    } catch {
        Add-Result 'Ollama test' 'FAIL' $_.Exception.Message
    }
}

function Write-Report {
    $report = Join-Path $Script:RootPath 'logs\setup-report.md'
    $lines = @('# sleepjourney setup report', '', "Run: $(Get-Date -Format 'yyyy-MM-dd HH:mm')", "Folder: $Script:RootPath", '', '| Area | Status | Detail |', '| --- | --- | --- |')
    foreach ($r in $Script:Results) { $lines += "| $($r.Area) | $($r.Status) | $($r.Detail.Replace('|','/')) |" }
    $lines | Set-Content -Encoding UTF8 $report
    Write-Host ""
    Write-Host "Report saved to $report" -ForegroundColor Cyan
    $fails = @($Script:Results | Where-Object { $_.Status -eq 'FAIL' }).Count
    if ($fails -eq 0) { Write-Host "All checks passed. sleepjourney is ready for the proof of concept." -ForegroundColor Green }
    else { Write-Host "$fails check(s) failed. Fix the items above and run setup.bat again; finished steps are skipped." -ForegroundColor Yellow }
}

# ---------------------------------------------------------------- main
Get-ChildItem -Path $RepoRoot -Recurse -File | Unblock-File -ErrorAction SilentlyContinue
Update-SessionPath

$Script:RootPath = Select-Root
if (-not $Script:RootPath) { throw 'No folder chosen.' }
New-Item -ItemType Directory -Force -Path $Script:RootPath | Out-Null
$Script:RootPath = (Resolve-Path $Script:RootPath).Path
foreach ($sub in 'logs', 'renders', 'downloads') { New-Item -ItemType Directory -Force -Path (Join-Path $Script:RootPath $sub) | Out-Null }
New-Item -ItemType Directory -Force -Path $ConfigDir | Out-Null
@{ root = $Script:RootPath; repo = $RepoRoot; comfy_version = $ComfyVersion; ollama_model = $OllamaModel } | ConvertTo-Json | Set-Content $ConfigFile

Start-Transcript -Path (Join-Path $Script:RootPath ("logs\setup-{0}.log" -f (Get-Date -Format 'yyyyMMdd-HHmmss'))) | Out-Null
try {
    Write-Host "sleepjourney setup  |  folder: $Script:RootPath" -ForegroundColor Cyan
    $Script:ComfyRoot = Join-Path $Script:RootPath 'ComfyUI_windows_portable'
    $Script:ComfyPy   = Join-Path $Script:ComfyRoot 'python_embeded\python.exe'
    $Script:ComfyDir  = Join-Path $Script:ComfyRoot 'ComfyUI'

    Test-Prerequisites
    if (-not $CheckOnly) {
        Install-BaseTools
        Install-ComfyUI
        Install-Models
        Install-Ollama
        Install-PipelineVenv
    }
    Test-Encoder
    if (-not $SkipSmokeTest) {
        Test-ComfyUI
        Test-Ollama
    }
    Write-Report
} catch {
    Write-Bad $_.Exception.Message
    Add-Result 'Setup' 'FAIL' $_.Exception.Message
    Write-Report
} finally {
    Stop-Transcript | Out-Null
}
