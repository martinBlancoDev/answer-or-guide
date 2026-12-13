<#
.SYNOPSIS
  Start / stop / check the local llama.cpp server for LFM2.5-VL-1.6B (Track D).

.DESCRIPTION
  Reads configs/local_model.yaml (via `uv run python`), builds the llama-server command line and runs it
  either natively (llama-server.exe from winget / an official release zip) or in the official
  llama.cpp Docker image (ghcr.io/ggml-org/llama.cpp:server-*, CPU build). Then waits until
  GET /health returns 200 (model loaded). CPU only: --device none, --no-mmproj-offload.

  Logs:  logs/llama_server.log            (everything llama-server prints, both backends)
  The native server runs as a detached, hidden process: stop it with -Action stop.
  State: logs/llama_server.state.json     (backend + PID or container name, used by -Action stop)

.PARAMETER Action
  start (default) | stop | status | print  (print = show the command line, start nothing)

.PARAMETER Backend
  native | docker. Default: server.backend in the config.

.PARAMETER ExtraArgs
  Extra llama-server arguments for this start only, whitespace-separated,
  e.g. -ExtraArgs "--image-max-tokens 256".

.EXAMPLE
  powershell -ExecutionPolicy Bypass -File scripts\serve_llama.ps1
  powershell -ExecutionPolicy Bypass -File scripts\serve_llama.ps1 -Action status
  powershell -ExecutionPolicy Bypass -File scripts\serve_llama.ps1 -Action stop
  powershell -ExecutionPolicy Bypass -File scripts\serve_llama.ps1 -Backend native -Action print
  powershell -ExecutionPolicy Bypass -File scripts\serve_llama.ps1 -Device Vulkan0 -GpuLayers 99 -MmprojDevice Vulkan0
#>
param(
    [ValidateSet("start", "stop", "status", "print")] [string]$Action = "start",
    [ValidateSet("", "native", "docker")] [string]$Backend = "",
    [string]$Config = "",
    [string]$Device = "",          # override server.device (e.g. Vulkan0 = Intel Iris Xe iGPU)
    [int]$GpuLayers = -1,          # override server.gpu_layers (99 = all LM layers on -Device)
    [string]$MmprojDevice = "",    # override server.mmproj_device (none = vision encoder on CPU)
    [string[]]$ExtraArgs = @()
)

$ErrorActionPreference = "Stop"
$RepoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
if (-not $Config) { $Config = Join-Path $RepoRoot "configs\local_model.yaml" }
$LogsDir = Join-Path $RepoRoot "logs"
$StateFile = Join-Path $LogsDir "llama_server.state.json"

function Read-LocalConfig([string]$Path) {
    # PowerShell 5.1 has no YAML parser: let the project's Python read it and hand back JSON.
    $py = "import json,sys,yaml; print(json.dumps(yaml.safe_load(open(sys.argv[1], encoding='utf-8'))))"
    Push-Location $RepoRoot
    try { $json = & uv run --quiet python -c $py $Path } finally { Pop-Location }
    if ($LASTEXITCODE -ne 0 -or -not $json) { throw "Could not read $Path (uv run python failed)." }
    return (($json -join "`n") | ConvertFrom-Json)
}

function Find-NativeServer($cfg) {
    if ($cfg.server.native_exe) { return [string]$cfg.server.native_exe }
    $cmd = Get-Command "llama-server.exe" -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $candidates = @()
    $wg = Join-Path $env:LOCALAPPDATA "Microsoft\WinGet\Packages"
    if (Test-Path $wg) {
        $candidates += Get-ChildItem $wg -Directory -Filter "ggml.llamacpp*" | ForEach-Object { Join-Path $_.FullName "llama-server.exe" }
    }
    if (Test-Path "C:\data\tools\llama.cpp") {
        $candidates += Get-ChildItem "C:\data\tools\llama.cpp" -Directory | Sort-Object Name -Descending | ForEach-Object { Join-Path $_.FullName "llama-server.exe" }
    }
    foreach ($c in $candidates) { if (Test-Path $c) { return $c } }
    throw "llama-server.exe not found. Install with: winget install --id ggml.llamacpp -e (see docs/local_model.md)."
}

function Get-ServerArgs($cfg, [string]$ModelPath, [string]$MmprojPath, [string]$ListenHost, [int]$ListenPort, [string]$LogFile) {
    $s = $cfg.server
    $sp = $cfg.sampling
    $a = @(
        "-m", $ModelPath, "--mmproj", $MmprojPath,
        "--host", $ListenHost, "--port", "$ListenPort",
        "-c", "$($s.ctx_size)", "-t", "$($s.threads)", "-np", "$($s.parallel)",
        "-to", "$($s.server_timeout_s)", "--no-webui",
        "--temp", "$($sp.temperature)", "--min-p", "$($sp.min_p)", "--repeat-penalty", "$($sp.repeat_penalty)",
        "--log-file", $LogFile
    )
    # Device placement: language model on $dev (with $ngl layers), vision encoder (mmproj) on $mmdev.
    $dev = if ($Device) { $Device } elseif ($s.device) { [string]$s.device } else { "none" }
    $ngl = if ($GpuLayers -ge 0) { $GpuLayers } elseif ($null -ne $s.gpu_layers) { [int]$s.gpu_layers } else { 0 }
    $mmdev = if ($MmprojDevice) { $MmprojDevice } elseif ($s.mmproj_device) { [string]$s.mmproj_device } else { "none" }
    $a += @("--device", $dev)
    if ($dev -ne "none") { $a += @("-ngl", "$ngl") }
    if ($mmdev -eq "none") { $a += "--no-mmproj-offload" } else { $a += @("--mmproj-device", $mmdev) }
    if ($s.image_max_tokens) { $a += @("--image-max-tokens", "$($s.image_max_tokens)") }
    if ($s.extra_args) { $a += @($s.extra_args | ForEach-Object { "$_" }) }
    if ($ExtraArgs) { $a += @($ExtraArgs | ForEach-Object { $_ -split '\s+' } | Where-Object { $_ }) }
    return $a
}

function Format-CommandLine([string]$Exe, [string[]]$ArgList) {
    $quoted = $ArgList | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }
    return ($Exe + " " + ($quoted -join " "))
}

function Test-Health([string]$BaseUrl) {
    try {
        $r = Invoke-WebRequest -Uri "$BaseUrl/health" -UseBasicParsing -TimeoutSec 3
        return ($r.StatusCode -eq 200)
    } catch { return $false }
}

function Test-DockerReady {
    $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
    try { $out = (& docker info --format "{{.ServerVersion}}" 2>&1) -join " " } catch { $out = "$_" }
    $ErrorActionPreference = $prev
    if ($LASTEXITCODE -ne 0 -or $out -match "paused|error|cannot|not") {
        throw "Docker is not usable: $out`nIf Docker Desktop is paused, resume it from the whale menu (or use -Backend native)."
    }
}

# ------------------------------------------------------------------------------------------------
$cfg = Read-LocalConfig $Config
if (-not $Backend) { $Backend = [string]$cfg.server.backend }
$ListenHost = [string]$cfg.server.host
$Port = [int]$cfg.server.port
$BaseUrl = "http://${ListenHost}:$Port"
$ModelDir = if ($env:LFM_MODEL_DIR) { $env:LFM_MODEL_DIR } else { [string]$cfg.weights.model_dir }
$ModelFile = [string]$cfg.weights.model_file
$MmprojFile = [string]$cfg.weights.mmproj_file
$Container = [string]$cfg.server.docker_container
New-Item -ItemType Directory -Force -Path $LogsDir | Out-Null

switch ($Action) {
    "status" {
        $state = if (Test-Path $StateFile) { Get-Content $StateFile -Raw | ConvertFrom-Json } else { $null }
        $healthy = Test-Health $BaseUrl
        Write-Output ("health {0}: {1}" -f $BaseUrl, $(if ($healthy) { "ok" } else { "not reachable / loading" }))
        if ($state) { Write-Output ("state: " + ($state | ConvertTo-Json -Compress)) }
        if ($state -and $state.backend -eq "native" -and $state.pid) {
            $p = Get-Process -Id $state.pid -ErrorAction SilentlyContinue
            if ($p) { Write-Output ("native PID {0}: working set {1:N0} MB, peak {2:N0} MB" -f $p.Id, ($p.WorkingSet64 / 1MB), ($p.PeakWorkingSet64 / 1MB)) }
        }
        if ($state -and $state.backend -eq "docker") { & docker stats --no-stream --format "{{.Name}}: CPU {{.CPUPerc}}, mem {{.MemUsage}}" $Container }
        exit $(if ($healthy) { 0 } else { 1 })
    }

    "stop" {
        $state = if (Test-Path $StateFile) { Get-Content $StateFile -Raw | ConvertFrom-Json } else { $null }
        $kind = if ($state) { $state.backend } else { $Backend }
        if ($kind -eq "docker") {
            $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
            & docker stop $Container 2>&1 | Out-Null
            & docker rm -f $Container 2>&1 | Out-Null
            $ErrorActionPreference = $prev
            Write-Output "Stopped container $Container (if it was running)."
        } elseif ($state -and $state.pid) {
            $p = Get-Process -Id $state.pid -ErrorAction SilentlyContinue
            if ($p -and $p.ProcessName -like "llama-server*") { Stop-Process -Id $p.Id -Force; Write-Output "Stopped llama-server PID $($p.Id)." }
            else { Write-Output "No running llama-server with PID $($state.pid)." }
        } else {
            Get-Process -Name "llama-server" -ErrorAction SilentlyContinue | ForEach-Object { Stop-Process -Id $_.Id -Force; Write-Output "Stopped llama-server PID $($_.Id)." }
        }
        if (Test-Path $StateFile) { Remove-Item $StateFile -Force }
        exit 0
    }

    default {
        # start / print
        $modelPath = Join-Path $ModelDir $ModelFile
        $mmprojPath = Join-Path $ModelDir $MmprojFile
        foreach ($f in @($modelPath, $mmprojPath)) {
            if (-not (Test-Path $f)) { throw "Missing weight file: $f (see docs/local_model.md for the download)." }
        }
        if ($Backend -eq "docker") {
            $image = [string]$cfg.server.docker_image
            $serverArgs = Get-ServerArgs $cfg "/models/$ModelFile" "/models/$MmprojFile" "0.0.0.0" 8080 "/logs/llama_server.log"
            $dockerArgs = @("run", "-d", "--rm", "--name", $Container,
                "-p", "${ListenHost}:${Port}:8080",            # bound to localhost only
                "-v", "$($ModelDir -replace '\\', '/'):/models:ro",
                "-v", "$($LogsDir -replace '\\', '/'):/logs",
                $image) + $serverArgs
            $cmdLine = Format-CommandLine "docker" $dockerArgs
        } else {
            $exe = Find-NativeServer $cfg
            $logFile = Join-Path $LogsDir "llama_server.log"
            $serverArgs = Get-ServerArgs $cfg $modelPath $mmprojPath $ListenHost $Port $logFile
            $cmdLine = Format-CommandLine $exe $serverArgs
        }
        Write-Output "backend: $Backend"
        Write-Output "command: $cmdLine"
        if ($Action -eq "print") { exit 0 }

        if (Test-Health $BaseUrl) { Write-Output "A server is already healthy at $BaseUrl - nothing to do."; exit 0 }

        $t0 = Get-Date
        if ($Backend -eq "docker") {
            Test-DockerReady
            $prev = $ErrorActionPreference; $ErrorActionPreference = "Continue"
            & docker rm -f $Container 2>&1 | Out-Null
            $ErrorActionPreference = $prev
            $cid = (& docker @dockerArgs)
            if ($LASTEXITCODE -ne 0) { throw "docker run failed (exit $LASTEXITCODE)." }
            @{ backend = "docker"; container = $Container; id = "$cid"; image = $image; started = $t0.ToString("o") } |
                ConvertTo-Json | Set-Content -Path $StateFile -Encoding UTF8
        } else {
            # Detached, hidden process (ShellExecute: no inherited handles, so callers that capture this
            # script's output do not block until the server exits). llama-server writes everything it
            # prints to --log-file (logs/llama_server.log).
            $argString = ($serverArgs | ForEach-Object { if ($_ -match '\s') { '"' + $_ + '"' } else { $_ } }) -join " "
            $proc = Start-Process -FilePath $exe -ArgumentList $argString -PassThru -WindowStyle Hidden
            @{ backend = "native"; pid = $proc.Id; exe = $exe; started = $t0.ToString("o") } |
                ConvertTo-Json | Set-Content -Path $StateFile -Encoding UTF8
        }

        $deadline = $t0.AddSeconds([int]$cfg.server.startup_timeout_s)
        while ((Get-Date) -lt $deadline) {
            if (Test-Health $BaseUrl) {
                Write-Output ("llama-server healthy at {0} after {1:N1} s" -f $BaseUrl, ((Get-Date) - $t0).TotalSeconds)
                exit 0
            }
            if ($Backend -eq "native" -and $proc.HasExited) {
                $code = "0x{0:X}" -f $proc.ExitCode
                $srvLog = Join-Path $LogsDir "llama_server.log"
                if (Test-Path $srvLog) { Get-Content $srvLog -Tail 30 }
                if ($code -eq "0xC0E90002") { Write-Output "Exit 0xC0E90002 = blocked by Windows code integrity (Smart App Control). See docs/local_model.md." }
                throw "llama-server exited with code $code."
            }
            if ($Backend -eq "docker") {
                $running = (& docker inspect -f "{{.State.Running}}" $Container 2>$null)
                if ($running -ne "true") {
                    # --rm removes a crashed container, so read the server log from the mounted logs dir.
                    $srvLog = Join-Path $LogsDir "llama_server.log"
                    if (Test-Path $srvLog) { Get-Content $srvLog -Tail 30 }
                    throw "Container $Container is not running."
                }
            }
            Start-Sleep -Seconds 2
        }
        throw "llama-server not healthy after $($cfg.server.startup_timeout_s) s; see logs\llama_server.log"
    }
}
