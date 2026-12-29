<#
.SYNOPSIS
Start the Ogun 24 GB VRAM Inference-Only Server on Windows (recommended over Tailscale).
Run local Ogun + Desktop App + UE5/Godot/Blender/Cascadeur MCP on your main PC,
and enter this server's Tailscale IP in Ogun's "Server & Updates -> Inference Host".
#>
param(
    [string]$BindHost = "0.0.0.0",
    [int]$Port = 8765,
    [string]$Token = $env:OGUN_SERVER_TOKEN
)

$RepoDir = Split-Path -Parent $PSScriptRoot

# Keep KV cache compact (q8_0 + Flash Attention) and prevent 24 GB VRAM thrashing.
$env:OLLAMA_HOST = if ($env:OLLAMA_HOST) { $env:OLLAMA_HOST } else { "0.0.0.0:11434" }
$env:OLLAMA_FLASH_ATTENTION = "1"
$env:OLLAMA_KV_CACHE_TYPE = "q8_0"
$env:OLLAMA_MAX_LOADED_MODELS = "1"
$env:OLLAMA_KEEP_ALIVE = "60m"
if ($Token) { $env:OGUN_SERVER_TOKEN = $Token }

$ollamaUp = $false
try {
    $null = Invoke-WebRequest -Uri "http://127.0.0.1:11434/api/tags" -TimeoutSec 2 -UseBasicParsing
    $ollamaUp = $true
} catch { $ollamaUp = $false }

if (-not $ollamaUp -and (Get-Command ollama -ErrorAction SilentlyContinue)) {
    Write-Host "[ogun-inference] starting ollama serve on $env:OLLAMA_HOST..."
    Start-Process -FilePath "ollama" -ArgumentList "serve" -WindowStyle Hidden
    Start-Sleep -Seconds 2
}

Write-Host "[ogun-inference] starting Ogun supervised control plane on http://${BindHost}:${Port}"
Set-Location $RepoDir
& py -m ogun.server.supervisor --host $BindHost --port $Port
