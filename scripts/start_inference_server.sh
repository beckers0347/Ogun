#!/usr/bin/env bash
# Start the Ogun 24 GB VRAM Inference-Only Server (Linux — recommended with Tailscale).
# Run local Ogun + Desktop App + UE5/Godot/Blender/Cascadeur MCP on your Windows PC,
# and enter this server's Tailscale IP in Ogun's "Server & Updates -> Inference Host".
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PORT="${OGUN_SERVER_PORT:-8765}"
HOST="${OGUN_SERVER_HOST:-0.0.0.0}"

# Keep KV cache compact (q8_0 + Flash Attention) and avoid multi-model VRAM thrashing on 24 GB GPUs.
export OLLAMA_HOST="${OLLAMA_HOST:-0.0.0.0:11434}"
export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"
export OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}"
export OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-1}"
export OLLAMA_KEEP_ALIVE="${OLLAMA_KEEP_ALIVE:-60m}"

if command -v ollama >/dev/null 2>&1; then
  if ! curl -sf http://127.0.0.1:11434/api/tags >/dev/null 2>&1; then
    echo "[ogun-inference] starting ollama serve on ${OLLAMA_HOST}..."
    nohup ollama serve >/tmp/ogun_ollama.log 2>&1 &
    sleep 2
  fi
fi

echo "[ogun-inference] starting Ogun supervised control plane on http://${HOST}:${PORT}"
echo "[ogun-inference] tip: bind/firewall via Tailscale and set OGUN_SERVER_TOKEN for auth."
cd "${REPO_DIR}"
exec python3 -m ogun.server.supervisor --host "${HOST}" --port "${PORT}"
