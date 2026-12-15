#!/usr/bin/env bash
# Start (or check, or stop) one Ollama server per GPU with the settings from .gpu_env.
# GPU g gets port PORT_BASE+g (default 11434); workers reach it through OLLAMA_BASE_URL.
# Several jobs on one cluster node need different PORT_BASE values (the job scripts set one).
#   bash scripts/gpu_ollama.sh start | status | stop
set -euo pipefail
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}" no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
[ -f .gpu_env ] && source .gpu_env
GPUS=${GPUS:-1}
PORT_BASE=${PORT_BASE:-11434}
mkdir -p logs
up() { curl -fsS "http://127.0.0.1:$1/api/version" >/dev/null 2>&1; }
case "${1:-start}" in
  start)
    for g in $(seq 0 $((GPUS - 1))); do
      port=$((PORT_BASE + g))
      if up "$port"; then echo "GPU $g: Ollama already running on port $port"; continue; fi
      CUDA_VISIBLE_DEVICES=$g OLLAMA_HOST=127.0.0.1:$port nohup ollama serve > "logs/ollama_port$port.log" 2>&1 &
      for _ in $(seq 1 90); do up "$port" && break; sleep 1; done
      up "$port" || { echo "Ollama on GPU $g did not start; see logs/ollama_port$port.log" >&2; exit 1; }
      echo "GPU $g: Ollama up on port $port (${OLLAMA_NUM_PARALLEL:-1} parallel slots)"
    done ;;
  status)
    for g in $(seq 0 $((GPUS - 1))); do
      port=$((PORT_BASE + g))
      if up "$port"; then echo "GPU $g (port $port): up"; OLLAMA_HOST=127.0.0.1:$port ollama ps; else echo "GPU $g (port $port): down"; fi
    done ;;
  stop) pkill -u "$(id -u)" -f "ollama serve" && echo "stopped" || echo "was not running" ;;
esac
