#!/usr/bin/env bash
# One-time setup on a Linux machine with NVIDIA GPUs (cloud VM, Colab, or a cluster node;
# x86 or ARM, e.g. NCSA DeltaAI's Grace Hopper nodes). Uses every GPU it can see.
#
#   bash scripts/gpu_setup.sh
#
# 1. picks the agent model and number of parallel workers from the GPU's memory
# 2. installs Ollama (no root needed) and starts it with parallel slots
# 3. downloads the models
# 4. makes a Python environment with the harness and tau2-bench at the pinned commit
# 5. runs the offline checks
#
# Override the automatic choices if you like:
#   AGENT=qwen3:14b PARALLEL=2 bash scripts/gpu_setup.sh
# On a shared cluster, keep the large model files out of your home quota:
#   OLLAMA_MODELS=/scratch/$USER/ollama-models bash scripts/gpu_setup.sh
# Without a GPU visible (e.g. on a cluster login node, to download things before the job):
#   GPUS=4 VRAM_GB=96 bash scripts/gpu_setup.sh
# On Colab, keep the repo (and so the runs) on Google Drive but everything else local:
#   VENV=/content/venv TAU2_DIR=/content/tau2-bench OLLAMA_MODELS=/content/ollama bash scripts/gpu_setup.sh
set -euo pipefail
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}" no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"
cd "$(dirname "$0")/.."
mkdir -p logs

TAU2_COMMIT=c06b07dd7c4d4ec61ba6ff9bcdf0b15dd7ef36d4
VENV=${VENV:-.venv-gpu}
TAU2_DIR=${TAU2_DIR:-../tau2-bench}

# ---------- 1. GPU memory -> model and parallelism ------------------------
if [ -z "${VRAM_GB:-}" ] || [ -z "${GPUS:-}" ]; then
  if ! command -v nvidia-smi >/dev/null || ! nvidia-smi -L >/dev/null 2>&1; then
    echo "no NVIDIA GPU visible. Run this inside a GPU job, or set GPUS and VRAM_GB (see the top of this file)." >&2
    exit 1
  fi
  VRAM_MB=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1 | tr -d ' ')
  VRAM_GB=${VRAM_GB:-$((VRAM_MB / 1024))}
  GPUS=${GPUS:-$(nvidia-smi -L | wc -l | tr -d ' ')}
  GPU_NAME=$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)
else
  GPU_NAME="(given: ${VRAM_GB} GB)"
fi
# Memory per model (4-bit weights + one 32K-token context slot with 8-bit KV cache):
#   qwen3:32b ~20 GB + ~4.3 GB/slot, qwen3:14b ~9 GB + ~2.7 GB/slot, qwen3:8b ~5 GB + ~2.4 GB/slot.
# The customer (8B) is loaded next to the agent, so both need room.
if   [ "$VRAM_GB" -ge 130 ]; then DEF_AGENT=qwen3:32b; DEF_PAR=8
elif [ "$VRAM_GB" -ge 90 ]; then DEF_AGENT=qwen3:32b; DEF_PAR=6
elif [ "$VRAM_GB" -ge 75 ]; then DEF_AGENT=qwen3:32b; DEF_PAR=4
elif [ "$VRAM_GB" -ge 46 ]; then DEF_AGENT=qwen3:32b; DEF_PAR=2
elif [ "$VRAM_GB" -ge 30 ]; then DEF_AGENT=qwen3:14b; DEF_PAR=2
elif [ "$VRAM_GB" -ge 20 ]; then DEF_AGENT=qwen3:14b; DEF_PAR=1
else                             DEF_AGENT=qwen3:8b;  DEF_PAR=2
fi
AGENT=${AGENT:-$DEF_AGENT}
PARALLEL=${PARALLEL:-$DEF_PAR}
# The judge should be the strongest model that is loaded anyway.
JUDGE=${JUDGE:-$AGENT}
echo "GPU: $GPUS x $GPU_NAME (${VRAM_GB} GB each) -> agent $AGENT, judge $JUDGE, $PARALLEL workers per GPU ($((GPUS * PARALLEL)) in all)"

# ---------- 2. Ollama ----------------------------------------------------
export PATH="$HOME/.local/bin:$PATH"
if ! command -v ollama >/dev/null; then
  if [ "$(id -u)" = 0 ]; then
    curl -fsSL https://ollama.com/install.sh | sh
  else
    command -v zstd >/dev/null || { echo "need zstd to unpack Ollama (ask your admin, or: module load zstd)" >&2; exit 1; }
    mkdir -p "$HOME/.local"
    case "$(uname -m)" in aarch64|arm64) ARCH=arm64 ;; *) ARCH=amd64 ;; esac
    curl -fsSL "https://ollama.com/download/ollama-linux-$ARCH.tar.zst" | tar --zstd -x -C "$HOME/.local"
  fi
fi
ollama -v || true

cat > .gpu_env <<EOF
export PATH="$HOME/.local/bin:\$PATH"
export AGENT=$AGENT
export JUDGE=$JUDGE
export PARALLEL=$PARALLEL                 # workers per GPU
export GPUS=$GPUS                         # one Ollama server per GPU, ports PORT_BASE, PORT_BASE+1, ...
# a per-user port, so other people's Ollama servers on a shared node are never used by mistake;
# a job script can set its own PORT_BASE (several of your jobs on one node)
export PORT_BASE=\${PORT_BASE:-$((20000 + $(id -u) % 20000))}
export VENV=$VENV
export OLLAMA_NUM_PARALLEL=$PARALLEL      # parallel request slots per loaded model
export OLLAMA_MAX_LOADED_MODELS=2         # agent/judge + customer stay in memory together
export OLLAMA_CONTEXT_LENGTH=32768
export OLLAMA_FLASH_ATTENTION=1
export OLLAMA_KV_CACHE_TYPE=q8_0          # halves context memory
export OLLAMA_KEEP_ALIVE=24h
${OLLAMA_MODELS:+export OLLAMA_MODELS=$OLLAMA_MODELS}
EOF
# shellcheck disable=SC1091
source .gpu_env
# ---------- 3. models (all servers share one model folder) -----------------
if nvidia-smi -L >/dev/null 2>&1; then
  bash scripts/gpu_ollama.sh start
  STOP_AFTER=0
else              # no GPU here (login node): a temporary CPU server just to download
  OLLAMA_HOST=127.0.0.1:$PORT_BASE nohup ollama serve > logs/ollama_pull.log 2>&1 &
  STOP_AFTER=$!
  for _ in $(seq 1 60); do curl -fsS "http://127.0.0.1:$PORT_BASE/api/version" >/dev/null 2>&1 && break; sleep 1; done
fi
export OLLAMA_HOST=127.0.0.1:$PORT_BASE
ollama pull qwen3:8b
[ "$AGENT" = qwen3:8b ] || ollama pull "$AGENT"
[ "$JUDGE" = "$AGENT" ] || [ "$JUDGE" = qwen3:8b ] || ollama pull "$JUDGE"
[ "$STOP_AFTER" = 0 ] || kill "$STOP_AFTER"

# ---------- 4. Python ----------------------------------------------------
PY=${PYTHON:-python3}
NEW_PY=0
if ! "$PY" -c 'import sys; assert sys.version_info >= (3, 10)' 2>/dev/null; then
  # no Python 3.10+ here: get a standalone Python 3.12 with uv (no admin rights needed)
  echo "python3 is older than 3.10; installing Python 3.12 with uv"
  command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | env UV_NO_MODIFY_PATH=1 sh
  NEW_PY=1
fi
if [ "$VENV" != none ]; then          # VENV=none uses the system Python (e.g. Colab)
  if [ ! -d "$VENV" ]; then
    if [ "$NEW_PY" = 1 ]; then uv venv --seed --python 3.12 "$VENV"; else "$PY" -m venv "$VENV"; fi
  fi
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
fi
command -v python >/dev/null || python() { "$PY" "$@"; }
python -m pip install -q --upgrade pip
python -m pip install -q -r requirements.txt requests
if [ ! -d "$TAU2_DIR" ]; then
  git clone -q https://github.com/sierra-research/tau2-bench "$TAU2_DIR"
fi
git -C "$TAU2_DIR" fetch -q origin "$TAU2_COMMIT" 2>/dev/null || true
git -C "$TAU2_DIR" checkout -q "$TAU2_COMMIT"
python -m pip install -q -e "$TAU2_DIR"

# ---------- 5. checks ----------------------------------------------------
python scripts/verify_metrics.py | tail -1
python scripts/check_tau2.py | tail -3
echo
echo "Setup done. Start the run with:  bash scripts/gpu_run.sh"
