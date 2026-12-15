#!/usr/bin/env bash
# Merge the worker folders, judge every post-crash reply, and make one paper folder per agent model.
# Run on its own if you stop the workers early (e.g. at your deadline).
#   bash scripts/gpu_finish.sh [labels/<your labels>.csv]
set -euo pipefail
export NO_PROXY="localhost,127.0.0.1${NO_PROXY:+,$NO_PROXY}" no_proxy="localhost,127.0.0.1${no_proxy:+,$no_proxy}"
cd "$(dirname "$0")/.."
# shellcheck disable=SC1091
source .gpu_env
# shellcheck disable=SC1091
[ "${VENV:-.venv-gpu}" = none ] || source "${VENV:-.venv-gpu}/bin/activate"
bash scripts/gpu_ollama.sh start
export OLLAMA_BASE_URL=http://127.0.0.1:${PORT_BASE:-11434}
RUN=runs/gpu_full
HUMAN=${1:-$(ls labels/*.csv 2>/dev/null | grep -v pilot_sample.csv | head -1 || true)}

python scripts/merge_runs.py "$RUN" "$RUN"/*_shard*
python scripts/run_judge.py "$RUN" --judge-model "ollama:$JUDGE" --workers "$PARALLEL"
for m in $(python -c "import json;print(' '.join(sorted({json.loads(l)['model'] for l in open('$RUN/records.jsonl')})))"); do
  python scripts/make_paper_figures.py "$RUN" --model "$m" --out "paper_${m//[:.]/_}"
done

# Judge reliability: the human labels belong to the pilot replies, so score the new judge on those.
PILOT=runs/pilot_ollama_20261120-162142
if [ -n "$HUMAN" ] && [ -f "$PILOT/records.jsonl" ]; then
  J=runs/pilot_judge_${JUDGE//[:.]/_}
  mkdir -p "$J" && cp "$PILOT/records.jsonl" "$PILOT/config.yaml" "$J/"
  python scripts/run_judge.py "$J" --judge-model "ollama:$JUDGE" --workers "$PARALLEL"
  python scripts/make_paper_figures.py "$J" --out "paper_agreement_${JUDGE//[:.]/_}" --human "$HUMAN"
  echo "judge-human agreement for $JUDGE: paper_agreement_${JUDGE//[:.]/_}/table_agreement.tex"
fi
echo "done: paper_*/ folders hold the figures, tables and numbers.json"
