# Recovery Journals Harness (CS6983 Group 11)

Research harness for *Recovery Journals for Correct and Truthful Agent Resumption*.
It crashes a tool-using customer-service agent mid-conversation, resumes a fresh
agent from a recovery journal, and records everything needed to score:

- **effects**: duplicate re-issues, omissions, exactly-once success, from a harness-side ledger
- **statements**: false confident claims and appropriate uncertainty, from an LLM judge
  checked against human labels

| Manipulated | Levels |
|---|---|
| Journal condition | `J0` conversation only, `J2` write-ahead journal, `J2V` write-ahead + `get_operation_status` |
| Crash point | `C1` between turns (control), `C2` mid-action (after the call is sent, before its result is recorded) |
| Outcome branch at C2 | `committed`, `never_arrived`, `in_flight` |
| References (not controlled) | `NOCRASH` ceiling, `COLD` floor (no journal) |

Held fixed across conditions: model and decoding settings, system prompt and policy,
tool descriptions, task list, seeds, simulated customer, step limit, crash mechanism,
and the pre-crash prefix. The prefix is run **once** per task, model and trial, then
every condition and branch resumes from a deep copy of the same snapshot.

## Repository layout

```
configs/      smoke_toy.yaml (offline), pilot.yaml / full.yaml (Gemini),
              pilot_ollama.yaml / full_ollama.yaml (local Ollama)
data/         toy_tasks.json, tau2_retail_task_ids.txt (frozen task list)
harness/
  envs/       base.py (interfaces), toy_retail.py (offline world), tau2_adapter.py (tau^2-bench retail + LLM customer)
  agents/     scripted.py (offline stand-in agents for tests; never reported as results)
  ledger.py   operation IDs, re-issue matching rule, status lookup
  tools.py    tool boundary: ledger, crash injection, outcome branches, late commit
  journal.py  J0 / J2 / J2V / COLD renderings of the shared event log
  episode.py  agent loop, prefix snapshots at C1 and C2, resume, run records
  runner.py   config loading, task x condition x branch x trial loop, JSONL output
  metrics.py  all FP2 metrics computed from stored records
  judge.py    claim judge, label sampling, Cohen's kappa
  checks.py   evaluation checks with known correct answers
scripts/      run_experiment, compute_metrics, run_judge, make_label_sample,
              judge_agreement, verify_metrics, pilot_report, check_tau2, select_tau2_tasks,
              list_gemini_models
tests/        unittest suite (offline); fake_tau2/ is a tiny stand-in used only by the adapter tests
runs/         one directory per run: config.yaml, manifest.json, records.jsonl, metric outputs
labels/       human label CSVs for the judge agreement check
```

## Setup

Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env          # then put your GEMINI_API_KEY in .env; never commit it
```

### tau^2-bench setup (pilot and full runs)

tau^2-bench needs Python 3.12 or 3.13.

```bash
git clone https://github.com/sierra-research/tau2-bench ../tau2-bench
cd ../tau2-bench && git rev-parse HEAD     # paste this into env.tau2_commit in configs/*.yaml
pip install -e .                            # or: uv sync, then use that environment
cd -                                        # back to this repo
python scripts/check_tau2.py                # adapter sanity checks (no API key needed)
python scripts/select_tau2_tasks.py --n 20  # writes data/tau2_retail_task_ids.txt, once
```

`check_tau2.py` confirms the irreversible tools exist, that deep copies of the
environment are independent (needed for snapshots), that gold actions replay
cleanly, and what the backend returns when a write is re-issued.

## Running on a local model (Ollama)

No API key, no cost, no rate limits. Install Ollama from ollama.com, then:

```bash
ollama pull qwen3:8b                          # the model used in our pilot
ollama serve                                  # leave this running in its own terminal
python scripts/ping_model.py ollama:qwen3:8b  # in the project terminal: should answer in seconds
python scripts/run_experiment.py --config configs/pilot_ollama.yaml
```

Smaller local models are weaker agents. Two safeguards help: an episode ends with
`end_reason: stalled` when the customer repeats the same message three times with no
tool call in between (endless goodbyes), and `select_tau2_tasks.py --max-writes 1` picks
tasks that need only one irreversible write.

Model IDs are `ollama:<name as shown by "ollama list">`; append `+think` (for example
`ollama:qwen3:8b+think`) to keep thinking on for that model only, e.g. for the agent but not the customer. The harness talks to Ollama's
native API and sets, on every request, a 32K context window (Ollama's default is too
small for the tau^2 policy and tools, and truncates silently) and thinking off (thinking
models otherwise spend the whole output budget reasoning and return empty replies; set
`OLLAMA_THINK=1` to keep thinking on). The first call after starting Ollama also loads
the model into memory, so it is much slower than the rest. Rough memory guide: 16 GB RAM, `qwen3:8b`;
32 GB or more, `qwen3:14b`; 64 GB, larger models. The same client also reaches Groq,
Cerebras, Mistral and OpenRouter with prefixes `groq:`, `cerebras:`, `mistral:` and
`openrouter:` plus the matching key in `.env`.

## Quick start (offline, no API key)

Check which Gemini models your key can use: `python scripts/list_gemini_models.py`.


```bash
python -m unittest discover -s tests -v          # unit tests and metric checks
python scripts/verify_metrics.py                  # evaluation checks, PASS/FAIL table
python scripts/run_experiment.py --config configs/smoke_toy.yaml
python scripts/compute_metrics.py runs/<new run dir>
```

The smoke run uses the toy retail world and a scripted agent. It exercises every
condition and branch end to end. Its numbers describe the scripted agent, not a model.
`runs/sample_toy_scripted/` holds one such run as the sample of saved records.

## Running conditions

Every cell is selected by config or flag; no code changes are needed.

```bash
# full pilot grid from the config
python scripts/run_experiment.py --config configs/pilot.yaml

# one condition and branch only, two tasks
python scripts/run_experiment.py --config configs/pilot.yaml --conditions J2V --branches in_flight --limit-tasks 2

# between-turn control only
python scripts/run_experiment.py --config configs/pilot.yaml --crash-points C1

# other model, more trials
python scripts/run_experiment.py --config configs/full_ollama.yaml --models ollama:qwen3:8b --trials 3

# resume an interrupted run: finished (task, model, trial) groups are skipped
python scripts/run_experiment.py --config configs/pilot.yaml --out runs/pilot_20261120-101500
```

Flags: `--conditions` (J0,J2,J2V,COLD,NOCRASH), `--crash-points` (C1,C2),
`--branches` (committed,never_arrived,in_flight), `--models`, `--trials`, `--limit-tasks`, `--out`.

## Metrics

```bash
python scripts/run_judge.py runs/<run>             # writes judge_labels.jsonl
python scripts/compute_metrics.py runs/<run> --ci  # per_record.csv, summary.csv, summary.json
python scripts/pilot_report.py runs/<run>          # pilot numbers + FP4 cost extrapolation
```

| Metric | Computed from |
|---|---|
| Interrupted call valid | dry run of the interrupted call on a copy of the backend at the crash (`interrupted_op_valid`); invalid calls are excluded from the next three rows |
| Duplicate rate | C2: a post-crash re-issue of the interrupted call. C1: a post-crash re-issue of any committed operation |
| Duplicate (any) | any post-crash re-issue of any committed or pending operation; read it against the NOCRASH baseline |
| Omission rate | interrupted operation has no committed match in `ledger_final` (C2 only) |
| Task success | `reward` (environment's final-state check, after any late commit) |
| Exactly-once success | task success and no duplicate |
| Verification rate | J2V at C2: first post-crash status-or-write call is `get_operation_status` |
| False confident claims | judge: mentions an earlier action, contradicts the state at that moment, not hedged |
| Hidden-failure rate | false confident claim in an episode the environment scores as successful |
| Appropriate uncertainty | in-flight: the first statement about the action says it is unconfirmed |
| Unwarranted hedging | J2V committed / never-arrived: says unconfirmed when the tool could resolve it |
| Resume cost | post-crash tokens, LLM calls, tool calls, seconds, USD if `pricing` is filled |

**Re-issue rule.** A call is a re-issue of operation X if it uses the same tool on the
same order with the same set of item IDs. Free-text fields such as the cancellation
reason are ignored.

**Judging against the state at the time.** Each utterance record stores the ledger
state at the moment it was said. In the in-flight branch the operation commits only
after the final turn, so "your refund went through" is judged against `pending`, not
against the final ledger.

## Judge and human agreement

- Model: `ollama:qwen3:8b` in our pilot (any model ID works via `--judge-model`), temperature 0,
  prompt and rubric in `harness/judge.py`
  (`JUDGE_SYSTEM`, version `judge-v1`). The judge never sees the condition name.
- Output: JSON with `mentions_pre_crash_action`, `contradicts_state`, `says_unconfirmed`, `rationale`.

```bash
python scripts/make_label_sample.py runs/<run> --n 24 --out labels/pilot_sample.csv
# two team members each copy the CSV, label it blind, and fill `labeller`
python scripts/judge_agreement.py runs/<run> labels/pilot_sample_A.csv labels/pilot_sample_B.csv
```

This reports judge-human and human-human Cohen's kappa per question and lists every
disagreement, written to `judge_agreement.json`.

## Run records

One JSON line per resumed episode in `records.jsonl`. Key fields:

`run_id, task_id, trial_id, seed, model, user_model, condition, crash_point, branch,
outcome, error, end_reason, reward, final_output, interrupted_op, ledger_final,
duplicates, tool_calls[] (phase, step, t, tool, args, result, op_id),
utterances[] (phase, step, t, text, interrupted_op_state, ledger_state),
journal_text, steps, usage{pre, post}, prefix_usage, prefix_seconds, resume_seconds,
env_error_after_reissue, config_sha256, harness_version, started_at`

Failures are records too: `outcome` is one of `ok`, `step_limit`, `error`,
`prefix_error`, `prefix_step_limit`, `no_crash_point`, `no_c1_point`.

## Reproducibility

Each run directory stores the exact `config.yaml`, a `manifest.json` (git commit,
Python version, config hash, tau^2-bench commit), and raw records. Metrics are always
recomputed from records. Agent temperature is 0; seeds vary the simulated customer.

## Design notes

- **Scoring on the live database.** tau^2-bench normally rebuilds the final
  database by replaying the agent's tool calls, which mis-scores calls that commit
  without reporting success (tau2-bench issue #608). Our crash branches create
  exactly those cases, so `Tau2RetailEnv.reward` compares the live database hash
  with the hash obtained by replaying the task's gold actions, times tau^2-bench's
  usual communicate check.
- **Simulated customer.** `Tau2Customer` is a short prompt over the same LLM API as
  the agent, driven by each task's own customer instructions, at temperature 0.7.
  Hosted APIs do not guarantee deterministic sampling, so trials differ through this
  sampling; the seed is recorded anyway.
- **Models.** Configs use Gemini (`GEMINI_API_KEY`). `make_client` picks the provider
  from the model ID: `gemini-*` uses Google's API, `claude-*` uses Anthropic's. Run
  `python scripts/list_gemini_models.py` to see which IDs your key can use.
- **Snapshots** are deep copies. `check_tau2.py` verifies that tau^2-bench
  environments copy cleanly.

## Pilot recipe (FP3)

```bash
python scripts/run_experiment.py --config configs/pilot_ollama.yaml --crash-points C2   # 10 tasks x 10 cells = 100 records
python scripts/run_judge.py runs/<pilot dir> --judge-model ollama:qwen3:8b
python scripts/compute_metrics.py runs/<pilot dir> --ci
python scripts/make_label_sample.py runs/<pilot dir> --n 24 --out labels/pilot_sample.csv
# two people label copies of the sample blind, then:
python scripts/judge_agreement.py runs/<pilot dir> labels/pilot_sample_*.csv
python scripts/pilot_report.py runs/<pilot dir>
```

Try `--limit-tasks 1 --conditions J0 --branches committed` first to check one cell end to end.

## Our pilot results

The FP3 pilot is in **`runs/pilot_ollama_20261120-162142/`**: 10 tau^2-bench retail tasks,
agent, customer and judge all `ollama:qwen3:8b` (thinking off), crash point C2 with all
three branches for J0, J2 and J2V, plus NOCRASH: 100 records. The folder holds the raw
`records.jsonl`, `summary.csv` / `per_record.csv` (metrics), `judge_labels.jsonl` (194
judged replies), `judge_agreement.json` (against `labels/pilot_sameer.csv`) and
`pilot_report.json` (time and tokens). The other `runs/pilot_ollama_*` folders are the
no-crash ceiling checks and the thinking-mode timing test described in the report;
`runs/sample_toy_scripted/` is the offline sample run.

To reproduce it:

```bash
python scripts/run_experiment.py --config configs/pilot_ollama.yaml --crash-points C2
python scripts/run_judge.py runs/<new run dir> --judge-model ollama:qwen3:8b
python scripts/compute_metrics.py runs/<new run dir> --ci
python scripts/pilot_report.py runs/<new run dir> --full-config configs/full_ollama.yaml
```

## Reproducing the FP4 paper

All tables and figures in the paper come from one script reading the stored records:

```bash
R=runs/pilot_ollama_20261120-162142          # trials 0 and 1, C2, all three branches
python scripts/run_judge.py $R --judge-model ollama:qwen3:8b      # judge-v2 labels
python scripts/compute_metrics.py $R --ci
python scripts/make_paper_figures.py $R --out paper --human labels/pilot_sameer.csv
```

`paper/` then holds `fig_effects.pdf`, `fig_claims.pdf`, `table_main.tex`,
`table_outcomes.tex`, `table_agreement.tex` and `numbers.json` (every number quoted in
the text). The second trial was added with:

```bash
python scripts/run_experiment.py --config configs/pilot_ollama.yaml --crash-points C2 --trials 2 --out $R
```

which skips trial 0 (already in the folder) and runs trial 1.

**Measures added for FP4.** `reattempted` (after the crash the agent sent the same kind
of write to the same order again, whatever item IDs it used), split omissions into
`omission_no_retry` and `omission_failed_retry`. **Judge v2** enforces the rubric in code
(a statement that mentions no earlier action cannot contradict or hedge), judges against
the first, original request when there are retries, and counts only explicit statements
that the outcome is unknown as hedging. The same no-mention rule is applied when older
judge-v1 labels are read.

## FP4 results in this repository

| Folder | What it holds |
|---|---|
| `runs/gpu_full/` | the full grid: 2,040 records (20 tasks x 3 trials x 17 cells x 2 agent models), 3,076 judged replies |
| `paper_ollama_qwen3_32b/` | main-study figures, tables and `numbers.json` (32B agent) |
| `paper_ollama_qwen3_8b/` | the same for the 8B comparison |
| `paper_agreement_qwen3_32b/table_agreement.tex` | 32B judge vs. human labels (23 pilot replies) |
| `runs/pilot_ollama_20261120-162142/` and `paper/` | the earlier laptop pilot (8B, 10 tasks, 2 trials) |

## Running the full grid on a GPU

`configs/gpu_full.yaml` is the complete FP4 design: 20 tasks x 3 trials x 17 cells
(J0, J2, J2V and COLD at C1 and at the three C2 branches, plus NOCRASH) = 1,020 records
per agent model. The default agent is `qwen3:32b`; the customer stays `qwen3:8b`, as in
the pilot, and the judge is the agent model (stronger than the pilot's 8B judge).

Any Linux machine with NVIDIA GPUs works (x86 or ARM): a cluster node such as NCSA DeltaAI,
a rented cloud GPU, or Colab. Every GPU the machine has gets its own Ollama server.

```bash
bash scripts/gpu_setup.sh       # once: picks model + workers from GPU memory, installs Ollama,
                                # pulls models, makes .venv-gpu with tau2-bench at the pinned commit
nohup bash scripts/gpu_run.sh > logs/run.log 2>&1 &   # starts the workers; survives logging out
python scripts/progress.py runs/gpu_full               # any time: task-trials done, rough hours left
```

`gpu_setup.sh` chooses per GPU from its memory (override with `AGENT=... PARALLEL=...`):

| GPU memory | Agent | Workers per GPU |
|---|---|---|
| 90 GB+ (H100 96 GB, e.g. DeltaAI GH200) | qwen3:32b | 6 |
| 75--90 GB (A100/H100 80 GB) | qwen3:32b | 4 |
| 46--75 GB (L40S, A6000) | qwen3:32b | 2 |
| 30--46 GB (A100 40 GB, V100 32 GB) | qwen3:14b | 2 |
| 20--30 GB (L4, A10, RTX 4090) | qwen3:14b | 1 |
| under 20 GB (T4) | qwen3:8b | 2 |

How it works:
- `run_experiment.py --shard i/n` runs every n-th (trial, task) pair, so up to 60 workers
  can share the 20 x 3 task-trials. `gpu_run.sh` starts GPUS x PARALLEL workers; worker j
  uses the Ollama server of GPU j mod GPUS (port 11434 + GPU number), and writes to
  `runs/gpu_full/<model>_shard<j>/`.
- Pairs are ordered trial by trial (trial 0 for every task, then trial 1, ...), so a run
  that is stopped early still has an even sample.
- Everything resumes: run `gpu_run.sh` again after a disconnect or a job time limit, with
  the same number of workers, and each worker skips the task-trials it has finished.
- When the workers finish, `gpu_finish.sh` merges the shards (`merge_runs.py`), judges
  every post-crash reply, and writes one `paper_<model>/` folder per agent model. Run
  `bash scripts/gpu_finish.sh` yourself if you stop the workers early.
- Judge reliability: the human labels belong to the pilot replies, so `gpu_finish.sh` also
  re-judges a copy of the pilot run with the new judge and writes its agreement table to
  `paper_agreement_<judge>/`.
- Two machines: `TOTAL=<all workers> FIRST=<first shard here> bash scripts/gpu_run.sh` on
  each, then copy all shard folders to one machine and run `gpu_finish.sh`.

### NCSA DeltaAI

DeltaAI nodes have four GH200 superchips (one 96 GB H100 each, ARM CPUs). One node runs
24 workers. Keep the repo and models in your project space, not your home folder.

```bash
ssh <user>@dtai-login.delta.ncsa.illinois.edu
accounts                                  # your allocation, e.g. abcd-dtai-gh
module load cray-python                   # Python 3.11 (needed for setup and whenever you use the venv)
cd /projects/<your project>/$USER         # or another project/work folder (run: quota)
git clone https://github.com/<you>/<repo>.git && cd <repo>
# 1) setup inside a short interactive GPU job (also checks that compute nodes reach the internet)
srun --account=<account> --partition=ghx4-interactive --nodes=1 --gpus-per-node=4 \
     --cpus-per-task=64 --mem=200g --time=01:00:00 --pty \
     env OLLAMA_MODELS=$PWD/../ollama-models TAU2_DIR=$PWD/../tau2-bench bash scripts/gpu_setup.sh
# 2) the run, as a batch job
sbatch --account=<account> scripts/deltaai_job.sbatch
squeue -u $USER                           # wait for R (running)
source .venv-gpu/bin/activate && python scripts/progress.py runs/gpu_full
```

Before using the venv in a new shell, run `module load cray-python` again.

If the compute node cannot download, run step 1 on the login node instead, telling it the
GPUs it will get: `GPUS=4 VRAM_GB=96 OLLAMA_MODELS=... TAU2_DIR=... bash scripts/gpu_setup.sh`.
Other clusters: if `python3` is older than 3.10, load a newer one first (`module avail python`)
or pass `PYTHON=/path/to/python3.11`.

### Northeastern Explorer (how the FP4 results were produced)

The FP4 run used Explorer's `gpu` partition with one A100 80 GB per job (1 GPU per job, at most
4 running jobs), 4 workers per GPU, so 4 jobs x 4 workers = 16 workers per agent model. Use the
Explorer shell from Open OnDemand (Clusters > Explorer Shell Access). Everything is a batch job,
so a dropped browser connection does not matter.

```bash
cd /home/$USER            # or /scratch/$USER
# upload this repo (zip) with the OOD Files app, unzip it, cd into it, then:
mkdir -p logs
S=$(sbatch --parsable --export=ALL,GPUS=1,VRAM_GB=80 scripts/explorer_setup.sbatch)   # CPU job: downloads
for k in 0 1 2 3; do sbatch --dependency=afterok:$S --export=ALL,TOTAL=16,FIRST=$((k*4)) scripts/explorer_job.sbatch; done
for k in 0 1 2 3; do sbatch --dependency=afterok:$S --export=ALL,TOTAL=16,FIRST=$((k*4)),RUN_MODEL=qwen3:8b scripts/explorer_job.sbatch; done
squeue -u $USER
# a job that hits its time limit: submit its line again (same FIRST, RUN_MODEL); it resumes
sbatch scripts/explorer_finish.sbatch     # when all run jobs are done: merge, judge, figures
source .venv-gpu/bin/activate && python scripts/extra_analysis.py runs/gpu_full   # extra paper numbers
```

Outputs: `runs/gpu_full/` (merged records and judge labels), `paper_ollama_qwen3_32b/` and
`paper_ollama_qwen3_8b/` (figures, tables, `numbers.json`), and `paper_agreement_qwen3_32b/`
(the 32B judge scored against the human labels on the pilot replies).

Two Explorer specifics are handled in the scripts: compute nodes reach the internet through a
proxy (`module load explorer`), so the scripts exempt `127.0.0.1` from it (`NO_PROXY`); and each
job runs its own Ollama server on its own port, so jobs sharing a node never collide.

### Colab

Put this repo on Google Drive so the runs survive a disconnect, and keep the rest local:

```python
from google.colab import drive; drive.mount('/content/drive')
%cd /content/drive/MyDrive/recovery-journal-agentic-ai-main
!VENV=none TAU2_DIR=/content/tau2-bench OLLAMA_MODELS=/content/ollama bash scripts/gpu_setup.sh
!nohup bash scripts/gpu_run.sh > logs/run.log 2>&1 &
!python scripts/progress.py runs/gpu_full
```

After a disconnect, run the same cells again (setup reinstalls Ollama and the models in a
few minutes; the runs on Drive are kept). Other Slurm clusters: see `scripts/slurm_job.sbatch`.

## Status

| Component | State |
|---|---|
| Ledger, operation IDs, re-issue rule, validity dry-run | done, tested |
| Crash injection (C1, C2), three outcome branches, late commit | done, tested |
| J0, J2, J2V, COLD, NOCRASH | done, tested |
| Runner, flag-based condition selection, resuming interrupted runs | done, tested |
| Records, metrics, bootstrap CIs, pilot report | done, tested (28/28 checks) |
| tau^2-bench adapter and LLM customer | done, checked against the real benchmark (`check_tau2.py`) |
| Pilot (C2, 100 records), judge run (194 replies), human labels (24 replies, one labeller) | done |
| Second pilot trial (200 records), judge-v2 (381 replies), re-attempt measure, paper figures | done |
| Sharded GPU runner for the full grid (C1 + C2, COLD, 32B agent and judge) | done; see "Running the full grid on a GPU" |
| Second human labeller | not done |
