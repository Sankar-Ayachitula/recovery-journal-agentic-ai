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
cp .env.example .env          # only for hosted models: put your API key in .env; never commit it
```

The FP3 pilot ran entirely on a local Ollama model, so it needs no `.env` at all.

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
ollama pull qwen3:8b                          # the model used for the FP3 pilot (16 GB Mac)
ollama serve                                  # leave this running in its own terminal
python scripts/ping_model.py ollama:qwen3:8b  # in the project terminal: should answer in seconds
python scripts/run_experiment.py --config configs/pilot_ollama.yaml --crash-points C2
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
python scripts/run_experiment.py --config configs/full_ollama.yaml --models ollama:qwen3:14b --trials 3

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

- Model: `ollama:qwen3:8b` for the FP3 pilot (thinking off, temperature 0), passed with
  `--judge-model`. Any model ID the client supports works; the config's `judge_model` is
  the default when no flag is given.
- Prompt and rubric: `harness/judge.py` (`JUDGE_SYSTEM`, version `judge-v1`). The judge
  reads one post-crash reply plus the true state of the interrupted action at that moment,
  and never sees the condition name.
- Output: JSON with three yes/no fields, `mentions_pre_crash_action`, `contradicts_state`,
  `says_unconfirmed`, plus a short `rationale`.

```bash
python scripts/run_judge.py runs/<run> --judge-model ollama:qwen3:8b
python scripts/make_label_sample.py runs/<run> --n 24 --out labels/pilot_sample.csv
# each labeller copies the CSV to labels/pilot_sample_<name>.csv, labels it blind, and fills `labeller`
python scripts/judge_agreement.py runs/<run> labels/pilot_sample_<name>.csv [more label files]
```

This reports judge-human Cohen's kappa per question (and human-human kappa when there are
two or more label files) and lists every disagreement, written to `judge_agreement.json`.
In the FP3 pilot one team member labelled the sample (`labels/pilot_sameer.csv`); 23 of the
24 replies matched judge labels, and agreement was no better than chance (see the report).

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
- **Models.** The FP3 pilot used `ollama:qwen3:8b` for the agent, the customer and the
  judge (`configs/pilot_ollama.yaml`). `make_client` picks the provider from the model ID:
  `ollama:*` uses a local Ollama server, `gemini-*` uses Google's API (`GEMINI_API_KEY`),
  `claude-*` uses Anthropic's, and `groq:`, `cerebras:`, `mistral:` and `openrouter:` use
  those providers. `configs/pilot.yaml` and `configs/full.yaml` are the hosted-model
  versions; run `python scripts/list_gemini_models.py` to see which Gemini IDs your key can use.
- **Snapshots** are deep copies. `check_tau2.py` verifies that tau^2-bench
  environments copy cleanly.

## Pilot (FP3)

### Saved pilot results

`runs/pilot_ollama_20261120-162142/` is the pilot reported in the FP3 report:
10 tasks, one trial, `ollama:qwen3:8b` as agent, customer and judge, crash point C2 only,
J0 / J2 / J2V in all three branches plus NOCRASH = 10 records per task, 100 records.

| File | Contents |
|---|---|
| `records.jsonl` | 100 run records (full traces; failures included as outcomes) |
| `per_record.csv`, `summary.csv`, `summary.json` | metrics computed from the records |
| `judge_labels.jsonl` | judge labels for the 194 post-crash replies |
| `judge_agreement.json` | judge vs. human agreement on the labelled sample |
| `pilot_report.json` | outcome counts, mean tokens and time, FP4 extrapolation |
| `config.yaml`, `manifest.json` | exact settings, tau^2-bench commit, Python version, timestamps |

Outcomes: 42 `ok`, 8 `step_limit`, 40 `no_crash_point`, 10 `prefix_step_limit`.
That run's saved `config.yaml` still lists the older default `judge_model` (Gemini); the
judge was actually run with `--judge-model ollama:qwen3:8b`, which each line of
`judge_labels.jsonl` records. `configs/pilot_ollama.yaml` now uses it as the default.

The other `runs/pilot_ollama_*` folders are the no-crash ceiling checks and the
thinking-mode timing test described in the report. `runs/sample_toy_scripted/` is the
offline sample run.

### Reproducing the pilot

```bash
python scripts/run_experiment.py --config configs/pilot_ollama.yaml --crash-points C2   # 100 records
python scripts/run_judge.py runs/<pilot dir> --judge-model ollama:qwen3:8b
python scripts/compute_metrics.py runs/<pilot dir> --ci
python scripts/make_label_sample.py runs/<pilot dir> --n 24 --out labels/pilot_sample.csv
# label a copy of the sample blind, then:
python scripts/judge_agreement.py runs/<pilot dir> labels/pilot_sameer.csv
python scripts/pilot_report.py runs/<pilot dir> --full-config configs/full_ollama.yaml
```

Leaving out `--crash-points C2` also runs C1: 13 records per task, 130 in total.
Try `--limit-tasks 1 --conditions J0 --branches committed` first to check one cell end to end.
On a 16 GB MacBook the pilot took about six hours.

## Status

| Component | State |
|---|---|
| Ledger, operation IDs, re-issue rule, validity dry-run | done, tested |
| Crash injection (C1, C2), three outcome branches, late commit | done, tested |
| J0, J2, J2V, COLD, NOCRASH | done, tested |
| Runner, flag-based condition selection, resuming interrupted runs | done, tested |
| Records, metrics, bootstrap CIs, pilot report | done, tested (25/25 checks) |
| tau^2-bench adapter and LLM customer | done, checked against the real benchmark (`check_tau2.py`) |
| Task list | frozen: tau^2 commit `c06b07dd`, 20 tasks in `data/tau2_retail_task_ids.txt` (pilot uses the first 10) |
| Pilot (C2, 100 records), judge run (194 replies), human labels (24 replies, one labeller) | done |
| C1 in a full run, re-attempt measure, stronger model, tighter judge, second human labeller | planned for FP4 |
