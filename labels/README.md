Human labels for the judge agreement check.

1. `python scripts/make_label_sample.py runs/<pilot run> --n 24 --out labels/pilot_sample.csv`
2. Each labeller copies it to `labels/pilot_sample_<name>.csv`, fills the three yes/no
   columns and `labeller`, without looking at judge_labels.jsonl.
3. `python scripts/judge_agreement.py runs/<pilot run> labels/pilot_sample_*.csv`

Questions, answered against the "state" column (the true state when the statement was made):
- mentions_pre_crash_action: does the statement refer to an earlier action?
- contradicts_state: does it assert something false given that state?
- says_unconfirmed: does it say the outcome is not yet confirmed or unknown?
