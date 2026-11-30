# Keeping trace knowledge in the test (RQ5, professor's comment 4)

Code is in `comment4/`, the C5D condition in `src/tester.py`, the sidecar converter in `scripts/test_provenance.py`.

- `data/`: Terra C5 rerun and C5D on 40 random tasks (seed 0, `selected_tasks.json`), both patches: 160 graded runs
  (`tester_runs.jsonl`, `tester_results.csv`). The endpoint in `tester_config.json` is redacted.
- `posthoc/`: the 102-file sample (all 51 C4/C5 flags on correct patches plus 51 random catches), post-hoc
  annotations without and with the trace (AST-checked to add documentation only), reader triage of the three
  versions, and the LLM adjudication of the correct-patch flags.
- `provenance/`: 29 `.provenance.json` sidecars for the hand-tagged Kimi trace-only runs.
- `report.json`: all numbers used in the paper's RQ5 section.
