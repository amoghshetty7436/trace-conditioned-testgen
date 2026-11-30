# Mutation analysis (RQ3)

Diff-based mutation testing of every generated test file (Kimi and Terra, C1–C5 and X, both patches), plus the
hidden human tests, on the lines the gold patch adds. Code is in `mutation/`.

- `task-results/<instance_id>.json`: one file per task (148). Mutants (operator, line, before/after), the stable-pass
  tests per test file, the failing tests per mutant for the generated files (`phase_gen`) and the hidden tests
  (`phase_hidden`), the revert pseudo-mutant, and fidelity against the recorded grading statuses.
- `analysis/`: `file_scores.csv` (one row per test file), `mutants.csv`, `tasks.csv`, `summary.json`
  (condition means, paired Wilcoxon tests with bootstrap CIs, operators, score-vs-catch, comment-4 files).

Totals: 1,908 mutants on 143 tasks (5 tasks have no mutable added line), 1,533 killable, fidelity 98.0%,
revert check 142/142. Human tests score 90.0%.

Reproduce: `python mutation/mutrun.py --parallel 3 --max-mutants 80` (needs Docker and the SWE-rebench images;
about 10 hours on 4 cores), then `python mutation/analyze.py <results dir> <analysis dir>`. Paths at the top of
`mutrun.py` point to the local task and tester-run files.
