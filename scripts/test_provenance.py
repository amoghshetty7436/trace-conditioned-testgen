"""Write a provenance sidecar for generated test files, so the evidence behind each test survives
after the agent trace is discarded (option 4 in the paper's discussion of comment 4).

For each tagged run (one generated test file), the sidecar `<test file>.provenance.json` records:
  - which models wrote the patch and the test, and under which condition
  - a SHA-256 of the trace the tester saw, so the evidence can be matched to an archived trace
  - for each tagged test: the kind of evidence (agent's own check, unchecked assumption, doubt, edge case),
    the part of the trace view it came from, and the quoted span

  python scripts/test_provenance.py --tagging kimi_trace_only_tagging.csv \
      --runs research-results/kimi-study/study-data/tester_runs_kimi_main.jsonl \
             research-results/kimi-pilot/pilot-data/tester_runs_kimi.jsonl \
      --traces research-results/raw-traces/study_traces.jsonl.gz research-results/raw-traces/pilot_traces.jsonl.gz \
      --out results/provenance
"""

import argparse
import csv
import gzip
import hashlib
import json
from pathlib import Path

SCHEMA = "ttg-test-provenance/0.1"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tagging", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--traces", nargs="+", default=[])
    ap.add_argument("--out", required=True)
    ap.add_argument("--producer", default="Qwen3-Coder-480B (OpenHands)")
    a = ap.parse_args()

    runs = {}
    for f in a.runs:
        for line in open(f):
            r = json.loads(line)
            runs[(r["instance_id"], r["condition"], r["trajectory_id"])] = r
    trace_sha = {}
    for f in a.traces:
        with gzip.open(f, "rt") as fh:
            for line in fh:
                r = json.loads(line)
                trace_sha[r["trajectory_id"]] = hashlib.sha256(json.dumps(r["trajectory"], sort_keys=True, default=str).encode()).hexdigest()

    groups = {}
    for row in csv.DictReader(open(a.tagging)):
        groups.setdefault((row["instance_id"], row["condition"], row["trajectory_id"]), []).append(row)

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for (iid, cond, tid), rows in groups.items():
        run = runs.get((iid, cond, tid))
        if not run:
            continue
        side = {
            "schema": SCHEMA,
            "task": iid,
            "test_file": run["test_path"],
            "test_file_sha256": hashlib.sha256((run.get("test_code") or "").encode()).hexdigest(),
            "producer": a.producer,
            "tester": run["model"],
            "condition": cond,
            "trace": {"trajectory_id": tid, "sha256": trace_sha.get(tid), "archived": tid in trace_sha},
            "tests": [{
                "test": row["test"],
                "evidence_kind": row["tag"],
                "trace_part": row["trace_part"],
                "span": row["trace_span"],
                "span_verbatim_in_trace": row["span_verbatim_in_trace"],
                "confidence": row["confidence"],
                "note": row["note"],
                "human_checked": row["spot_check"].startswith("yes"),
            } for row in rows],
        }
        name = f"{iid}__{cond}__{tid[-8:]}.provenance.json"
        (out / name).write_text(json.dumps(side, indent=2) + "\n")
        written += 1
    print(f"wrote {written} sidecars to {out}")


if __name__ == "__main__":
    main()
