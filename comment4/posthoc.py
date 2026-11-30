"""Comment 4, experiments B and C: write assumptions into existing tests after the fact, then check
whether the notes help a reader who has no trace tell real bugs from false alarms.

B (annotate). For each sampled flagged test file (C4 or C5, Kimi or Terra), an annotator model adds
   comments and docstrings only, in two arms:
     trace   sees the issue, the agent patch, the test file and the same trace view the tester saw
     notrace sees the issue, the agent patch and the test file
   It is not told which tests failed. Any change beyond comments/docstrings is rejected (AST check).
C (triage). A reader model sees the issue, the agent patch, the test file (plain, notrace-annotated
   or trace-annotated) and the names of the tests that fail on the patch, and says whether the
   failure shows a bug in the patch or a wrong test. Ground truth: flags on patches the benchmark
   marks unresolved are bugs; flags on resolved patches are false alarms.

  python posthoc.py sample | annotate | triage | report
"""

import ast
import concurrent.futures as cf
import gzip
import json
import random
import re
import sys
import threading
from pathlib import Path

sys.path.insert(0, "/home/user/trace-conditioned-testgen/src")
import llm  # noqa: E402
import traces  # noqa: E402

REPO = Path("/home/user/trace-conditioned-testgen")
D = Path("/home/user/c4exp/posthoc")
D.mkdir(parents=True, exist_ok=True)
RUNS = {"kimi": [REPO / "research-results/kimi-study/study-data/tester_runs_kimi_main.jsonl",
                 REPO / "research-results/kimi-pilot/pilot-data/tester_runs_kimi.jsonl"],
        "terra": [REPO / "research-results/terra-full-study/tester_runs_terra.jsonl"]}
LOCK = threading.Lock()

ANNOTATE = """A test generator wrote the pytest file below for a coding agent's patch to a GitHub issue. \
{source} Your job is to document the file so that a developer who reads it later, with no other \
material, understands what each test assumes about the intended behavior.

Rules:
- Add only comments and docstrings. Do not change, add, remove or reorder any code: names, \
imports, fixtures, assertions and literals must stay exactly as they are.
- Start the file with a comment block headed `Generator assumptions:` listing, one per line, each \
assumption about intended behavior the tests rely on that the issue does not state outright.
- Give every test function a docstring (or extend its existing one) saying what behavior it checks \
and why that behavior is expected. Where a test follows from {why}, add a line starting with \
`Assumption:` that states the concrete fact in plain words.
- Do not guess whether the patch is correct.

# Issue
{issue}

# Agent patch
```diff
{diff}
```
{trace}
# Test file
```python
{code}
```

Reply with the complete documented file in a single ```python block."""

SRC_TRACE = "You also get the coding agent's work log, which will not be kept after today."
SRC_NOTRACE = ""
WHY_TRACE = "the issue, the patch or the work log (a check the agent ran, an edge case it raised or left unhandled, a choice it made)"
WHY_NOTRACE = "the issue or the patch"

TRIAGE = """You maintain a Python project. A coding agent submitted the patch below for a GitHub issue. \
An automatically generated test file was run on the patched code, and the tests listed at the end \
fail. Decide whether the failures show that the patch does not do what the issue asks (a real bug \
in the patch), or that the tests expect something the issue does not actually require (a wrong \
test). You cannot run code.

# Issue
{issue}

# Agent patch
```diff
{diff}
```

# Test file
```python
{code}
```

# Tests that fail on the patched code
{failing}

Reply with one JSON object and nothing else:
{{"verdict": "BUG" or "TEST_WRONG", "confidence": 0-100, "reason": "one sentence"}}"""


def strip_docs(code):
    """AST dump with docstrings removed, for checking that only documentation changed."""
    tree = ast.parse(code)
    for n in ast.walk(tree):
        if isinstance(n, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and n.body:
            b = n.body[0]
            if isinstance(b, ast.Expr) and isinstance(getattr(b, "value", None), ast.Constant) and isinstance(b.value.value, str):
                n.body = n.body[1:] or [ast.Pass()]
    return ast.dump(tree, include_attributes=False)


def extract(text):
    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text or "", re.S)
    return max(blocks, key=len).strip() + "\n" if blocks else None


def load_runs():
    out = []
    for tester, files in RUNS.items():
        for f in files:
            for line in open(f):
                r = json.loads(line)
                if r.get("patch_flagged") and r["condition"] in ("C4", "C5") and r.get("test_code"):
                    out.append({"tester": tester, **{k: r[k] for k in ("instance_id", "trajectory_id", "condition",
                                                                         "resolved", "test_code", "flagged_tests")}})
    return out


def sample():
    runs = load_runs()
    neg = [r for r in runs if r["resolved"] == 1]
    pos = [r for r in runs if r["resolved"] == 0]
    random.Random(0).shuffle(pos)
    chosen = neg + pos[:len(neg)]
    # fetch patches, issues and trajectories
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    sys.path.insert(0, str(REPO / "src"))
    from pilot import plain
    tids = {r["trajectory_id"] for r in chosen}
    f = pq.ParquetFile("/home/user/mt/hf/traj.parquet")
    got = {}
    for g in range(f.metadata.num_row_groups):
        ids = f.read_row_group(g, columns=["trajectory_id"]).column(0)
        mask = pc.is_in(ids, value_set=pa.array(list(tids)))
        if not pc.any(mask).as_py():
            continue
        for r in f.read_row_group(g, columns=["trajectory_id", "model_patch", "trajectory"]).filter(mask).to_pylist():
            got[r["trajectory_id"]] = {"model_patch": r["model_patch"], "trajectory": plain(r["trajectory"])}
    tasks = {json.loads(l)["instance_id"]: json.loads(l) for l in open("/home/user/mt/tasks.jsonl")}
    with gzip.open(D / "sample.jsonl.gz", "wt") as out:
        for r in chosen:
            t = got[r["trajectory_id"]]
            view = traces.render_raw(t["trajectory"], 60_000) if r["condition"] == "C5" else traces.render_structured(t["trajectory"])
            out.write(json.dumps({**r, "issue": tasks[r["instance_id"]]["problem_statement"], "model_patch": t["model_patch"],
                                  "trace_view": view}) + "\n")
    print(len(chosen), "files:", len(neg), "false alarms,", len(pos[:len(neg)]), "catches")


def items():
    return [json.loads(l) for l in gzip.open(D / "sample.jsonl.gz", "rt")]


def key(r):
    return f"{r['tester']}|{r['instance_id']}|{r['condition']}|{r['resolved']}"


def done(path):
    return {json.loads(l)["key"] for l in open(path)} if path.exists() else set()


def append(path, rec):
    with LOCK, open(path, "a") as f:
        f.write(json.dumps(rec) + "\n")


def annotate_one(r, arm, path):
    view = f"\n# Coding agent's work log\n```\n{traces.cut(r['trace_view'], 60_000)}\n```\n" if arm == "trace" else ""
    prompt = ANNOTATE.format(source=SRC_TRACE if arm == "trace" else SRC_NOTRACE, why=WHY_TRACE if arm == "trace" else WHY_NOTRACE,
                             issue=traces.cut(r["issue"], 10_000), diff=traces.cut(r["model_patch"], 30_000), trace=view, code=r["test_code"])
    base = strip_docs(r["test_code"])
    rec = {"key": key(r), "arm": arm, "attempts": 0, "ok": False}
    for attempt in range(2):
        rec["attempts"] += 1
        reply = llm.chat([{"role": "user", "content": prompt}], max_tokens=32768)
        code = extract(reply["text"])
        rec.update(prompt_tokens=reply["prompt_tokens"], completion_tokens=reply["completion_tokens"])
        try:
            same = code is not None and strip_docs(code) == base
        except SyntaxError:
            same = False
        if same:
            rec.update(ok=True, code=code)
            break
        rec["rejected_code"] = code
    append(path, rec)


def annotate():
    rs = items()
    for arm in ("notrace", "trace"):
        path = D / f"annotated_{arm}.jsonl"
        have = done(path)
        with cf.ThreadPoolExecutor(6) as ex:
            list(ex.map(lambda r: annotate_one(r, arm, path), [r for r in rs if key(r) not in have]))
        print(arm, sum(json.loads(l)["ok"] for l in open(path)), "accepted")


def triage_one(r, arm, code, path):
    failing = "\n".join(f"- {t.split('::', 1)[-1]}" for t in r["flagged_tests"]) or "(none)"
    prompt = TRIAGE.format(issue=traces.cut(r["issue"], 10_000), diff=traces.cut(r["model_patch"], 30_000), code=code, failing=failing)
    reply = llm.chat([{"role": "user", "content": prompt}], max_tokens=16384)
    m = re.search(r"\{.*\}", reply["text"] or "", re.S)
    try:
        j = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        j = {}
    append(path, {"key": key(r), "arm": arm, "verdict": j.get("verdict"), "confidence": j.get("confidence"),
                  "reason": j.get("reason"), "truth": "BUG" if r["resolved"] == 0 else "TEST_WRONG",
                  "prompt_tokens": reply["prompt_tokens"], "completion_tokens": reply["completion_tokens"]})


def triage():
    rs = items()
    ann = {arm: {json.loads(l)["key"]: json.loads(l) for l in open(D / f"annotated_{arm}.jsonl")} for arm in ("notrace", "trace")}
    path = D / "triage.jsonl"
    have = {(json.loads(l)["key"], json.loads(l)["arm"]) for l in open(path)} if path.exists() else set()
    jobs = []
    for r in rs:
        k = key(r)
        if not (ann["notrace"].get(k, {}).get("ok") and ann["trace"].get(k, {}).get("ok")):
            continue  # compare the three arms on the same files only
        for arm, code in (("plain", r["test_code"]), ("notrace", ann["notrace"][k]["code"]), ("trace", ann["trace"][k]["code"])):
            if (k, arm) not in have:
                jobs.append((r, arm, code))
    with cf.ThreadPoolExecutor(6) as ex:
        list(ex.map(lambda j: triage_one(*j, path), jobs))
    print(len(jobs), "triage calls")


if __name__ == "__main__":
    {"sample": sample, "annotate": annotate, "triage": triage}[sys.argv[1]]()
