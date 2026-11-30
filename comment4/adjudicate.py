"""Re-label the flags on 'correct' patches: does the issue require what the failing tests check?"""
import concurrent.futures as cf, gzip, json, re, sys, threading
sys.path.insert(0, "/home/user/trace-conditioned-testgen/src")
import llm, traces
from pathlib import Path
D = Path("/home/user/c4exp/posthoc")
tasks = {json.loads(l)["instance_id"]: json.loads(l) for l in open("/home/user/mt/tasks.jsonl")}
PROMPT = """You are adjudicating a disputed test failure. A coding agent wrote a patch for the GitHub issue below. \
The project's own hidden tests accept the patch. A generated test file fails on the agent's patch but passes on \
the maintainers' merged fix. Decide whether the failing tests check behavior that the issue actually requires \
(so the agent's patch is really incomplete or wrong, and the hidden tests simply miss it), or behavior that the \
issue does not require (an incidental detail of the maintainers' fix, or a wrong expectation).

# Issue
{issue}

# Agent patch
```diff
{agent}
```

# Maintainers' merged fix
```diff
{gold}
```

# Generated test file
```python
{code}
```

# Tests that fail on the agent patch and pass on the maintainers' fix
{failing}

Reply with one JSON object and nothing else:
{{"label": "REAL_BUG" or "NOT_REQUIRED" or "UNCLEAR", "reason": "one or two sentences"}}"""
rs = [json.loads(l) for l in gzip.open(D / "sample.jsonl.gz", "rt") if json.loads(l)["resolved"] == 1]
out = D / "adjudication.jsonl"; lock = threading.Lock()
def one(r):
    k = f"{r['tester']}|{r['instance_id']}|{r['condition']}|{r['resolved']}"
    p = PROMPT.format(issue=traces.cut(r["issue"], 10000), agent=traces.cut(r["model_patch"], 20000), gold=traces.cut(tasks[r["instance_id"]]["patch"], 20000),
                      code=r["test_code"], failing="\n".join("- " + t.split("::", 1)[-1] for t in r["flagged_tests"]))
    rep = llm.chat([{"role": "user", "content": p}], max_tokens=16384)
    m = re.search(r"\{.*\}", rep["text"] or "", re.S)
    try: j = json.loads(m.group(0))
    except Exception: j = {}
    with lock, open(out, "a") as f: f.write(json.dumps({"key": k, **j}) + "\n")
with cf.ThreadPoolExecutor(6) as ex: list(ex.map(one, rs))
