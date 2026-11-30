"""Summaries for comment 4: C5D vs C5 rerun vs original C5, documentation rates, triage accuracy."""
import ast
import gzip
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from scipy.stats import binomtest

REPO = Path("/home/user/trace-conditioned-testgen")
D = Path("/home/user/c4exp")
out = {}


def doc_stats(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    fns = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")]
    docs = [ast.get_docstring(n) or "" for n in fns]
    return {"tests": len(fns), "with_doc": sum(bool(d) for d in docs),
            "assumption_lines": sum(len(re.findall(r"^\s*Assumption:", d, re.M)) for d in docs),
            "tests_with_assumption": sum(bool(re.search(r"^\s*Assumption:", d, re.M)) for d in docs),
            "header": "Generator assumptions" in code,
            "header_items": len(re.findall(r"^#\s*-\s", code.split("import")[0], re.M)) if "Generator assumptions" in code else 0,
            "mentions_agent": bool(re.search(r"\bagent\b|work log|\btrace\b", "\n".join(docs) + "\n".join(re.findall(r"#.*", code)), re.I))}


# --- A: generation-time documentation ---
new = [json.loads(l) for l in open(D / "data/tester_runs.jsonl")]
orig = {(r["instance_id"], r["resolved"]): r for r in map(json.loads, open(REPO / "research-results/terra-full-study/tester_runs_terra.jsonl")) if r["condition"] == "C5"}
arms = defaultdict(dict)
for r in new:
    arms[r["condition"]][(r["instance_id"], r["resolved"])] = r
keys = sorted(set(arms["C5"]) & set(arms["C5D"]))
arms["C5orig"] = {k: orig[k] for k in keys}
A = {"pairs": len(keys), "tasks": len({k[0] for k in keys})}
for arm in ("C5orig", "C5", "C5D"):
    rs = [arms[arm][k] for k in keys]
    w = [r for r in rs if r["resolved"] == 0]
    c = [r for r in rs if r["resolved"] == 1]
    ds = [doc_stats(r["test_code"]) for r in rs if r.get("test_code")]
    ds = [d for d in ds if d]
    nt = sum(d["tests"] for d in ds)
    A[arm] = {"caught": sum(bool(r.get("patch_flagged")) for r in w), "n_wrong": len(w),
              "false_alarms": sum(bool(r.get("patch_flagged")) for r in c), "n_correct": len(c),
              "locked_in_runs": sum((r.get("locked_in") or 0) > 0 for r in w),
              "tests_per_file": round(nt / max(len(ds), 1), 2),
              "broken_per_file": round(sum(r.get("broken") or 0 for r in rs) / len(rs), 2),
              "docstring_pct": round(100 * sum(d["with_doc"] for d in ds) / max(nt, 1), 1),
              "assumption_test_pct": round(100 * sum(d["tests_with_assumption"] for d in ds) / max(nt, 1), 1),
              "header_pct": round(100 * sum(d["header"] for d in ds) / max(len(ds), 1), 1),
              "header_items_mean": round(sum(d["header_items"] for d in ds) / max(len(ds), 1), 2),
              "mentions_agent_pct": round(100 * sum(d["mentions_agent"] for d in ds) / max(len(ds), 1), 1),
              "prompt_tokens": round(sum(r.get("prompt_tokens") or 0 for r in rs) / len(rs)),
              "completion_tokens": round(sum(r.get("completion_tokens") or 0 for r in rs) / len(rs)),
              "coverage": round(sum(r.get("coverage") or 0 for r in rs) / len(rs), 3)}


def mc(a, b, res):
    ab = sum(bool(arms[a][k].get("patch_flagged")) and not arms[b][k].get("patch_flagged") for k in keys if k[1] == res)
    ba = sum(bool(arms[b][k].get("patch_flagged")) and not arms[a][k].get("patch_flagged") for k in keys if k[1] == res)
    return {"a_only": ab, "b_only": ba, "p": round(binomtest(ab, ab + ba).pvalue, 3) if ab + ba else 1.0}


A["paired_catch"] = {"C5D_vs_C5": mc("C5D", "C5", 0), "C5D_vs_C5orig": mc("C5D", "C5orig", 0), "C5_vs_C5orig": mc("C5", "C5orig", 0)}
A["paired_fa"] = {"C5D_vs_C5": mc("C5D", "C5", 1), "C5_vs_C5orig": mc("C5", "C5orig", 1)}
out["generation"] = A

# example assumption lines from flagged C5D tests
ex = []
for k in keys:
    r = arms["C5D"][k]
    if r.get("patch_flagged") and r["resolved"] == 0 and r.get("test_code"):
        for t in r.get("flagged_tests", [])[:1]:
            name = t.split("::")[-1].split("[")[0]
            m = re.search(r"def " + re.escape(name) + r"\(.*?\):\s*\n\s*(\"\"\"[\s\S]*?\"\"\")", r["test_code"])
            if m and "Assumption:" in m.group(1):
                ex.append({"task": k[0], "test": name, "doc": m.group(1)})
out["generation_examples"] = ex[:8]

# --- B/C: post-hoc annotation and triage ---
ann = {arm: [json.loads(l) for l in open(D / f"posthoc/annotated_{arm}.jsonl")] for arm in ("notrace", "trace")}
B = {}
for arm, rs in ann.items():
    ok = [r for r in rs if r["ok"]]
    ds = [doc_stats(r["code"]) for r in ok]
    nt = sum(d["tests"] for d in ds)
    B[arm] = {"files": len(rs), "accepted": len(ok), "first_try": sum(r["attempts"] == 1 and r["ok"] for r in rs),
              "assumption_test_pct": round(100 * sum(d["tests_with_assumption"] for d in ds) / max(nt, 1), 1),
              "header_items_mean": round(sum(d["header_items"] for d in ds) / max(len(ds), 1), 2),
              "mentions_agent_pct": round(100 * sum(d["mentions_agent"] for d in ds) / max(len(ds), 1), 1),
              "completion_tokens": round(sum(r.get("completion_tokens") or 0 for r in rs) / len(rs))}
out["annotation"] = B
tri = [json.loads(l) for l in open(D / "posthoc/triage.jsonl")]
by = defaultdict(dict)
for t in tri:
    by[t["key"]][t["arm"]] = t
full = {k: v for k, v in by.items() if len(v) == 3}
C = {"files": len(full)}
for arm in ("plain", "notrace", "trace"):
    rs = [v[arm] for v in full.values()]
    bug = [r for r in rs if r["truth"] == "BUG"]
    fa = [r for r in rs if r["truth"] == "TEST_WRONG"]
    tpr = sum(r["verdict"] == "BUG" for r in bug) / max(len(bug), 1)
    tnr = sum(r["verdict"] == "TEST_WRONG" for r in fa) / max(len(fa), 1)
    C[arm] = {"n_bug": len(bug), "n_fa": len(fa), "bug_recognized_pct": round(100 * tpr, 1),
              "false_alarm_recognized_pct": round(100 * tnr, 1), "balanced_acc_pct": round(50 * (tpr + tnr), 1),
              "unparsed": sum(r["verdict"] not in ("BUG", "TEST_WRONG") for r in rs)}
    correct = {k: v[arm]["verdict"] == v[arm]["truth"] for k, v in full.items()}
    C[arm + "_correct"] = correct
for a, b in (("trace", "plain"), ("notrace", "plain"), ("trace", "notrace")):
    ab = sum(C[a + "_correct"][k] and not C[b + "_correct"][k] for k in full)
    ba = sum(C[b + "_correct"][k] and not C[a + "_correct"][k] for k in full)
    C[f"{a}_vs_{b}"] = {"a_only_correct": ab, "b_only_correct": ba, "p": round(binomtest(ab, ab + ba).pvalue, 3) if ab + ba else 1.0}
    for sub in ("BUG", "TEST_WRONG"):
        ks = [k for k in full if full[k]["plain"]["truth"] == sub]
        ab = sum(C[a + "_correct"][k] and not C[b + "_correct"][k] for k in ks)
        ba = sum(C[b + "_correct"][k] and not C[a + "_correct"][k] for k in ks)
        C[f"{a}_vs_{b}_{sub}"] = {"a_only_correct": ab, "b_only_correct": ba}
for arm in ("plain", "notrace", "trace"):
    del C[arm + "_correct"]
out["triage"] = C
(D / "report.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1)[:6000])
