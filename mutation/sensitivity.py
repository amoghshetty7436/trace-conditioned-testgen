"""Sensitivity of mutation scores to how partly-failing files are treated.

lenient (paper): score a file on its tests that pass twice on P_g; tests failing on P_g are ignored.
clean-only:      keep only files where every collected test passes on P_g.
strict:          a file with any test failing (or erroring) on P_g scores 0.
"""
import json, sys, random
from collections import defaultdict
from pathlib import Path
import pandas as pd
from scipy import stats

RES = Path("/home/user/mt/results"); A = Path("/home/user/mt/analysis")
fs = pd.read_csv(A / "file_scores.csv")
info = {}
for p in RES.glob("*.json"):
    r = json.loads(p.read_text())
    g = r.get("phase_gen")
    if not g:
        continue
    st = g.get("baseline_statuses") or {}
    if isinstance(st, list):
        st = {k: v for d in st for k, v in d.items()}
    stable = set(g["stable"])
    tot, bad = defaultdict(int), defaultdict(int)
    for t, s in st.items():
        f = t.split("::")[0]
        tot[f] += 1
        if t not in stable:
            bad[f] += 1
    hung = set(g.get("hung_files") or [])
    for c in r["cases"]:
        d = c["dest"]
        info[(r["instance_id"], c["tester"], c["condition"], c["resolved"])] = dict(
            n_collected=tot.get(d, 0), n_not_stable=bad.get(d, 0) + (1 if d in hung else 0))
fs = fs[fs.tester.isin(["kimi", "terra"])].copy()
fs["n_collected"] = [info.get((a, b, c, d), {}).get("n_collected", 0) for a, b, c, d in zip(fs.instance_id, fs.tester, fs.condition, fs.resolved)]
fs["n_not_stable"] = [info.get((a, b, c, d), {}).get("n_not_stable", 0) for a, b, c, d in zip(fs.instance_id, fs.tester, fs.condition, fs.resolved)]
fs["clean"] = (fs.usable_tests > 0) & (fs.n_not_stable == 0)
fs = fs[fs.score.notna()]
fs["score_strict"] = fs.score.where(fs.clean, 0.0)
C = ["C1", "C2", "C3", "C4", "C5", "X"]
out = {}
for t in ["kimi", "terra"]:
    s = fs[fs.tester == t]
    out[t] = {
        "lenient": {c: round(100 * s[s.condition == c].score.mean(), 1) for c in C},
        "clean_only": {c: round(100 * s[(s.condition == c) & s.clean].score.mean(), 1) for c in C},
        "strict": {c: round(100 * s[s.condition == c].score_strict.mean(), 1) for c in C},
        "clean_share_pct": {c: round(100 * s[s.condition == c].clean.mean(), 1) for c in C},
        "partly_failing_share_pct": {c: round(100 * ((s[s.condition == c].usable_tests > 0) & (s[s.condition == c].n_not_stable > 0)).mean(), 1) for c in C},
    }
    for col, name in (("score", "lenient"), ("score_strict", "strict")):
        p = s.pivot_table(index="instance_id", columns="condition", values=col, aggfunc="mean")
        for a, b in (("C5", "C2"), ("C5", "X"), ("C3", "C2"), ("C2", "C1")):
            q = p[[a, b]].dropna(); d = q[a] - q[b]; nz = d[d != 0]
            out[t][f"{name}: {a} vs {b}"] = {"n": len(q), "diff": round(100 * d.mean(), 1), "p": round(float(stats.wilcoxon(nz).pvalue), 3)}
json.dump(out, open(A / "sensitivity.json", "w"), indent=1)
print(json.dumps(out, indent=1))

# score vs catch under clean-only and strict
w = fs[(fs.resolved == 0) & fs.patch_flagged.notna()].copy()
w["caught"] = w.patch_flagged.astype(bool).astype(int)
res = {}
for name, sub, col in (("lenient", w, "score"), ("clean_only", w[w.clean], "score"), ("strict", w, "score_strict")):
    r = stats.pointbiserialr(sub.caught, sub[col])
    res[name] = {"n": len(sub), "r": round(float(r.statistic), 3), "p": float(r.pvalue),
                 "caught": round(100 * sub[sub.caught == 1][col].mean(), 1), "missed": round(100 * sub[sub.caught == 0][col].mean(), 1)}
out["score_vs_catch"] = res
json.dump(out, open(A / "sensitivity.json", "w"), indent=1)
print(json.dumps(res, indent=1))
