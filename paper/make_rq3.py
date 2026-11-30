"""Mutation-testing macros for the RQ3 section (rq3numbers.tex), from the mutation analysis outputs."""
import json
import sys
from pathlib import Path

import pandas as pd

A = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/user/mt/analysis")
P = Path("/home/user/paper")
s = json.load(open(A / "summary.json"))
fs = pd.read_csv(A / "file_scores.csv")
tk = pd.read_csv(A / "tasks.csv")
C = ["C1", "C2", "C3", "C4", "C5", "X"]
L = []


def m(k, v):
    L.append(f"\\newcommand{{\\{k}}}{{{v}}}")


def n(x):
    return f"{x:,}".replace(",", "{,}")


ok = tk[tk.status == "ok"]
m("MutTasks", len(tk))
m("MutTasksOK", len(ok))
m("MutNoMut", int((tk.status == "no_mutants").sum()))
m("MutErr", int((tk.status == "error").sum()))
m("NMutants", n(s["mutants"]))
m("NKillable", n(s["killable"]))
m("NKillablePct", f"{100 * s['killable'] / s['mutants']:.1f}")
m("NHiddenKilled", n(s["hidden_killed"]))
m("NGenOnly", n(s["killable"] - s["hidden_killed"]))
m("NGenOnlyPct", f"{100 * (s['killable'] - s['hidden_killed']) / s['killable']:.1f}")
m("MutPerTask", f"{s['mutants'] / len(ok):.1f}")
m("MutGenerated", n(int(ok.mutants_total.sum())))
m("MutFidelityPct", f"{100 * s['fidelity_mean']:.1f}")
m("MutRevertOK", s["revert_check"].get("True", s["revert_check"].get("true", 0)))
m("MutRevertN", sum(v for k, v in s["revert_check"].items() if k not in ("None", "null", "NaN", "nan")))
m("MutBudgetTasks", int((ok.mutants_dropped_budget > 0).sum()) if "mutants_dropped_budget" in ok else 0)
m("MutBudgetDropped", int(ok.mutants_dropped_budget.sum()) if "mutants_dropped_budget" in ok else 0)
g = fs[fs.tester.isin(["kimi", "terra"])]
m("NFiles", n(len(g)))
m("NFilesUsable", n(int((g.usable_tests > 0).sum())))
m("MutHuman", f"{s['mean_score_pct']['human']:.1f}")
ms = s["mean_score_pct"]
rows = []
for t, name in (("kimi", "Kimi"), ("terra", "Terra")):
    for res, lab in (("all", "all"), (0, "wrong"), (1, "correct")):
        v = ms[f"{t}|{res}"]
        best = max(v[c] for c in C)
        cells = [(f"\\textbf{{{v[c]:.1f}}}" if v[c] == best else f"{v[c]:.1f}") for c in C]
        rows.append(f"{name if lab == 'all' else ''} & {lab} & " + " & ".join(cells) + " \\\\")
    u = s["mean_score_usable_pct"][t]
    rows.append(f" & usable only & " + " & ".join(f"{u[c]:.1f}" for c in C) + " \\\\")
    if t == "kimi":
        rows.append("\\midrule")
m("MutRows", "\n".join(rows))
for t, name in (("kimi", "Kimi"), ("terra", "Terra")):
    m(f"{name}MutCoords", " ".join(f"({c},{ms[f'{t}|all'][c]:.1f})" for c in C))
    for c in C:
        m(f"{name}Mut{c.replace('C', 'C').replace('1','one').replace('2','two').replace('3','three').replace('4','four').replace('5','five')}", f"{ms[f'{t}|all'][c]:.1f}")
pr = []
for a, b in (("C2", "C1"), ("C3", "C2"), ("C4", "C2"), ("C5", "C2"), ("C5", "X"), ("X", "C2")):
    cells = []
    for t in ("kimi", "terra"):
        q = s["paired"][f"{t}: {a} vs {b}"]
        p = q["wilcoxon_p"]
        ps = "--" if p is None else (f"\\textbf{{{p:.3f}}}" if p < 0.05 else f"{p:.3f}")
        cells.append(f"{q['mean_diff_pts']:+.1f} [{q['ci95'][0]:+.1f}, {q['ci95'][1]:+.1f}] & {q['a_better']}/{q['b_better']} & {ps}")
    pr.append(f"{a} vs {b} & " + " & ".join(cells) + " \\\\")
m("MutPairRows", "\n".join(pr))
for t, name in (("kimi", "Kimi"), ("terra", "Terra")):
    for a, b in (("C5", "C2"), ("C5", "X"), ("C3", "C2"), ("X", "C2")):
        q = s["paired"][f"{t}: {a} vs {b}"]
        key = f"Mut{name}{a}{b}".replace("1","one").replace("2","two").replace("3","three").replace("5","five")
        m(f"{key}d", f"{q['mean_diff_pts']:+.1f}")
        m(f"{key}p", "--" if q["wilcoxon_p"] is None else f"{q['wilcoxon_p']:.3f}")
        m(f"{key}n", q["n_tasks"])
sc = s["score_vs_catch"]
m("ScR", f"{sc['pointbiserial_r']:.2f}")
m("ScN", n(sc["n_files"]))
m("ScCaught", f"{sc['mean_score_caught']:.1f}")
m("ScMissed", f"{sc['mean_score_missed']:.1f}")
lg = sc.get("logit", {})
if lg:
    m("ScCoef", f"{lg['score']['coef']:.2f}")
    m("ScCoefP", f"{lg['score']['p']:.0e}".replace("e-0", "e-").replace("e-", "\\times10^{-") + "}")
    m("ScTestsCoef", f"{lg['log_tests']['coef']:.2f}")
ops = s["ops"]
names = {"AOR": "arithmetic op.", "ROR": "relational op.", "COR": "boolean op.", "NEG": "negate condition",
         "UOD": "delete unary op.", "CRP": "constant replace", "RVR": "return value", "SDL": "delete statement",
         "ASR": "augmented assign", "BCR": "break/continue", "MEM": "membership op.", "ARG": "drop argument"}
orow = []
for k, v in sorted(ops.items(), key=lambda kv: -kv[1]["n"]):
    orow.append(f"{k} & {names.get(k, k)} & {v['n']} & {100 * v['killable']:.0f} & {100 * v['hidden']:.0f} \\\\")
m("OpRows", "\n".join(orow))
dm = s.get("doc_mutation")
if dm:
    m("DocMutTasks", dm["tasks"])
    m("DocMutRow", f"\\midrule Mutation score, {dm['tasks']} tasks (\\%) & {dm['C5orig']:.1f} & {dm['C5rerun']:.1f} & {dm['C5D']:.1f} \\\\")
    m("DocMutDiff", f"{dm['paired']['mean_diff_pts']:+.1f}")
    m("DocMutP", f"{dm['paired']['wilcoxon_p']:.2f}")
(P / "rq3numbers.tex").write_text("\n".join(L) + "\n")
print("\n".join(L))

# wrong-patch-only paired comparison (files written for the agent's wrong patch)
from scipy import stats as _st
d = fs[fs.score.notna()]
for t, name in (("kimi", "Kimi"), ("terra", "Terra")):
    s_ = d[(d.tester == t) & (d.resolved == 0)].pivot_table(index="instance_id", columns="condition", values="score")
    for a, b in (("C5", "C2"), ("C5", "X")):
        p_ = s_[[a, b]].dropna()
        df_ = p_[a] - p_[b]
        nz = df_[df_ != 0]
        key = f"MutW{name}{a}{b}".replace("2", "two").replace("5", "five")
        L.append(f"\\newcommand{{\\{key}d}}{{{100 * df_.mean():+.1f}}}")
        L.append(f"\\newcommand{{\\{key}p}}{{{_st.wilcoxon(nz).pvalue:.3f}}}")
(P / "rq3numbers.tex").write_text("\n".join(L) + "\n")

# sensitivity to the treatment of partly-failing files (mutation/sensitivity.py)
sv = json.load(open(A / "sensitivity.json"))
rows = []
for t, name in (("kimi", "Kimi"), ("terra", "Terra")):
    for k, lab in (("lenient", "passing tests only"), ("clean_only", "clean files only"), ("strict", "partly failing = 0")):
        v = sv[t][k]
        best = max(v[c] for c in C)
        rows.append(f"{name if k == 'lenient' else ''} & {lab} & " + " & ".join(
            (f"\\textbf{{{v[c]:.1f}}}" if v[c] == best else f"{v[c]:.1f}") for c in C) + " \\\\")
    v = sv[t]["clean_share_pct"]
    rows.append(f" & clean files (\\%) & " + " & ".join(f"{v[c]:.0f}" for c in C) + " \\\\")
    if t == "kimi":
        rows.append("\\midrule")
L.append("\\newcommand{\\SensRows}{" + "\n".join(rows) + "}")
for t, name in (("kimi", "Kimi"), ("terra", "Terra")):
    for a, b in (("C5", "C2"), ("C5", "X")):
        q = sv[t][f"strict: {a} vs {b}"]
        key = f"Strict{name}{a}{b}".replace("2", "two").replace("5", "five")
        L.append(f"\\newcommand{{\\{key}d}}{{{q['diff']:+.1f}}}")
        L.append(f"\\newcommand{{\\{key}p}}{{{q['p']:.2f}}}")
    pf = sv[t]["partly_failing_share_pct"]
    L.append(f"\\newcommand{{\\{name}PartlyMin}}{{{min(pf.values()):.0f}}}")
    L.append(f"\\newcommand{{\\{name}PartlyMax}}{{{max(pf.values()):.0f}}}")
for k, v in sv["score_vs_catch"].items():
    key = {"lenient": "Len", "clean_only": "Clean", "strict": "Strict"}[k]
    L.append(f"\\newcommand{{\\Sc{key}R}}{{{v['r']:.2f}}}")
    L.append(f"\\newcommand{{\\Sc{key}N}}{{{v['n']}}}")
(P / "rq3numbers.tex").write_text("\n".join(L) + "\n")
