"""Summarize mutation results: per-file scores, per-condition means, paired tests, operators."""

import json
import math
import random
import sys
from collections import defaultdict
from pathlib import Path

import pandas as pd
from scipy import stats

RES = Path(sys.argv[1] if len(sys.argv) > 1 else "/home/user/mt/results")
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else "/home/user/mt/analysis")
OUT.mkdir(exist_ok=True)
CONDS = ["C1", "C2", "C3", "C4", "C5", "X"]

rows, mrows, tasks, problems = [], [], [], []
for p in sorted(RES.glob("*.json")):
    r = json.loads(p.read_text())
    iid = r["instance_id"]
    info = {"instance_id": iid, "mutants_total": r.get("mutants_total"), "mutants_used": r.get("mutants_used"),
            "error": (r.get("error") or "")[:200], "t_total": r.get("t_total")}
    g, h = r.get("phase_gen"), r.get("phase_hidden")
    if r.get("error") or not g:
        info["status"] = "error" if r.get("error") else ("no_mutants" if not r.get("mutants_used") else "no_gen")
        tasks.append(info)
        continue
    muts = r["mutants"]
    gres = {x["variant"]: x for x in g["results"]}
    hres = {x["variant"]: x for x in h["results"]} if h else {}
    # keep mutants that were run in every phase that ran (a phase can stop early on its time budget)
    keep = [i for i in range(len(muts)) if i in gres and (not h or not h.get("stable") or i in hres)]
    info["mutants_dropped_budget"] = len(muts) - len(keep)
    muts = [muts[i] for i in keep]
    gres = {**{n: gres[o] for n, o in enumerate(keep)}, **({"revert": gres["revert"]} if "revert" in gres else {})}
    hres = {**{n: hres[o] for n, o in enumerate(keep) if o in hres}, **({"revert": hres["revert"]} if "revert" in hres else {})}
    # fidelity: our stable passes vs recorded grading passes
    stable = set(g["stable"])
    agree = 0
    for c in r["cases"]:
        mine = {t.split("::", 1)[1] for t in stable if t.split("::")[0] == c["dest"]}
        rec = {t.split("::", 1)[1] for t in c["rec_pg_pass"]}
        agree += mine == rec
    info.update(status="ok", cases=len(r["cases"]), fidelity=agree / max(len(r["cases"]), 1),
                revert_hidden_f2p_fail=None, hidden_stable=len(h["stable"]) if h else 0)
    if h and "revert" in hres:
        f2p = set(r.get("f2p", []))
        info["revert_hidden_f2p_fail"] = bool(f2p & set(hres["revert"]["failing"])) if f2p & set(h["stable"]) else None
    # killed by whom
    killers = defaultdict(set)
    for i in range(len(muts)):
        gi = gres.get(i)
        if gi:
            for t in gi["failing"]:
                killers[i].add(t.split("::")[0])
        hi = hres.get(i)
        if hi and hi["failing"]:
            killers[i].add("HIDDEN")
    killable = {i for i in range(len(muts)) if killers[i]}
    info["killable"] = len(killable)
    info["hidden_killed"] = sum("HIDDEN" in killers[i] for i in range(len(muts)))
    tasks.append(info)
    for i, m in enumerate(muts):
        mrows.append({"instance_id": iid, "idx": i, "op": m["op"], "desc": m["desc"], "file": m["file"],
                      "line": m["line"], "killable": i in killable, "hidden": "HIDDEN" in killers[i],
                      "n_killers": len(killers[i]), "before": m["before"], "after": m["after"]})
    dest_cases = {c["dest"]: c for c in r["cases"]}
    for c in r["cases"]:
        usable = sum(t.split("::")[0] == c["dest"] for t in stable)
        killed = {i for i in range(len(muts)) if c["dest"] in killers[i]}
        rows.append({"instance_id": iid, "tester": c["tester"], "condition": c["condition"], "resolved": c["resolved"],
                     "patch_flagged": c["patch_flagged"], "usable_tests": usable, "mutants": len(muts),
                     "killable": len(killable), "killed": len(killed),
                     "score_all": len(killed) / len(muts) if muts else None,
                     "score": len(killed & killable) / len(killable) if killable else None,
                     **{f"op_{op}": None for op in []}})
        for i in killable:
            pass
    # hidden as a pseudo case
    if h:
        killed = {i for i in range(len(muts)) if "HIDDEN" in killers[i]}
        rows.append({"instance_id": iid, "tester": "human", "condition": "H", "resolved": -1, "patch_flagged": None,
                     "usable_tests": len(h["stable"]), "mutants": len(muts), "killable": len(killable),
                     "killed": len(killed), "score_all": len(killed) / len(muts),
                     "score": len(killed & killable) / len(killable) if killable else None})
    # ungraded cases count as zero
    for k in r.get("cases_ungraded", []):
        t, cnd, res = k.split("|")
        rows.append({"instance_id": iid, "tester": t, "condition": cnd, "resolved": int(res), "patch_flagged": None,
                     "usable_tests": 0, "mutants": len(muts), "killable": len(killable), "killed": 0,
                     "score_all": 0.0, "score": 0.0 if killable else None, "ungraded": True})

df = pd.DataFrame(rows)
mdf = pd.DataFrame(mrows)
tdf = pd.DataFrame(tasks)
df.to_csv(OUT / "file_scores.csv", index=False)
mdf.to_csv(OUT / "mutants.csv", index=False)
tdf.to_csv(OUT / "tasks.csv", index=False)

summary = {"tasks": len(tdf), "tasks_ok": int((tdf.status == "ok").sum()) if len(tdf) else 0,
           "status": tdf.status.value_counts().to_dict() if len(tdf) else {}}
if len(df):
    ok = tdf[tdf.status == "ok"]
    summary.update(
        mutants=int(len(mdf)), killable=int(mdf.killable.sum()), hidden_killed=int(mdf.hidden.sum()),
        fidelity_mean=float(ok.fidelity.mean()), fidelity_perfect_tasks=int((ok.fidelity == 1).sum()),
        revert_check=ok.revert_hidden_f2p_fail.value_counts(dropna=False).to_dict(),
        tasks_with_killable=int((ok.killable > 0).sum()))
    d = df[df.score.notna()]
    tab = {}
    for tester in ["kimi", "terra"]:
        for res in [0, 1, "all"]:
            s = d[(d.tester == tester) & ((d.resolved == res) if res != "all" else True)]
            tab[f"{tester}|{res}"] = {c: round(float(s[s.condition == c].score.mean()) * 100, 1) for c in CONDS}
            tab[f"{tester}|{res}|n"] = {c: int((s.condition == c).sum()) for c in CONDS}
    tab["human"] = round(float(d[d.tester == "human"].score.mean()) * 100, 1)
    summary["mean_score_pct"] = tab

    # paired by task: average a condition's score over both patches, then pair tasks
    def paired(tester, a, b, res=None):
        s = d[d.tester == tester]
        if res is not None:
            s = s[s.resolved == res]
        p = s.pivot_table(index="instance_id", columns="condition", values="score", aggfunc="mean")
        p = p[[a, b]].dropna()
        diff = p[a] - p[b]
        nz = diff[diff != 0]
        w = stats.wilcoxon(nz) if len(nz) >= 5 else None
        rng = random.Random(0)
        vals = diff.tolist()
        boots = sorted(sum(rng.choice(vals) for _ in vals) / len(vals) for _ in range(5000)) if vals else []
        return {"n_tasks": len(p), "mean_diff_pts": round(float(diff.mean()) * 100, 2),
                "ci95": [round(boots[124] * 100, 2), round(boots[4874] * 100, 2)] if boots else None,
                "a_better": int((diff > 0).sum()), "b_better": int((diff < 0).sum()), "ties": int((diff == 0).sum()),
                "wilcoxon_p": round(float(w.pvalue), 4) if w else None}
    comps = {}
    for tester in ["kimi", "terra"]:
        for a, b in [("C2", "C1"), ("C3", "C2"), ("C4", "C2"), ("C5", "C2"), ("C5", "X"), ("C3", "X"), ("X", "C2")]:
            comps[f"{tester}: {a} vs {b}"] = paired(tester, a, b)
    summary["paired"] = comps

    # operators: fraction of killable mutants of each operator killed, per condition (kimi+terra pooled by tester)
    summary["ops"] = mdf.groupby("op").agg(n=("idx", "size"), killable=("killable", "mean"), hidden=("hidden", "mean")).round(3).to_dict("index")

    # does mutation score go with catching the real bug? (wrong patches)
    w = d[(d.resolved == 0) & d.tester.isin(["kimi", "terra"]) & d.patch_flagged.notna()].copy()
    if len(w) > 20:
        w["caught"] = w.patch_flagged.astype(bool).astype(int)
        r_pb = stats.pointbiserialr(w.caught, w.score)
        summary["score_vs_catch"] = {
            "n_files": len(w), "pointbiserial_r": round(float(r_pb.statistic), 3), "p": float(r_pb.pvalue),
            "mean_score_caught": round(float(w[w.caught == 1].score.mean()) * 100, 1),
            "mean_score_missed": round(float(w[w.caught == 0].score.mean()) * 100, 1)}
        try:
            import statsmodels.formula.api as smf
            w["log_tests"] = (w.usable_tests + 1).apply(math.log)
            m = smf.logit("caught ~ score + log_tests", data=w).fit(disp=0)
            summary["score_vs_catch"]["logit"] = {k: {"coef": round(float(m.params[k]), 3), "p": float(m.pvalues[k])} for k in m.params.index}
        except Exception as e:
            summary["score_vs_catch"]["logit_error"] = str(e)
if len(df):
    g = df[df.tester.isin(["kimi", "terra"])]
    summary["n_files_kimi_terra"] = int(len(g))
    summary["n_files_usable"] = int((g.usable_tests > 0).sum())
    du = d[d.tester.isin(["kimi", "terra"]) & (d.usable_tests > 0)]
    summary["mean_score_usable_pct"] = {t: {c: round(float(du[(du.tester == t) & (du.condition == c)].score.mean()) * 100, 1) for c in CONDS} for t in ["kimi", "terra"]}
    summary["usable_share_pct"] = {t: {c: round(100 * float((g[(g.tester == t) & (g.condition == c)].usable_tests > 0).mean()), 1) for c in CONDS} for t in ["kimi", "terra"]}
    # comment-4 files (terra2) on their tasks, against the original terra C5 files
    t2 = d[d.tester == "terra2"]
    if len(t2):
        ids = set(t2.instance_id)
        o = d[(d.tester == "terra") & (d.condition == "C5") & d.instance_id.isin(ids)]
        summary["doc_mutation"] = {"tasks": len(ids), "C5orig": round(float(o.score.mean()) * 100, 1),
                                   "C5rerun": round(float(t2[t2.condition == "C5"].score.mean()) * 100, 1),
                                   "C5D": round(float(t2[t2.condition == "C5D"].score.mean()) * 100, 1)}
        p = t2.pivot_table(index=["instance_id", "resolved"], columns="condition", values="score").dropna()
        if len(p) and "C5D" in p and "C5" in p:
            diff = p["C5D"] - p["C5"]
            nz = diff[diff != 0]
            summary["doc_mutation"]["paired"] = {"n": len(p), "mean_diff_pts": round(float(diff.mean()) * 100, 2),
                                                 "wilcoxon_p": round(float(stats.wilcoxon(nz).pvalue), 3) if len(nz) >= 5 else None}
    # per-operator kill rate among killable mutants, per tester/condition (mutant killed by >=1 file of that condition)
    # by period
    per = {}
    period = {}
    for p_ in RES.glob("*.json"):
        pass
(OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
print(json.dumps(summary, indent=2, default=str))
