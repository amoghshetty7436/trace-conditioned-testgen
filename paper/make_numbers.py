"""Generate numbers.tex (macros) from the analysis outputs, so every number in the paper has one source."""
import json
from pathlib import Path

P = Path("/home/user/paper")
M = json.load(open(P / "main_results.json"))
doc = json.load(open("/home/user/c4exp/report.json"))
extra = json.load(open(P / "extra.json")) if (P / "extra.json").exists() else {}
C = ["C1", "C2", "C3", "C4", "C5", "X"]
L = []


def m(name, val):
    L.append(f"\\newcommand{{\\{name}}}{{{val}}}")


bc = M["by_cond"]
pct = lambda a, b: f"{100 * a / b:.1f}"  # noqa: E731
m("NTasks", 148)
m("NTerraTasks", 135)
m("NNew", 83)
m("NOld", 65)
m("NRepos", 102)
nruns = sum(bc[f"all|{t}|{c}"]["n_wrong"] + bc[f"all|{t}|{c}"]["n_right"] for t in ("kimi", "terra") for c in C)
m("NRuns", f"{nruns:,}".replace(",", "{,}"))
m("KimiCfivePct", pct(bc["all|kimi|C5"]["caught"], bc["all|kimi|C5"]["n_wrong"]))
m("KimiCtwoPct", pct(bc["all|kimi|C2"]["caught"], bc["all|kimi|C2"]["n_wrong"]))
m("TerraCfivePct", pct(bc["all|terra|C5"]["caught"], bc["all|terra|C5"]["n_wrong"]))
m("TerraXPct", pct(bc["all|terra|X"]["caught"], bc["all|terra|X"]["n_wrong"]))
m("TerraCfiveXp", f"{M['paired']['terra|C5>X']['p']:.3f}")
for t, name in (("kimi", "Kimi"), ("terra", "Terra")):
    coords = " ".join(f"({c},{100 * bc[f'all|{t}|{c}']['caught'] / bc[f'all|{t}|{c}']['n_wrong']:.1f})" for c in C)
    m(f"{name}CatchCoords", coords)
rows = []
for c in C:
    k, t = bc[f"all|kimi|{c}"], bc[f"all|terra|{c}"]
    rows.append(f"{c} & {k['caught']} & {k['fa']} & {k['locked']} & {t['caught']} & {t['fa']} & {t['locked']} \\\\")
m("MainRows", "\n".join(rows))
prs = []
for a, b in (("C2", "C1"), ("C3", "C2"), ("C4", "C2"), ("C5", "C2"), ("C5", "X"), ("X", "C2")):
    k, t = M["paired"][f"kimi|{a}>{b}"], M["paired"][f"terra|{a}>{b}"]
    prs.append(f"{a} vs {b} & {k['a_only']} & {k['b_only']} & {k['p']:.3f} & {t['a_only']} & {t['b_only']} & {t['p']:.3f} \\\\")
m("PairRows", "\n".join(prs))

# mutation macros come from make_rq3.py (rq3numbers.tex)

# comment 4
g = doc["generation"]
m("NDocTasks", g["tasks"])
m("NFAfiles", doc["triage"]["plain"]["n_fa"])
for arm, nm in (("C5orig", "Orig"), ("C5", "Rerun"), ("C5D", "D")):
    a = g[arm]
    m(f"DocCaught{nm}", a["caught"])
    m(f"DocFA{nm}", a["false_alarms"])
    m(f"DocLocked{nm}", a["locked_in_runs"])
    m(f"DocTests{nm}", f"{a['tests_per_file']:.1f}")
    m(f"DocDoc{nm}", f"{a['docstring_pct']:.1f}")
    m(f"DocComp{nm}", f"{a['completion_tokens']:,}".replace(",", "{,}"))
m("DocAssumD", f"{g['C5D']['assumption_test_pct']:.1f}")
m("DocHeaderD", f"{g['C5D']['header_pct']:.1f}")
m("DocHeaderItems", f"{g['C5D']['header_items_mean']:.1f}")
m("DocCompExtra", f"{100 * (g['C5D']['completion_tokens'] / g['C5']['completion_tokens'] - 1):.0f}")
m("NAllFiles", "3{,}243")
for k, v in extra.get("doc_macros", {}).items():
    m(k, v)
(P / "numbers.tex").write_text("\n".join(L) + "\n")
print("\n".join(L)[:3000])
