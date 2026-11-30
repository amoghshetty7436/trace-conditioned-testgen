"""Mutation analysis of the generated test files, on the human fix (Pg).

For each task:
  1. Start one long-lived container from the SWE-rebench image (network off), apply the human
     fix (gold patch), and copy in every generated test file for the task (both testers, all
     conditions, both agent patches) under distinct names.
  2. Generate first-order mutants (mutgen.py) on the lines the human fix adds; drop
     TCE-equivalent and duplicate mutants.
  3. Phase A: run all generated test files twice on the unmutated fix to find each file's
     stable-passing tests, then once per mutant. A case kills a mutant when any of its
     stable-passing tests does not pass (fail, error, missing after a crash, or timeout).
  4. Phase B: apply the hidden human tests (test_patch) and do the same for them, as a
     reference suite. A "revert" pseudo-mutant (the edited files at the base commit) checks
     that the mutated file is the one the tests import: FAIL_TO_PASS tests should fail on it.

  python mutrun.py --tasks tasks.jsonl --out results [--only ID] [--parallel 3] [--max-mutants 80]
"""

import argparse
import concurrent.futures as cf
import json
import os
import random
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from pathlib import Path

sys.path.insert(0, "/home/user/trace-conditioned-testgen/src")
from pilot import PRELUDE_SH, as_list, test_command, with_newline, new_files  # noqa: E402

import mutgen  # noqa: E402

REPO = Path("/home/user/trace-conditioned-testgen")
RUNS = {
    "kimi": [REPO / "research-results/kimi-study/study-data/tester_runs_kimi_main.jsonl",
             REPO / "research-results/kimi-pilot/pilot-data/tester_runs_kimi.jsonl"],
    "terra": [REPO / "research-results/terra-full-study/tester_runs_terra.jsonl"],
    "terra2": [Path("/home/user/c4exp/data/tester_runs.jsonl")],  # comment-4 runs: C5 rerun and C5D
}
RESULT_LINE = re.compile(r"^(PASSED|FAILED|ERROR|SKIPPED|XFAIL|XPASS)\s+(\S+)", re.M)
OK = ("PASSED", "XFAIL")
PULL_LOCK = threading.Semaphore(1)
MIN_FREE_GB = 12
TASK_BUDGET = 20 * 60  # seconds of mutant runs per phase; later mutants are recorded as not run


def sh(*args, timeout=None, input=None):
    return subprocess.run(list(args), capture_output=True, text=True, timeout=timeout, input=input)


def load_cases():
    by_task = {}
    for tester, files in RUNS.items():
        for f in files:
            for line in open(f):
                r = json.loads(line)
                if r.get("seed", 0) != 0:
                    continue
                by_task.setdefault(r["instance_id"], []).append({
                    "tester": tester, "condition": r["condition"], "resolved": int(r["resolved"]),
                    "test_code": r.get("test_code"), "test_path": r.get("test_path"),
                    "patch_flagged": r.get("patch_flagged"), "rec_pg": (r.get("statuses") or {}).get("Pg") or {},
                    "graded": bool(r.get("test_code")) and "grade_error" not in r,
                })
    return by_task


def py_files(patch):
    created = set(new_files(patch))
    out = []
    for f in dict.fromkeys(re.findall(r"^diff --git a/\S+ b/(\S+)", patch or "", re.M)):
        if f.endswith(".py"):
            out.append((f, f in created))
    return out


def target_lines(patch):
    """New-file line numbers the patch adds, per file; for pure-deletion hunks, the line after."""
    out, path, line, deleted = {}, None, 0, False
    for l in (patch or "").splitlines():
        if l.startswith("+++ "):
            path = l[6:] if l.startswith("+++ b/") else None
        elif l.startswith("@@"):
            m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)", l)
            line = int(m.group(1)) if m else 0
            deleted = False
        elif path is None:
            continue
        elif l.startswith("+"):
            out.setdefault(path, set()).add(line)
            line += 1
            deleted = False
        elif l.startswith("-"):
            deleted = True
        elif not l.startswith("\\"):
            if deleted:
                out.setdefault(path, set()).add(line)
                deleted = False
            line += 1
    return out


class Box:
    """One long-lived container for a task."""

    def __init__(self, image, work):
        self.name = "mt-" + os.urandom(6).hex()
        self.work = work
        r = sh("docker", "run", "-d", "--name", self.name, "--network", "none", "--memory", "6g",
               "-v", f"{work}:/work", image, "sleep", "infinity", timeout=600)
        if r.returncode:
            raise RuntimeError("container start failed: " + r.stderr[-500:])

    def run(self, script, timeout):
        try:
            r = sh("docker", "exec", self.name, "bash", "-c", script, timeout=timeout)
            return r.stdout + r.stderr, False
        except subprocess.TimeoutExpired:
            # kill whatever is still running inside, keep the container
            sh("docker", "exec", self.name, "bash", "-c", "pkill -9 -f pytest; pkill -9 -f 'python -m'", timeout=60)
            return "", True

    def close(self):
        sh("docker", "rm", "-f", self.name, timeout=120)


ENV_SH = r"""
source /opt/conda/bin/activate testbed 2>/dev/null || true
cd /testbed
[ -f /tmp/ttg_env.sh ] && source /tmp/ttg_env.sh
export PYTHONDONTWRITEBYTECODE=1
"""

SETUP_SH = PRELUDE_SH + r"""
while read -r f; do [ -n "$f" ] && ! git ls-files --error-unmatch "$f" >/dev/null 2>&1 && rm -f "$f"; done < /work/code_new_files
# keep copies of the base versions for the revert check
mkdir -p /work/base
while read -r f; do [ -n "$f" ] && [ -f "$f" ] && mkdir -p "/work/base/$(dirname "$f")" && cp "$f" "/work/base/$f"; done < /work/edited
apply /work/gold.diff || { echo "GOLD_PATCH_FAILED"; exit 0; }
mkdir -p /work/orig
while read -r f; do [ -n "$f" ] && mkdir -p "/work/orig/$(dirname "$f")" && cp "$f" "/work/orig/$f"; done < /work/edited
echo "export PYTHONPATH=\"$PYTHONPATH\"" > /tmp/ttg_env.sh
find /testbed -name '__pycache__' -prune -exec rm -rf {} + 2>/dev/null; true
# generated test files
python - <<'PY'
import json, os
for c in json.load(open("/work/cases.json")):
    os.makedirs(os.path.dirname(c["dest"]) or ".", exist_ok=True)
    open(c["dest"], "w").write(c["code"])
PY
echo SETUP_OK
"""


def swap_script(files, variant_dir):
    """Copy files from variant_dir over /testbed and drop stale bytecode."""
    lines = []
    for f in files:
        mod = os.path.splitext(os.path.basename(f))[0]
        d = os.path.dirname(f) or "."
        lines.append(f"cp {shlex.quote(variant_dir + '/' + f)} {shlex.quote(f)}")
        lines.append(f"rm -f {shlex.quote(d)}/__pycache__/{shlex.quote(mod)}.*.pyc")
    return "\n".join(lines) + "\n"


def parse(out):
    return {name: status for status, name in RESULT_LINE.findall(out)}


def run_task(task, cases, out_dir, max_mutants, seed=0):
    iid = task["instance_id"]
    res_path = out_dir / f"{iid}.json"
    if res_path.exists():
        return "done"
    t0 = time.time()
    rec = {"instance_id": iid, "image": task["docker_image"]}
    image = task["docker_image"]
    while shutil.disk_usage("/").free < MIN_FREE_GB * 1e9:
        time.sleep(30)
    for attempt in range(5):
        with PULL_LOCK:
            pull = sh("docker", "pull", image, timeout=3600)
        if pull.returncode == 0 or not re.search(r"429|toomanyrequests|rate limit", pull.stderr, re.I):
            break
        time.sleep(300 * (attempt + 1))
    if pull.returncode:
        rec["error"] = "pull: " + pull.stderr[-300:]
        res_path.write_text(json.dumps(rec))
        return "pull_error"
    rec["t_pull"] = round(time.time() - t0, 1)
    work = Path(tempfile.mkdtemp(prefix=f"mt-{iid}-", dir="/home/user/mt/work"))
    os.chmod(work, 0o777)
    box = None
    try:
        gold = task["patch"]
        edited = [f for f, created in py_files(gold) if not re.search(r"(^|/)(tests?/|test_[^/]*\.py$|[^/]*_test\.py$|conftest\.py$)", f)]
        (work / "gold.diff").write_text(with_newline(gold))
        (work / "code_new_files").write_text("\n".join(new_files(gold)) + "\n")
        (work / "tests.diff").write_text(with_newline(task["test_patch"]))
        (work / "edited").write_text("\n".join(edited) + "\n")
        # generated test files, renamed so they can sit side by side
        usable = []
        for c in cases:
            if not c["graded"] or not c["test_path"]:
                continue
            d = os.path.dirname(c["test_path"])
            stem = f"test_ttg_{c['tester']}_{c['condition']}_r{c['resolved']}.py"
            c["dest"] = os.path.join(d, stem) if d else stem
            c["key"] = f"{c['tester']}|{c['condition']}|{c['resolved']}"
            usable.append(c)
        (work / "cases.json").write_text(json.dumps([{"dest": c["dest"], "code": c["test_code"]} for c in usable]))
        box = Box(image, str(work))
        out, to = box.run(SETUP_SH, 900)
        if "SETUP_OK" not in out:
            rec["error"] = "setup: " + ("timeout" if to else out[-1500:])
            return "setup_error"
        # mutants
        tl = target_lines(gold)
        muts, gen_stats = [], {}
        for f in edited:
            p = work / "orig" / f
            if not p.exists():
                continue
            text = p.read_text(errors="replace")
            try:
                ms, st = mutgen.generate(text, tl.get(f, set()))
            except SyntaxError as e:
                gen_stats[f] = {"syntax_error": str(e)}
                continue
            gen_stats[f] = st
            for m in ms:
                muts.append({"file": f, **m})
        rec["gen_stats"] = gen_stats
        rec["mutants_total"] = len(muts)
        rng = random.Random(f"{seed}:{iid}")
        if len(muts) > max_mutants:
            muts = rng.sample(muts, max_mutants)
        rec["mutants_used"] = len(muts)
        for i, m in enumerate(muts):
            d = work / "mut" / str(i) / m["file"]
            d.parent.mkdir(parents=True, exist_ok=True)
            d.write_text(m["text"])
        cmd = test_command(task.get("install_config"))
        cmd_gen = cmd + " --tb=no -q -p no:cacheprovider"
        gen_files = " ".join(shlex.quote(c["dest"]) for c in usable)

        def run_variant(variant_dir, files_cmd, timeout):
            script = ENV_SH + (swap_script(edited, variant_dir) if variant_dir else "") + \
                f"timeout -k 5 {int(timeout)} bash -c {shlex.quote(files_cmd)} 2>&1 | tail -n 20000\necho EXIT_MARK\n" + \
                swap_script(edited, "/work/orig")
            t = time.time()
            out, to = box.run(script, timeout + 120)
            hard_to = to or "EXIT_MARK" not in out
            return parse(out), time.time() - t, hard_to, out

        def phase(name, files_cmd, ids_filter, files=None, prefix=None):
            """Run the baseline twice and every variant once. Normally all files run in one pytest
            call (one unit). If that call hangs, drop files that hang on their own; if the rest
            still hang together, run each file as its own unit."""
            hung, mode = [], "combined"
            units = [files_cmd]
            st, dt, to, out = run_variant(None, files_cmd, 600)
            first = (st, dt, to)
            if to and files:
                keep = []
                for f in files:
                    _, _, fto, _ = run_variant(None, f"{prefix} {shlex.quote(f)}", 180)
                    (hung if fto else keep).append(f)
                units = [f"{prefix} " + " ".join(shlex.quote(f) for f in keep)] if keep else []
                first = run_variant(None, units[0], 600)[:3] if units else ({}, 0, False)
                if units and first[2]:
                    mode = "per_file"
                    units = [f"{prefix} {shlex.quote(f)}" for f in keep]
            stable, flaky, limits, statuses, tb = {}, set(), {}, {}, 0
            for i, u in enumerate(units):
                b1 = first if (mode == "combined" and i == 0) else run_variant(None, u, 600)[:3]
                b2 = run_variant(None, u, 600)[:3]
                s_u = {t for t in b1[0] if ids_filter(t) and b1[0].get(t) in OK and b2[0].get(t) in OK
                       and not b1[2] and not b2[2]}
                flaky |= {t for t in set(b1[0]) | set(b2[0]) if ids_filter(t) and (b1[0].get(t) in OK) != (b2[0].get(t) in OK)}
                stable[u] = s_u
                statuses.update(b1[0])
                t_u = max(b1[1], b2[1])
                tb = max(tb, t_u)
                limits[u] = max(60, 4 * t_u + 20)
            all_stable = set().union(*stable.values()) if stable else set()
            ph = {"mode": mode, "baseline_seconds": round(tb, 1), "timeout": round(max(limits.values(), default=0)),
                  "stable": sorted(all_stable), "flaky": sorted(flaky), "hung_files": hung,
                  "baseline_statuses": statuses, "baseline_out_tail": out[-2000:] if not all_stable else ""}
            results = []
            variants = [("revert", "/work/base")] + [(i, f"/work/mut/{i}") for i in range(len(muts))]
            phase_start = time.time()
            for key, vdir in variants:
                if key == "revert" and not any((work / "base" / f).exists() for f in edited):
                    continue
                if time.time() - phase_start > TASK_BUDGET:
                    ph["budget_exhausted_at"] = key
                    break
                failing, any_to, secs = set(), False, 0.0
                for u in units:
                    if not stable[u]:
                        continue
                    st, dt, to, _ = run_variant(vdir, u, limits[u])
                    secs += dt
                    any_to |= to
                    failing |= stable[u] if to else {t for t in stable[u] if st.get(t) not in OK}
                results.append({"variant": key, "timeout": any_to, "seconds": round(secs, 1), "failing": sorted(failing)})
            ph["results"] = results
            return ph

        if usable and muts:
            rec["phase_gen"] = phase("gen", f"{cmd_gen} {gen_files}", lambda t: True, files=[c["dest"] for c in usable], prefix=cmd_gen)
        # hidden tests
        out, _ = box.run(ENV_SH + "(git apply --recount --whitespace=nowarn /work/tests.diff 2>/dev/null || patch -p1 --forward --fuzz=3 -i /work/tests.diff >/dev/null) && echo T_OK", 300)
        f2p, p2p = as_list(task["FAIL_TO_PASS"]), as_list(task["PASS_TO_PASS"])
        hidden_ids = set(f2p + p2p)
        hfiles = sorted({t.split("::")[0] for t in hidden_ids if "::" in t})
        if muts and hfiles and "T_OK" in out:
            rec["phase_hidden"] = phase("hidden", f"{cmd} --tb=no -p no:cacheprovider " + " ".join(map(shlex.quote, hfiles)),
                                        lambda t: t in hidden_ids)
            rec["f2p"] = f2p
        rec["cases"] = [{"key": c["key"], "dest": c["dest"], "tester": c["tester"], "condition": c["condition"],
                         "resolved": c["resolved"], "patch_flagged": c["patch_flagged"],
                         "rec_pg_pass": sorted(t for t, s in c["rec_pg"].items() if s in OK)} for c in usable]
        rec["cases_ungraded"] = [f"{c['tester']}|{c['condition']}|{c['resolved']}" for c in cases if c not in usable]
        rec["mutants"] = [{k: m[k] for k in ("file", "op", "line", "desc", "before", "after")} for m in muts]
        rec["t_total"] = round(time.time() - t0, 1)
        return "ok"
    except Exception:
        rec["error"] = traceback.format_exc()[-3000:]
        return "exception"
    finally:
        if box:
            box.close()
        res_path.write_text(json.dumps(rec))
        sh("docker", "rmi", "-f", image, timeout=600)
        sh("rm", "-rf", str(work))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default="/home/user/mt/tasks.jsonl")
    ap.add_argument("--out", default="/home/user/mt/results")
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--parallel", type=int, default=3)
    ap.add_argument("--max-mutants", type=int, default=80)
    ap.add_argument("--skip", help="file with task ids to leave for later (one JSON list)")
    ap.add_argument("--retry-errors", action="store_true", help="redo tasks whose result has an error")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    Path("/home/user/mt/work").mkdir(exist_ok=True)
    tasks = [json.loads(l) for l in open(a.tasks)]
    if a.only:
        tasks = [t for t in tasks if t["instance_id"] in a.only]
    if a.skip:
        skip = set(json.load(open(a.skip)))
        tasks = [t for t in tasks if t["instance_id"] not in skip]
    if a.retry_errors:
        for t in tasks:
            p = out / f"{t['instance_id']}.json"
            if p.exists() and json.loads(p.read_text()).get("error"):
                p.unlink()
    cases = load_cases()
    slow = {"Parietal-INRIA__fmralign-115", "agronholm__anyio-841", "encode__starlette-1715"}
    tasks.sort(key=lambda t: t["instance_id"] in slow)
    with cf.ThreadPoolExecutor(a.parallel) as ex:
        futs = {ex.submit(run_task, t, cases.get(t["instance_id"], []), out, a.max_mutants): t["instance_id"] for t in tasks}
        for f in cf.as_completed(futs):
            print(time.strftime("%H:%M:%S"), futs[f], f.result(), flush=True)


if __name__ == "__main__":
    main()
