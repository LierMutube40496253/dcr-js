"""E1.5 other algorithms: per-run metrics and the gap to the exact optimum.

    python e1_5_algorithms.py <dcr-gymnasium-agent/python/scripts/logs> [out.json]

Runs: AL_ (masked A2C, masked DQN, tabular Q), and the MaskablePPO reference: SV_*_masked (E1.8) on Expense,
LoanApp, Mined 05 and FD_Synth20 (6 Nov) on chain 20. Per run: acceptance in the final 20% (episodes ending
after 80% of the steps; accepted = 0 pending at the end), mean cost, duration and weighted objective
w x cost / maxCost + (1 - w) x duration / maxDuration of the accepted cases in that window, the gap of that
mean to the exact optimum (analysis/E1_5_exact/*.json, node-adapter/scripts/exact_optimum.ts), the share of
accepted cases at the optimum (within 1e-6), the first step at which the last 50 episodes reach 95% accepted,
and the wall-clock time of the run (from the sweep's [OK] line).
"""
import csv
import glob
import json
import re
import statistics as st
import sys
from collections import defaultdict
from pathlib import Path

LOGS = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
EXACT = Path(__file__).resolve().parent / "E1_5_exact"
if not EXACT.is_dir():  # repository copy: docs/special-course/analysis/data/E1_5_exact
    EXACT = Path(__file__).resolve().parent / "data" / "E1_5_exact"
T = lambda x: str(x).strip().lower() in ("true", "1")
GRAPHS = {"Expense": "Expense_Report_Diaz", "LoanApp": "LoanApp_junior_senior",
          "Mined05": "Mined_05_SyntheticReviewLarge", "Synth20": "Synthetic_chain_20_defDur1"}
NAME = re.compile(r"train_trace_exp_((AL|SV|FD)_(Expense|LoanApp|Mined05|Synth20)_(maskedA2C|maskedDQN|tabQ|masked)"
                  r"_fixA2A3D1_shapeFix_g1p0(_defDur1)?_s(\d)_a([\dp]+)_b([\dp]+)_kunlim)_")
ALGO = {"maskedA2C": "masked A2C", "maskedDQN": "masked DQN", "tabQ": "tabular Q", "masked": "MaskablePPO (reference)"}

exact = {}
for g, f in GRAPHS.items():
    p = EXACT / f"{f}.json"
    if p.exists():
        d = json.loads(p.read_text())
        exact[g] = {"maxCost": d["maxCost"], "maxDuration": d["maxDuration"],
                    "opt": {o["w"]: o for o in d["optima"]}}

wall = {}
for out in LOGS.glob("sweep_*.out"):
    for line in out.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\[OK\] (\S+) \|.*duration (\d+):(\d+):(\d+)", line)
        if m:
            wall[m[1]] = int(m[2]) * 60 + int(m[3]) + int(m[4]) / 60


def run_metrics(path, graph, w):
    episodes, legal = [], 0
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            if T(r["done"]):
                episodes.append((int(r["global_timestep"]), T(r["accepting"]) and float(r["pending_after"] or 0) == 0,
                                 float(r["episode_cost"] or 0), float(r["episode_duration"] or 0)))
    total = int(r["global_timestep"])
    window = [e for e in episodes if e[0] > 0.8 * total]
    acc = [e for e in window if e[1]]
    ex = exact[graph]
    obj = [w * c / ex["maxCost"] + (1 - w) * d / ex["maxDuration"] for _, _, c, d in acc]
    opt = ex["opt"][w]["objective"]
    recent, reach95 = [], None
    for e in episodes:
        recent = (recent + [e[1]])[-50:]
        if len(recent) == 50 and sum(recent) >= 47.5:
            reach95 = e[0]
            break
    return {"acc": 100 * len(acc) / len(window) if window else None, "n_window": len(window),
            "cost": st.mean(c for _, _, c, _ in acc) if acc else None,
            "duration": st.mean(d for _, _, _, d in acc) if acc else None,
            "objective": st.mean(obj) if obj else None, "optimum": opt,
            "gap": st.mean(obj) - opt if obj else None,
            "at_optimum": 100 * sum(abs(o - opt) < 1e-6 for o in obj) / len(obj) if obj else None,
            "reach95": reach95, "total": total}


results = []
for path in sorted(glob.glob(str(LOGS / "train_trace_exp_*.csv"))):
    m = NAME.search(path)
    if not m:
        continue
    run, prefix, graph, algo, dd, seed, a, b = m.groups()
    if (prefix, algo) not in {("AL", "maskedA2C"), ("AL", "maskedDQN"), ("AL", "tabQ"), ("SV", "masked"), ("FD", "masked")}:
        continue
    if graph == "Synth20" and not dd:
        continue
    w = float(a.replace("p", "."))
    if graph not in exact or w not in exact[graph]["opt"]:
        continue
    r = run_metrics(path, graph, w)
    r.update(run=run, graph=graph, w=w, algo=ALGO[algo], seed=int(seed), wall_min=wall.get(run))
    results.append(r)
    print("read", run, flush=True)

rng = lambda vals, d=1: "-" if not [v for v in vals if v is not None] else (
    f"{min(v for v in vals if v is not None):.{d}f}-{max(v for v in vals if v is not None):.{d}f}")
groups = defaultdict(list)
for r in results:
    groups[(r["graph"], r["w"], r["algo"])].append(r)
print()
print("graph | w | algorithm | n | optimum | accepted % | objective | gap | % at optimum | cost | duration | step 95% | wall min")
order = {"MaskablePPO (reference)": 0, "masked A2C": 1, "masked DQN": 2, "tabular Q": 3}
for key in sorted(groups, key=lambda k: (k[0], k[1], order[k[2]])):
    rs = groups[key]
    print(" | ".join([key[0], str(key[1]), key[2], str(len(rs)), f"{rs[0]['optimum']:.4f}",
                      rng([r["acc"] for r in rs]), rng([r["objective"] for r in rs], 4), rng([r["gap"] for r in rs], 4),
                      rng([r["at_optimum"] for r in rs]), rng([r["cost"] for r in rs], 0), rng([r["duration"] for r in rs], 0),
                      rng([r["reach95"] for r in rs], 0), rng([r["wall_min"] for r in rs], 1)]))
if OUT:
    OUT.write_text(json.dumps(results, indent=1))
