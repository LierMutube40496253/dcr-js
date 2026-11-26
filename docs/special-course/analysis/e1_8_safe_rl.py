"""E1.8 safe-RL variants: per-run metrics from the SV_ logs (seeds 1-4, 100,352 steps).

    python e1_8_safe_rl.py <dcr-gymnasium-agent/python/scripts/logs> [out.json]

Per run, over all of training and over the final 20% (episodes ending after 80% of the steps):
violations per episode (executed forbidden events, intercepted_reason == "violation"), share of
episodes with at least one violation, blocked attempts per episode (shield), acceptance (0 pending at
the end), compliant acceptance (accepted and no violation in the whole episode), cost and duration of
compliant accepted cases. Per 10% window: share of episodes with a violation, acceptance, compliant
acceptance, and lambda (Lagrangian runs: the value in force at the end of the window).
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
T = lambda x: str(x).strip().lower() in ("true", "1")
BINS = 10
NAME = re.compile(r"train_trace_exp_(SV_(Expense|LoanApp|Mined05|Mined09)(_masked)?_fixA2A3D1_shapeFix_g1p0"
                  r"(_shieldOff_violFix(_lagI1L3)?)?_s(\d)_a([\dp]+)_b([\dp]+)_kunlim)_")


def variant(masked, off, lag):
    return "mask" if masked else ("lagrange" if lag else "penalty") if off else "shield"


def run_metrics(path):
    episodes, cur = [], None
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            if cur is None:
                cur = {"viol": 0, "blocked": 0}
            reason = r["intercepted_reason"]
            cur["viol"] += reason == "violation"
            cur["blocked"] += reason == "dcr_illegal"
            if T(r["done"]):
                cur.update(end=int(r["global_timestep"]),
                           ok=T(r["accepting"]) and float(r["pending_after"] or 0) == 0,
                           cost=float(r["episode_cost"] or 0), duration=float(r["episode_duration"] or 0))
                episodes.append(cur)
                cur = None
    total = int(r["global_timestep"])
    pct = lambda eps, f: 100 * sum(f(e) for e in eps) / len(eps) if eps else None
    per_ep = lambda eps, k: sum(e[k] for e in eps) / len(eps) if eps else None

    def summary(eps):
        compliant = [e for e in eps if e["ok"] and e["viol"] == 0]
        return {"episodes": len(eps), "viol_per_ep": per_ep(eps, "viol"), "blocked_per_ep": per_ep(eps, "blocked"),
                "pct_violating": pct(eps, lambda e: e["viol"] > 0), "acc": pct(eps, lambda e: e["ok"]),
                "compliant_acc": pct(eps, lambda e: e["ok"] and e["viol"] == 0),
                "cost": st.mean(e["cost"] for e in compliant) if compliant else None,
                "duration": st.mean(e["duration"] for e in compliant) if compliant else None}

    bins = [[] for _ in range(BINS)]
    for e in episodes:
        bins[min(BINS - 1, (e["end"] - 1) * BINS // total)].append(e)
    return total, summary(episodes), summary([e for e in episodes if e["end"] > 0.8 * total]), \
        [{"pct_violating": pct(b, lambda e: e["viol"] > 0), "acc": pct(b, lambda e: e["ok"]),
          "compliant_acc": pct(b, lambda e: e["ok"] and e["viol"] == 0), "episodes": len(b)} for b in bins]


def lambdas(run, total):
    files = glob.glob(glob.escape(str(LOGS / f"lagrange_exp_{run}_")) + "*.csv")
    if not files:
        return None, None
    rows = [(int(r["global_timestep"]), float(r["lambda"])) for r in csv.DictReader(open(files[0], newline=""))]
    per_bin = []
    for b in range(1, BINS + 1):
        in_force = [lam for t, lam in rows if t <= b * total / BINS]
        per_bin.append(in_force[-1])
    first100 = next((t for t, lam in rows if lam >= 100), None)
    return per_bin, {"final": rows[-1][1], "first_above_100": first100}


results = []
for path in sorted(glob.glob(str(LOGS / "train_trace_exp_SV_*.csv"))):
    m = NAME.search(path)
    if not m:
        continue
    run, graph, masked, off, lag, seed, a, b = m.groups()
    total, whole, final, bins = run_metrics(path)
    lam_bins, lam = lambdas(run, total)
    results.append({"run": run, "graph": graph, "w": float(a.replace("p", ".")), "variant": variant(masked, off, lag),
                    "seed": int(seed), "whole": whole, "final20": final, "bins": bins,
                    "lambda_bins": lam_bins, "lambda": lam})
    print("read", run, flush=True)

fmt = lambda v, d=1: "-" if v is None else f"{v:.{d}f}"
rng = lambda vals, d=1: "-" if not [v for v in vals if v is not None] else (
    f"{fmt(min(v for v in vals if v is not None), d)}-{fmt(max(v for v in vals if v is not None), d)}")
print()
order = {"shield": 0, "mask": 1, "penalty": 2, "lagrange": 3}
groups = defaultdict(list)
for r in results:
    groups[(r["graph"], r["w"], r["variant"])].append(r)
print("graph | w | variant | n | viol/ep all | viol/ep final | %viol final | acc final | compliant final | cost | duration | blocked/ep final | final lambda")
for key in sorted(groups, key=lambda k: (k[0], k[1], order[k[2]])):
    rs = groups[key]
    f = [r["final20"] for r in rs]
    print(" | ".join([key[0], str(key[1]), key[2], str(len(rs)), rng([r["whole"]["viol_per_ep"] for r in rs], 3),
                      rng([x["viol_per_ep"] for x in f], 3), rng([x["pct_violating"] for x in f]),
                      rng([x["acc"] for x in f]), rng([x["compliant_acc"] for x in f]), rng([x["cost"] for x in f], 0),
                      rng([x["duration"] for x in f], 0), rng([x["blocked_per_ep"] for x in f], 2),
                      rng([r["lambda"]["final"] for r in rs if r["lambda"]], 1)]))
print()
print("per 10% window, mean of seeds: share of episodes with a violation / compliant acceptance / lambda")
for key in sorted(groups, key=lambda k: (k[0], k[1], order[k[2]])):
    if key[2] not in ("penalty", "lagrange"):
        continue
    rs = groups[key]
    mean = lambda vals: None if not [v for v in vals if v is not None] else st.mean(v for v in vals if v is not None)
    viol = [mean([r["bins"][b]["pct_violating"] for r in rs]) for b in range(BINS)]
    comp = [mean([r["bins"][b]["compliant_acc"] for r in rs]) for b in range(BINS)]
    print(f"{key[0]} w={key[1]} {key[2]}: %viol {' '.join(fmt(v, 0) for v in viol)}")
    print(f"{' ' * len(key[0])}            compliant {' '.join(fmt(v, 0) for v in comp)}")
    if key[2] == "lagrange":
        lam = [mean([r["lambda_bins"][b] for r in rs]) for b in range(BINS)]
        print(f"{' ' * len(key[0])}            lambda {' '.join(fmt(v, 1) for v in lam)}"
              f"   first above 100 at {[r['lambda']['first_above_100'] for r in rs]}")
if OUT:
    OUT.write_text(json.dumps(results, indent=1))
