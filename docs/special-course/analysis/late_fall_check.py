"""Late-fall check on the earlier new-reward runs (no new runs): per 10% of training, acceptance, legal
steps, cost and duration per accepted case, and policy entropy, for w = 0, 0.5, 1.

    python late_fall_check.py <dcr-gymnasium-agent/python/scripts/logs>

Accepted = last step of the episode accepting with 0 pending. Every episode starts at the initial marking.
"""
import csv
import glob
import re
import statistics as st
import sys
from pathlib import Path

LOGS = Path(sys.argv[1])
T = lambda x: str(x).strip().lower() in ("true", "1")
BINS = 10
FAMILIES = [
    ("Expense, PPO", "ExpenseReport_Diaz_fixA2A3_shapeFix_g1p0"),
    ("LoanApp, PPO", "LoanApp_roles_fixA2A3_shapeFix_g1p0"),
    ("Mined 05, PPO", "RW_Mined05_fixA2A3_shapeFix_g1p0"),
    ("Mined 09, masked", "RW_Mined09_masked_fixA2A3_shapeFix_g1p0"),
]
WEIGHTS = [("w = 0", "a0p0_b1p0"), ("w = 0.5", "a0p5_b0p5"), ("w = 1", "a1p0_b0p0")]


def fmt(values, digits=1):
    return " ".join("     ." if v is None else f"{v:6.{digits}f}" for v in values)


def mean_bins(rows):
    return [st.mean(v) if (v := [r[b] for r in rows if r[b] is not None]) else None for b in range(BINS)]


def one_run(path, run):
    acc = [[0, 0] for _ in range(BINS)]
    steps, cost, dur = ([[] for _ in range(BINS)] for _ in range(3))
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8", errors="replace")))
    total = int(rows[-1]["global_timestep"])
    legal = 0
    for r in rows:
        legal += T(r["action_compliant"])
        if T(r["done"]):
            b = min(BINS - 1, (int(r["global_timestep"]) - 1) * BINS // total)
            ok = T(r["accepting"]) and float(r["pending_after"] or 0) == 0
            acc[b][1] += 1
            acc[b][0] += ok
            if ok:
                steps[b].append(legal)
                cost[b].append(float(r["episode_cost"] or 0))
                dur[b].append(float(r["episode_duration"] or 0))
            legal = 0
    ent = [[] for _ in range(BINS)]
    pending = {}
    for line in (LOGS / f"run_{run}.log").read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\|\s+(entropy_loss|n_updates)\s+\|\s+(-?[\d.e+-]+)", line)
        if m:
            pending[m[1]] = float(m[2])
            if m[1] == "n_updates" and "entropy_loss" in pending:
                t = (pending["n_updates"] / 10 + 1) * 2048
                ent[min(BINS - 1, int((t - 1) * BINS // total))].append(-pending["entropy_loss"])
                pending = {}
    avg = lambda v: st.mean(v) if v else None
    return ([100 * a / n if n else None for a, n in acc], [avg(v) for v in steps], [avg(v) for v in cost],
            [avg(v) for v in dur], [avg(v) for v in ent], [n for _, n in acc])


for title, stem in FAMILIES:
    for wname, wtag in WEIGHTS:
        paths = sorted(p for p in glob.glob(str(LOGS / f"train_trace_exp_{stem}_s*_{wtag}_kunlim_*.csv")))
        if not paths:
            continue
        res = []
        for p in paths:
            run = re.match(r"train_trace_exp_(.*)_\d{8}T\d{6}\.csv", Path(p).name).group(1)
            res.append(one_run(p, run))
        print(f"== {title}, {wname} ({len(res)} seeds)")
        names = ("accepted %", "legal steps", "cost", "duration", "entropy", "episodes")
        for i, name in enumerate(names):
            digits = 2 if name == "entropy" else (0 if name in ("cost", "duration", "episodes") else 1)
            print(f"  {name:12s}", fmt(mean_bins([r[i] for r in res]), digits))
        print("  accepted % per seed, last 3 windows:", [[None if v is None else round(v, 1) for v in r[0][7:]] for r in res])
        print("  steps per seed, last 3 windows:     ", [[None if v is None else round(v, 1) for v in r[1][7:]] for r in res])
