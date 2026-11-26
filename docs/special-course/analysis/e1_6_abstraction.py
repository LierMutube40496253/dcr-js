"""E1.6 observation abstraction (AB_) against the same runs with her observation.

    python e1_6_abstraction.py <dcr-gymnasium-agent/python/scripts/logs>

Pairs (masked PPO, new reward, w = 0.5, seeds 1-4, 100,352 steps):
  Mined 09:  AB_Mined09_masked_..._absEP  vs  SV_Mined09_masked_... (E1.8 mask variant)
  chain 40:  AB_Synth40_masked_..._defDur1_absEP  vs  PD_Synth40_masked_..._defDur1 (no partway starts)
Per run: accepted % in the final 20%, legal steps, cost and duration per accepted case in the final 20%, first
accepted case, first step where the last 50 episodes reach 90% accepted, accepted % and entropy per 10% window,
wall-clock time (sweep [OK] line).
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
GROUPS = [("Mined 09, her observation (SV_ mask)", "SV_Mined09_masked_fixA2A3D1_shapeFix_g1p0_s"),
          ("Mined 09, abstract (AB_)", "AB_Mined09_masked_fixA2A3D1_shapeFix_g1p0_absEP_s"),
          ("chain 40, her observation (PD_ none)", "PD_Synth40_masked_fixA2A3D1_shapeFix_g1p0_defDur1_s"),
          ("chain 40, abstract (AB_)", "AB_Synth40_masked_fixA2A3D1_shapeFix_g1p0_defDur1_absEP_s")]
wall = {}
for out in LOGS.glob("sweep_*.out"):
    for line in out.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"\[OK\] (\S+) \|.*duration (\d+):(\d+):(\d+)", line)
        if m:
            wall[m[1]] = int(m[2]) * 60 + int(m[3]) + int(m[4]) / 60
fmt = lambda vals, d=1: " ".join("     ." if v is None else f"{v:6.{d}f}" for v in vals)
rng = lambda vals, d=1: "-" if not [v for v in vals if v is not None] else f"{min(v for v in vals if v is not None):.{d}f}-{max(v for v in vals if v is not None):.{d}f}"


def mean_bins(rows):
    return [st.mean(v) if (v := [r[b] for r in rows if r[b] is not None]) else None for b in range(BINS)]


for title, stem in GROUPS:
    paths = sorted(p for p in glob.glob(str(LOGS / f"train_trace_exp_{stem}*.csv"))
                   if re.search(r"_s\d_a0p5_b0p5_kunlim_\d{8}T\d{6}\.csv$", p) and ("absEP" in stem) == ("absEP" in p))
    res = []
    for p in paths:
        run = re.match(r"train_trace_exp_(.*)_\d{8}T\d{6}\.csv", Path(p).name).group(1)
        eps, legal = [], 0
        with open(p, newline="", encoding="utf-8", errors="replace") as fh:
            for r in csv.DictReader(fh):
                legal += T(r["action_compliant"])
                if T(r["done"]):
                    eps.append((int(r["global_timestep"]), T(r["accepting"]) and float(r["pending_after"] or 0) == 0, legal,
                                float(r["episode_cost"] or 0), float(r["episode_duration"] or 0)))
                    legal = 0
        total = int(r["global_timestep"])
        final = [e for e in eps if e[0] > 0.8 * total]
        acc_final = [e for e in final if e[1]]
        bins = [[0, 0] for _ in range(BINS)]
        for e in eps:
            b = min(BINS - 1, (e[0] - 1) * BINS // total)
            bins[b][1] += 1
            bins[b][0] += e[1]
        recent, reach90 = [], None
        for e in eps:
            recent = (recent + [e[1]])[-50:]
            if len(recent) == 50 and sum(recent) >= 45:
                reach90 = e[0]
                break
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
        res.append({"seed": int(re.search(r"_s(\d)_", run)[1]),
                    "final": 100 * len(acc_final) / len(final) if final else None, "n_final": len(final),
                    "steps": st.mean(e[2] for e in acc_final) if acc_final else None,
                    "min_steps": min((e[2] for e in eps if e[1]), default=None),
                    "cost": st.mean(e[3] for e in acc_final) if acc_final else None,
                    "duration": st.mean(e[4] for e in acc_final) if acc_final else None,
                    "first": next((e[0] for e in eps if e[1]), None), "reach90": reach90,
                    "acc": [100 * a / n if n else None for a, n in bins],
                    "ent": [st.mean(v) if v else None for v in ent], "wall": wall.get(run)})
    print(f"== {title} ({len(res)} seeds)")
    print("  final 20% accepted, per seed:", [(r["seed"], None if r["final"] is None else round(r["final"], 1), r["n_final"]) for r in res])
    print("  steps per accepted case (final 20%):", rng([r["steps"] for r in res]), " shortest ever:", [r["min_steps"] for r in res])
    print("  cost:", rng([r["cost"] for r in res], 0), " duration:", rng([r["duration"] for r in res], 0))
    print("  first accepted:", [r["first"] for r in res], " 90% reached:", [r["reach90"] for r in res], " wall min:", rng([r["wall"] for r in res]))
    print("  accepted %   ", fmt(mean_bins([r["acc"] for r in res])))
    print("  entropy      ", fmt(mean_bins([r["ent"] for r in res]), 2))
