"""E1.4b chain 60/80 (prefix PS_, --default-duration 1, masked, w = 0.5, 300,000 steps): trace vs none.

    python e1_4b_chain6080.py <dcr-gymnasium-agent/python/scripts/logs>

Episodes from the initial marking only (start_type initial, or every episode without partway starts).
Per 10% of training: accepted %, legal steps per accepted case, policy entropy (run log), episodes.
Per run: accepted % in the final 20%, first accepted case, first step where the last 50 initial episodes
reach 50% and 90%, and for trace runs the frontier: moves, moves forward, final j, step at which j reached 0,
stages passed ((start - lowest j) / step).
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
GROUPS = [("chain 60, none", "PS_Synth60_masked_fixA2A3D1_shapeFix_g1p0_defDur1_s", None),
          ("chain 60, trace (55 events, step 3)", "PS_Synth60_masked_fixA2A3D1_shapeFix_g1p0_defDur1_psTraceStep3_s", 3),
          ("chain 80, none", "PS_Synth80_masked_fixA2A3D1_shapeFix_g1p0_defDur1_s", None),
          ("chain 80, trace (77 events, step 4)", "PS_Synth80_masked_fixA2A3D1_shapeFix_g1p0_defDur1_psTraceStep4_s", 4),
          ("retry: chain 60, trace, step 1, time limit 3", "PT_Synth60_masked_fixA2A3D1_shapeFix_g1p0_defDur1_psTraceTL3_s", 1),
          ("retry: chain 80, trace, step 1, time limit 3", "PT_Synth80_masked_fixA2A3D1_shapeFix_g1p0_defDur1_psTraceTL3_s", 1)]
ONLY = sys.argv[2] if len(sys.argv) > 2 else ""
GROUPS = [g for g in GROUPS if ONLY in g[0]]
fmt = lambda vals, d=1: " ".join("     ." if v is None else f"{v:6.{d}f}" for v in vals)


def mean_bins(rows):
    return [st.mean(v) if (v := [r[b] for r in rows if r[b] is not None]) else None for b in range(BINS)]


def one_run(path, run):
    initial, cur, legal = [], None, 0
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            if cur is None:
                cur, legal = (r.get("start_type") or "initial"), 0
            legal += T(r["action_compliant"])
            if T(r["done"]):
                if cur == "initial":
                    initial.append((int(r["global_timestep"]), T(r["accepting"]) and float(r["pending_after"] or 0) == 0,
                                    legal, T(r.get("dead_end", ""))))
                cur = None
    total = int(r["global_timestep"])
    acc, steps = [[0, 0] for _ in range(BINS)], [[] for _ in range(BINS)]
    for end, ok, n, _ in initial:
        b = min(BINS - 1, (end - 1) * BINS // total)
        acc[b][1] += 1
        acc[b][0] += ok
        if ok:
            steps[b].append(n)
    final = [e for e in initial if e[0] > 0.8 * total]
    reach = {}
    for level in (50, 90):
        recent, reach[level] = [], None
        for end, ok, _, _ in initial:
            recent = (recent + [ok])[-50:]
            if len(recent) == 50 and 100 * sum(recent) / 50 >= level:
                reach[level] = end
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
    return {"acc": [100 * a / n if n else None for a, n in acc], "steps": [st.mean(v) if v else None for v in steps],
            "eps": [n for _, n in acc], "ent": [st.mean(v) if v else None for v in ent],
            "final": (100 * sum(e[1] for e in final) / len(final) if final else None, len(final)),
            "first": next((e[0] for e in initial if e[1]), None), "reach": reach,
            "dead": sum(e[3] for e in initial), "total": total}


def frontier(run, step):
    files = glob.glob(glob.escape(str(LOGS / f"partway_frontier_exp_{run}_")) + "*.csv")
    rows = list(csv.DictReader(open(files[0], newline="")))
    start = int(rows[0]["j_new"])
    moves = [(int(r["global_timestep"]), int(r["j_old"]), int(r["j_new"])) for r in rows[1:]]
    lowest = min([start] + [m[2] for m in moves])
    return {"start": start, "moves": len(moves), "forward": sum(m[2] > m[1] for m in moves), "final_j": int(rows[-1]["j_new"]),
            "lowest_j": lowest, "j0": next((m[0] for m in moves if m[2] == 0), None),
            "stages": (start - lowest + step - 1) // step if step else None,
            "first_moves": [m[0] for m in moves[:3]], "last_move": moves[-1][0] if moves else None}


for title, stem, step in GROUPS:
    paths = sorted(p for p in glob.glob(str(LOGS / f"train_trace_exp_{stem}*.csv")) if re.search(r"_s\d_a", p))
    results = []
    for p in paths:
        run = re.match(r"train_trace_exp_(.*)_\d{8}T\d{6}\.csv", Path(p).name).group(1)
        r = one_run(p, run)
        r["seed"] = int(re.search(r"_s(\d)_", run).group(1))
        if step:
            r["frontier"] = frontier(run, step)
        results.append(r)
    print(f"== {title} ({len(results)} seeds, {results[0]['total']} steps each)")
    print("  final 20% accepted % (initial episodes):", [(r["seed"], None if r["final"][0] is None else round(r["final"][0], 1), r["final"][1]) for r in results])
    print("  first accepted:", [r["first"] for r in results], " 50%:", [r["reach"][50] for r in results], " 90%:", [r["reach"][90] for r in results],
          " dead ends:", [r["dead"] for r in results])
    print("  accepted %   ", fmt(mean_bins([r["acc"] for r in results])))
    for r in results:
        print(f"    seed {r['seed']}     ", fmt(r["acc"]))
    print("  legal steps  ", fmt(mean_bins([r["steps"] for r in results])))
    print("  entropy      ", fmt(mean_bins([r["ent"] for r in results]), 2))
    print("  episodes     ", fmt(mean_bins([r["eps"] for r in results]), 0))
    if step:
        for r in results:
            print(f"    seed {r['seed']} frontier: {r['frontier']}")
