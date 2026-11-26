"""E1.4b partway starts: per-run measures from the PS_ logs (seeds 1-4, 100,352 steps, w = 0.5).

    python e1_4b_partway.py <dcr-gymnasium-agent/python/scripts/logs> [out.json]

Results use the episodes with start_type = initial; a run with no partway starts has only those.
Accepted = last step of the episode accepting with 0 pending. Windows are by the step an episode ends.
"""
import csv
import glob
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

LOGS = Path(sys.argv[1])
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else None
TRACES = {"20": "Act_Event_1 Act_Event_17 Act_Event_2 Act_Event_11 Act_Event_12".split(),
          "40": "Act_Event_1 Act_Event_2 Act_Event_3 Act_Event_4 Act_Event_5".split()}
NAME = re.compile(r"train_trace_exp_((P[SD])_Synth(\d+)_(masked_)?fixA2A3D1_shapeFix_g1p0(?:_defDur1)?(?:_ps(Random|Trace))?_s(\d)_a0p5_b0p5_kunlim)_")
T = lambda x: str(x).strip().lower() in ("true", "1")
BINS = 10


def read_episodes(path):
    episodes, cur, illegal_rows = [], None, 0
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            if cur is None:
                cur = {"seq": [], "rows": 0, "legal": 0, "start_type": r.get("start_type") or "initial",
                       "prefix_len": int(r.get("prefix_len") or 0), "j": r.get("partway_j")}
            cur["rows"] += 1
            illegal_rows += not T(r["action_compliant"])
            if T(r["action_compliant"]):
                cur["legal"] += 1
                cur["seq"].append(r["action_label"])
            if T(r["done"]):
                cur.update(end=int(r["global_timestep"]), accepting=T(r["accepting"]),
                           pending=float(r["pending_after"] or 0), dead=T(r.get("dead_end", "")),
                           limit=T(r["max_step_reached"]), cost=float(r["episode_cost"] or 0),
                           duration=float(r["episode_duration"] or 0))
                episodes.append(cur)
                cur = None
    return episodes, int(r["global_timestep"]), illegal_rows


def frontier(run):
    files = glob.glob(glob.escape(str(LOGS / f"partway_frontier_exp_{run}_")) + "*.csv")
    if not files:
        return None
    with open(files[0], newline="") as fh:
        rows = list(csv.DictReader(fh))
    moves = rows[1:]
    return {"moves": [(int(m["global_timestep"]), int(m["j_old"]), int(m["j_new"])) for m in moves],
            "forward": sum(int(m["j_new"]) > int(m["j_old"]) for m in moves),
            "final_j": int(rows[-1]["j_new"]),
            "j0_step": next((int(m["global_timestep"]) for m in moves if int(m["j_new"]) == 0), None)}


def rate(eps):
    return 100 * sum(e["ok"] for e in eps) / len(eps) if eps else None


def in_order(demo, seq):
    it = iter(seq)
    return all(event in it for event in demo)


def kind(seq, demo):
    """exact demonstration / demonstration in order with extra events / all its events, other order / not all"""
    if seq == demo:
        return "exact"
    if in_order(demo, seq):
        return "extras"
    return "reordered" if set(demo) <= set(seq) else "other"


results = []
for path in sorted(glob.glob(str(LOGS / "train_trace_exp_P[SD]_Synth*.csv"))):
    m = NAME.search(path)
    if not m:
        continue
    run, prefix, chain, masked, mode, seed = m.groups()
    if chain not in TRACES:
        continue
    eps, total, illegal = read_episodes(path)
    for e in eps:
        e["ok"] = e["accepting"] and e["pending"] == 0
    initial = [e for e in eps if e["start_type"] == "initial"]
    partway = [e for e in eps if e["start_type"] != "initial"]
    window = [e for e in initial if e["end"] > 0.8 * total]
    accepted = [e for e in initial if e["ok"]]
    accepted_window = [e for e in window if e["ok"]]
    bins = [rate([e for e in initial if min(BINS - 1, (e["end"] - 1) * BINS // total) == b]) for b in range(BINS)]
    bin_counts = [sum(min(BINS - 1, (e["end"] - 1) * BINS // total) == b for e in initial) for b in range(BINS)]
    # first step where the last 50 initial episodes reach 50% and 90% accepted
    reach = {}
    for level in (50, 90):
        recent = []
        for e in initial:
            recent = (recent + [e["ok"]])[-50:]
            if len(recent) == 50 and 100 * sum(recent) / 50 >= level:
                reach[level] = e["end"]
                break
        else:
            reach[level] = None
    seqs = Counter(" ".join(e["seq"]) for e in accepted)
    seqs_window = Counter(" ".join(e["seq"]) for e in accepted_window)
    demo = " ".join(TRACES[chain])
    pw_window = [e for e in partway if e["end"] > 0.8 * total]
    by_prefix = defaultdict(list)
    for e in pw_window:
        by_prefix[e["prefix_len"]].append(e)
    # partway successes: does the agent's suffix follow the demonstration?
    pw_ok = [e for e in partway if e["ok"]]
    suffix_same = sum(e["seq"] == TRACES[chain][e["prefix_len"]:] for e in pw_ok) if mode == "Trace" else None
    results.append({
        "run": run, "chain": f"{chain} {prefix}", "algo": "masked" if masked else "ppo", "mode": (mode or "none").lower(), "seed": int(seed),
        "steps": total, "episodes": len(eps), "illegal_attempts": illegal,
        "initial_eps": len(initial), "partway_eps": len(partway),
        "initial_step_share": 100 * sum(e["rows"] for e in initial) / max(1, sum(e["rows"] for e in eps)),
        "acc_all": len(accepted), "first_acc": min((e["end"] for e in accepted), default=None),
        "final20_rate": rate(window), "final20_n": len(window), "final20_acc": len(accepted_window),
        "bins": bins, "bin_counts": bin_counts, "reach50": reach[50], "reach90": reach[90],
        "fake": sum(e["accepting"] and e["pending"] > 0 for e in eps),
        "dead_ends": sum(e["dead"] for e in eps), "dead_initial": sum(e["dead"] for e in initial),
        "limit_initial": sum(e["limit"] for e in initial),
        "cost_max": max((e["cost"] for e in eps if e["ok"]), default=None),
        "duration_max": max((e["duration"] for e in eps if e["ok"]), default=None),
        "len_mean_final20": st.mean(e["legal"] for e in accepted_window) if accepted_window else None,
        "len_min": min((e["legal"] for e in accepted), default=None),
        "len_min_final20": min((e["legal"] for e in accepted_window), default=None),
        "kinds_all": dict(Counter(kind(e["seq"], TRACES[chain]) for e in accepted)),
        "kinds_final20": dict(Counter(kind(e["seq"], TRACES[chain]) for e in accepted_window)),
        "other_examples": [s for s, _ in Counter(" ".join(e["seq"]) for e in accepted
                                                 if kind(e["seq"], TRACES[chain]) == "other" and len(e["seq"]) <= 12).most_common(3)],
        "len5_distinct": sorted({" ".join(e["seq"]) for e in accepted if len(e["seq"]) == 5}),
        "distinct_seqs": len(seqs), "distinct_seqs_final20": len(seqs_window), "demo_count": seqs[demo],
        "demo_count_final20": seqs_window[demo], "top_final20": seqs_window.most_common(3),
        "distinct_events_accepted": sorted({a for e in accepted for a in e["seq"]}, key=lambda s: int(s.rsplit("_", 1)[1])),
        "partway_final20_rate": rate(pw_window),
        "partway_by_prefix_final20": {k: (round(rate(v), 1), len(v)) for k, v in sorted(by_prefix.items())},
        "partway_ok": len(pw_ok), "partway_suffix_same_as_demo": suffix_same,
        "prefix_mean": st.mean(e["prefix_len"] for e in partway) if partway else None,
        "frontier": frontier(run),
    })
    print(run, "read", flush=True)

GROUPS = sorted({(r["chain"], r["algo"], r["mode"]) for r in results})
print()
for g in GROUPS:
    rs = [r for r in results if (r["chain"], r["algo"], r["mode"]) == g]
    print("==", "chain " + g[0], g[1], g[2])
    print(" final 20% accepted, by seed:", [None if r["final20_rate"] is None else round(r["final20_rate"], 1) for r in rs],
          "n:", [r["final20_n"] for r in rs])
    print(" accepted from initial, whole run:", [r["acc_all"] for r in rs], "of", [r["initial_eps"] for r in rs])
    print(" first accepted step:", [r["first_acc"] for r in rs], " reach50:", [r["reach50"] for r in rs], " reach90:", [r["reach90"] for r in rs])
    print(" bins mean:", [None if not [r["bins"][b] for r in rs if r["bins"][b] is not None] else round(st.mean(r["bins"][b] for r in rs if r["bins"][b] is not None), 1) for b in range(BINS)])
    print(" initial eps per bin, mean:", [round(st.mean(r["bin_counts"][b] for r in rs)) for b in range(BINS)])
    print(" fake", [r["fake"] for r in rs], "dead", [r["dead_ends"] for r in rs], "illegal", [r["illegal_attempts"] for r in rs], "limit@initial", [r["limit_initial"] for r in rs])
    print(" episodes", [r["episodes"] for r in rs], "initial step share %", [round(r["initial_step_share"]) for r in rs])
    print(" cost max", [r["cost_max"] for r in rs], "duration max", [r["duration_max"] for r in rs])
    print(" len mean final20", [None if r["len_mean_final20"] is None else round(r["len_mean_final20"], 1) for r in rs], "min all", [r["len_min"] for r in rs])
    print(" distinct seqs", [r["distinct_seqs"] for r in rs], "final20", [r["distinct_seqs_final20"] for r in rs], "demo", [r["demo_count"] for r in rs], "demo final20", [r["demo_count_final20"] for r in rs])
    for r in rs:
        print(f"   s{r['seed']} kinds all:", r["kinds_all"], " final20:", r["kinds_final20"], " other:", r["other_examples"])
        print(f"      length-5 traces ({len(r['len5_distinct'])}):", [s.replace("Act_Event_", "") for s in r["len5_distinct"]][:12])
    if g[2] != "none":
        print(" partway final20 rate", [None if r["partway_final20_rate"] is None else round(r["partway_final20_rate"], 1) for r in rs], "prefix mean", [round(r["prefix_mean"], 2) for r in rs])
        for r in rs:
            print(f"   s{r['seed']} by prefix:", r["partway_by_prefix_final20"], "ok", r["partway_ok"], "suffix=demo", r["partway_suffix_same_as_demo"])
    if g[2] == "trace":
        for r in rs:
            print(f"   s{r['seed']} frontier:", r["frontier"])
if OUT:
    OUT.write_text(json.dumps(results, indent=1))
