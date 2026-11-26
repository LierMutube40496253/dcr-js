"""A1 (FIX_FINAL_STEP) and A3 (FIX_FALSE_ACCEPT) sweeps of 26 Oct - 3 Nov 2026.

    python a1_a3_analysis.py <logs dir> expense|loanapp|synth

Window = episodes ending in the final 20% of training (as in the earlier E1 analyses).
Real acceptance = accepting with no included event pending; fake = accepting with events pending (A3).
"""
import csv, glob, re, sys, statistics as st
from collections import defaultdict, Counter

LOG, PART = sys.argv[1], sys.argv[2]
T = lambda x: str(x).strip().lower() in ("true", "1")
PAIRS = ["a0p0_b0p0", "a1p0_b0p0", "a0p0_b1p0", "a0p5_b0p5", "a2p0_b0p5", "a0p5_b2p0"]


def episodes(path):
    """All finished episodes: steps (rows) and the last row; plus the run's last timestep."""
    eps = defaultdict(list)
    maxt = 0
    with open(path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            eps[r["episode"]].append(r)
            maxt = max(maxt, int(r["global_timestep"]))
    done = [s for s in eps.values() if T(s[-1]["done"])]
    return done, maxt


def window(done, maxt):
    return [s for s in done if int(s[-1]["global_timestep"]) > 0.8 * maxt]


def real(s): return T(s[-1]["accepting"]) and float(s[-1]["pending_after"] or 0) == 0
def fake(s): return T(s[-1]["accepting"]) and float(s[-1]["pending_after"] or 0) > 0
def legal(s): return [r for r in s if T(r["action_compliant"])]


def one(pattern):
    files = glob.glob(f"{LOG}/{pattern}")
    if len(files) != 1:
        raise SystemExit(f"{pattern}: {len(files)} files")
    return files[0]


def expense():
    P1 = ("FillOutExpenseReport", "Approve", "PayOut")
    P2 = ("FillOutExpenseReport", "WithdrawExpenseReport")
    D = ("FillOutExpenseReport", "Approve", "WithdrawExpenseReport")
    print("variant pair       seed | win acc% | P1%   P2%   D%    other% | med cost  med dur | final-step reward (mean) | fake_all")
    summary = defaultdict(list)
    for variant, base in (("base ", "ExpenseReport_Diaz"), ("fixA1", "ExpenseReport_Diaz_fixA1")):
        for pair in PAIRS:
            for s in range(1, 5):
                done, maxt = episodes(one(f"train_trace_exp_{base}_s{s}_{pair}_kunlim_*.csv"))
                win = window(done, maxt)
                acc = [e for e in win if real(e)]
                tr = Counter(tuple(r["action_label"] for r in legal(e)) for e in acc)
                pct = lambda p: 100 * tr[p] / max(1, len(acc))
                p1, p2, d = pct(P1), pct(P2), pct(D)
                mc = st.median(float(e[-1]["episode_cost"]) for e in acc)
                md = st.median(float(e[-1]["episode_duration"]) for e in acc)
                fr = st.mean(float(e[-1]["reward"]) for e in acc)
                nfake = sum(1 for e in done if fake(e))
                summary[(variant, pair)].append((100 * len(acc) / len(win), p1, p2, d, mc, md))
                print(f"{variant} {pair} s{s} | {len(win):5d} {100*len(acc)/len(win):5.1f} | {p1:5.1f} {p2:5.1f} {d:5.1f} {100-p1-p2-d:5.1f} | "
                      f"{mc:7.0f} {md:7.0f} | {fr:7.2f} | {nfake}")
    print("\nMean over 4 seeds (min-max): acc% | P1% | P2% | D% | median cost | median duration")
    for pair in PAIRS:
        for variant in ("base ", "fixA1"):
            v = summary[(variant, pair)]
            cols = []
            for i in range(6):
                xs = [x[i] for x in v]
                cols.append(f"{st.mean(xs):7.1f} ({min(xs):.1f}-{max(xs):.1f})")
            print(f"{pair} {variant}: " + " | ".join(cols))


def front(P):
    return sorted(p for p in P if not any(q[0] <= p[0] and q[1] <= p[1] and q != p for q in P))


def loanapp():
    for variant, base in (("base ", "LoanApp_roles"), ("fixA1", "LoanApp_roles_fixA1")):
        print(f"\n===== {variant} ({base}) =====")
        res = {}
        last_ev = Counter()
        for s in range(1, 5):
            for pair in PAIRS:
                done, maxt = episodes(one(f"train_trace_exp_{base}_s{s}_{pair}_kunlim_*.csv"))
                win = window(done, maxt)
                acc = [e for e in win if real(e)]
                roles = defaultdict(lambda: [0, 0])
                for e in acc:
                    for r in legal(e):
                        if r["action_role"]:
                            roles[r["action_label"]][1] += 1
                            roles[r["action_label"]][0] += r["action_role"] == "Expert"
                    last_ev[e[-1]["action_label"]] += 1
                last_role = Counter(e[-1]["action_role"] for e in acc)
                pts = {(round(float(e[-1]["episode_cost"]), 1), round(float(e[-1]["episode_duration"]), 1)) for e in acc}
                res[(s, pair)] = dict(
                    pts=pts, acc=100 * len(acc) / len(win), roles=roles, last_role=last_role,
                    fake=sum(1 for e in done if fake(e)),
                    mcost=st.mean(float(e[-1]["episode_cost"]) for e in acc),
                    mdur=st.mean(float(e[-1]["episode_duration"]) for e in acc),
                    illegal=100 * sum(1 for e in done for r in e if not T(r["action_compliant"])) / sum(len(e) for e in done))
        sizes = []
        for s in range(1, 5):
            P = set().union(*[res[(s, p)]["pts"] for p in PAIRS if p != "a0p0_b0p0"])
            F = front(P)
            sizes.append(len(F))
            print(f"seed {s}: front {len(F)} pts, min-cost {F[0]}, min-dur {F[-1]}, "
                  f"accept% min {min(res[(s, p)]['acc'] for p in PAIRS):.1f}, fake accepts {sum(res[(s, p)]['fake'] for p in PAIRS)}")
        print(f"front size mean {st.mean(sizes):.2f} +/- {st.stdev(sizes):.2f}")
        mc = [res[(s, 'a1p0_b0p0')]['mcost'] for s in range(1, 5)]
        md = [res[(s, 'a0p0_b1p0')]['mdur'] for s in range(1, 5)]
        il = [res[(s, p)]['illegal'] for s in range(1, 5) for p in PAIRS]
        print(f"mean cost at (1,0): {st.mean(mc):.1f} +/- {st.stdev(mc):.1f}; mean duration at (0,1): {st.mean(md):.1f} +/- {st.stdev(md):.1f}; "
              f"illegal % all configs {st.mean(il):.2f} +/- {st.stdev(il):.2f}")
        tot = sum(last_ev.values())
        print("event that completed the case (window, all runs):", [(k, f"{100*v/tot:.1f}%") for k, v in last_ev.most_common(4)])
        print("Expert share per event, cost-focused (1,0) -> duration-focused (0,1), seeds 1-4:")
        evs = sorted(set().union(*[res[(s, p)]["roles"].keys() for s in range(1, 5) for p in ("a1p0_b0p0", "a0p0_b1p0")]))
        for ev in evs:
            def sh(s, p):
                n = res[(s, p)]["roles"].get(ev, [0, 0])
                return 100 * n[0] / n[1] if n[1] else float("nan")
            c = [sh(s, "a1p0_b0p0") for s in range(1, 5)]
            d = [sh(s, "a0p0_b1p0") for s in range(1, 5)]
            print(f"  {ev:32s} {min(c):5.1f}-{max(c):5.1f}% -> {min(d):5.1f}-{max(d):5.1f}%")
        print("Expert share of the final (accepting) step per pair, seeds 1-4:")
        for p in PAIRS:
            xs = [100 * res[(s, p)]["last_role"]["Expert"] / max(1, sum(res[(s, p)]["last_role"].values())) for s in range(1, 5)]
            print(f"  {p}: " + ", ".join(f"{x:.1f}" for x in xs))


def synth():
    print("variant            graph   seed | eps_win real% fake% | eps_all real fake | legal steps/ep win (all, real-only) | illegal% last decile | first real step")
    for n in (20, 40):
        for label, base in (("E1.2 her code", f"E1_2_Synth{n}"), ("A3 only (new)", f"E1_2_Synth{n}_fixA3"),
                            ("E1.4 PPO A2+A3", f"E1_4_Synth{n}_fixA2A3")):
            for s in range(1, 5):
                done, maxt = episodes(one(f"train_trace_exp_{base}_s{s}_a0p0_b0p0_kunlim_*.csv"))
                win = window(done, maxt)
                rw = [e for e in win if real(e)]
                fw = sum(1 for e in win if fake(e))
                ra = [e for e in done if real(e)]
                fa = sum(1 for e in done if fake(e))
                last10 = [r for e in done for r in e if int(r["global_timestep"]) > 0.9 * maxt]
                ill = 100 * sum(1 for r in last10 if not T(r["action_compliant"])) / max(1, len(last10))
                first = min((int(e[-1]["global_timestep"]) for e in ra), default=None)
                lw = st.mean(len(legal(e)) for e in win)
                lr = f"{st.mean(len(legal(e)) for e in rw):.1f}" if rw else "-"
                print(f"{label:15s} Synth{n} s{s} | {len(win):6d} {100*len(rw)/len(win):5.1f} {100*fw/len(win):5.1f} | "
                      f"{len(done):6d} {len(ra):5d} {fa:5d} | {lw:6.1f} {lr:>6s} | {ill:5.1f} | {first}")


{"expense": expense, "loanapp": loanapp, "synth": synth}[PART]()
