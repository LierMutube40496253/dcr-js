import csv, glob, os, re, statistics as st
from collections import OrderedDict
LOG = os.path.expanduser("~/mnt/SpecialCourse/dcr-js/dcr-gymnasium-agent/python/scripts/logs")
P1 = ("FillOutExpenseReport","Approve","PayOut"); P2 = ("FillOutExpenseReport","WithdrawExpenseReport"); D = ("FillOutExpenseReport","Approve","WithdrawExpenseReport")
def T(x): return str(x).strip().lower() in ("true","1")
print("run       | eps_win acc% | P1%  P2%  D%  other% | med_cost med_dur | illegal%_all  zeroIllegalEp%_win | falseAcc_all falseAcc_win | maxlen_win")
for f in sorted(glob.glob(f"{LOG}/train_trace_exp_ExpenseReport_Diaz_s1_*.csv")):
    tag = re.search(r"_a([\dp]+)_b([\dp]+)_", f).groups()
    eps = OrderedDict(); total = 0; illegal = 0; maxt = 0
    with open(f, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            total += 1; t = int(r["global_timestep"]); maxt = max(maxt, t)
            comp = T(r["action_compliant"]); illegal += (not comp)
            e = eps.setdefault(r["episode"], {"trace": [], "ill": 0, "end": None, "last": None})
            if comp: e["trace"].append(r["action_label"])
            else: e["ill"] += 1
            if T(r["done"]): e["end"] = t; e["last"] = r
    cut = 0.8 * maxt
    done = [e for e in eps.values() if e["last"] is not None]
    win = [e for e in done if e["end"] > cut]
    acc = [e for e in win if T(e["last"]["accepting"])]
    false_all = sum(1 for e in done if T(e["last"]["accepting"]) and int(float(e["last"]["pending_after"] or 0)) > 0)
    false_win = sum(1 for e in acc if int(float(e["last"]["pending_after"] or 0)) > 0)
    def pct(seq): return 100 * sum(1 for e in acc if tuple(e["trace"]) == seq) / max(1, len(acc))
    p1, p2, d = pct(P1), pct(P2), pct(D)
    mc = st.median(float(e["last"]["episode_cost"]) for e in acc) if acc else float("nan")
    md = st.median(float(e["last"]["episode_duration"]) for e in acc) if acc else float("nan")
    zero = 100 * sum(1 for e in win if e["ill"] == 0) / max(1, len(win))
    ml = max(len(e["trace"]) + e["ill"] for e in win) if win else 0
    print(f"a{tag[0]} e{tag[1]} | {len(win):6d} {100*len(acc)/max(1,len(win)):5.1f} | {p1:4.1f} {p2:4.1f} {d:4.1f} {100-p1-p2-d:5.1f} | {mc:7.0f} {md:7.0f} | {100*illegal/total:6.2f} {zero:6.1f} | {false_all:5d} {false_win:5d} | {ml}")
