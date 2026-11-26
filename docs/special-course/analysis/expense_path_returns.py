"""Return of each Expense Report path per variant (episodes in the final 20% with no blocked step).
    python expense_path_returns.py <logs dir>"""
import csv, glob, sys, statistics as st
from collections import defaultdict
LOG = sys.argv[1]
T = lambda x: str(x).strip().lower() in ("true", "1")
PATHS = {("FillOutExpenseReport", "Approve", "PayOut"): "P1 (cost 50)",
         ("FillOutExpenseReport", "WithdrawExpenseReport"): "P2 (cost 710)",
         ("FillOutExpenseReport", "Approve", "WithdrawExpenseReport"): "D (cost 735)"}
print("variant pair      path          | n      | return  | discounted (0.99) | rewards per step")
for variant, base in (("base ", "ExpenseReport_Diaz"), ("fixA1", "ExpenseReport_Diaz_fixA1")):
    for pair in ("a0p0_b0p0", "a1p0_b0p0", "a2p0_b0p5", "a0p0_b1p0"):
        res = defaultdict(list)
        for s in range(1, 5):
            f = glob.glob(f"{LOG}/train_trace_exp_{base}_s{s}_{pair}_kunlim_*.csv")[0]
            eps = defaultdict(list); maxt = 0
            for r in csv.DictReader(open(f, newline="", encoding="utf-8")):
                eps[r["episode"]].append(r); maxt = max(maxt, int(r["global_timestep"]))
            for e in eps.values():
                if not T(e[-1]["done"]) or int(e[-1]["global_timestep"]) <= 0.8 * maxt: continue
                if not all(T(r["action_compliant"]) for r in e): continue
                key = tuple(r["action_label"] for r in e)
                if key in PATHS: res[key].append([float(r["reward"]) for r in e])
        for key, name in PATHS.items():
            rs = res.get(key)
            if not rs: print(f"{variant} {pair} {name:13s} | {0:6d} |"); continue
            ret = st.mean(sum(x) for x in rs); disc = st.mean(sum(x * 0.99**i for i, x in enumerate(xs)) for xs in rs)
            per = [round(st.mean(xs[i] for xs in rs), 2) for i in range(len(key))]
            print(f"{variant} {pair} {name:13s} | {len(rs):6d} | {ret:7.2f} | {disc:7.2f} | {per}")
