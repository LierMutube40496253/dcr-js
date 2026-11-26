import csv, glob, re, sys
from collections import defaultdict, Counter
T = lambda x: str(x).strip().lower() in ("true", "1")
last_ev = Counter(); fa_win = 0; n = 0
for f in sorted(glob.glob(f"{sys.argv[1]}/train_trace_exp_LoanApp_roles_s*_kunlim_*.csv")):
    rows = list(csv.DictReader(open(f, newline="", encoding="utf-8")))
    cut = 0.8 * max(int(r["global_timestep"]) for r in rows)
    eps = defaultdict(list)
    for r in rows: eps[r["episode"]].append(r)
    for st in eps.values():
        L = st[-1]
        if not T(L["done"]) or int(L["global_timestep"]) <= cut or not T(L["accepting"]): continue
        n += 1; last_ev[L["action_label"]] += 1
        if float(L["pending_after"] or 0) > 0: fa_win += 1
print("accepting episodes in final 20% (all 24 runs):", n, " false accepts among them:", fa_win)
print("event that completed the process:", last_ev.most_common())
