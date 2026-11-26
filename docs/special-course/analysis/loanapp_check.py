import csv, glob, re, sys
from collections import defaultdict
LOG = sys.argv[1]
T = lambda x: str(x).strip().lower() in ("true", "1")
res = {}
for f in sorted(glob.glob(f"{LOG}/train_trace_exp_LoanApp_roles_s*_kunlim_*.csv")):
    s, a, b = re.search(r"_s(\d)_a([\dp]+)_b([\dp]+)_", f).groups()
    rows = list(csv.DictReader(open(f, newline="", encoding="utf-8")))
    maxt = max(int(r["global_timestep"]) for r in rows); cut = 0.8 * maxt
    eps = defaultdict(lambda: {"steps": [], "last": None})
    for r in rows:
        e = eps[r["episode"]]; e["steps"].append(r)
        if T(r["done"]): e["last"] = r
    win = [e for e in eps.values() if e["last"] and int(e["last"]["global_timestep"]) > cut]
    acc = [e for e in win if T(e["last"]["accepting"])]
    false_all = sum(1 for e in eps.values() if e["last"] and T(e["last"]["accepting"]) and float(e["last"]["pending_after"] or 0) > 0)
    maxlegal = max(sum(1 for r in e["steps"] if T(r["action_compliant"])) for e in eps.values())
    roles = defaultdict(lambda: [0, 0])
    for e in acc:
        for r in e["steps"]:
            if T(r["action_compliant"]) and r["action_role"]:
                roles[r["action_label"]][1] += 1; roles[r["action_label"]][0] += r["action_role"] == "Expert"
    pts = {(round(float(e["last"]["episode_cost"]), 1), round(float(e["last"]["episode_duration"]), 1)) for e in acc}
    res[(s, a, b)] = dict(pts=pts, acc=len(acc), win=len(win), false_all=false_all, roles=roles, maxlegal=maxlegal)
def front(P):
    return sorted(p for p in P if not any(q[0] <= p[0] and q[1] <= p[1] and q != p for q in P))
for s in "1234":
    P = set().union(*[v["pts"] for (ss, a, b), v in res.items() if ss == s and not (a == "0p0" and b == "0p0")])
    F = front(P)
    print(f"seed {s}: front {len(F)} pts, min-cost {F[0]}, min-dur {F[-1]}, accept% min {min(round(100*v['acc']/v['win'],1) for k,v in res.items() if k[0]==s)}, falseAcc {sum(v['false_all'] for k,v in res.items() if k[0]==s)}, max legal steps in any episode {max(v['maxlegal'] for k,v in res.items() if k[0]==s)}")
for s in "1234":
    c, d = res[(s, "1p0", "0p0")]["roles"], res[(s, "0p0", "1p0")]["roles"]
    print(f"Expert share per event, seed {s}, cost-focused (1,0) -> duration-focused (0,1):")
    for ev in sorted(set(c) | set(d)):
        pc = 100 * c[ev][0] / c[ev][1] if c[ev][1] else float("nan"); pd = 100 * d[ev][0] / d[ev][1] if d[ev][1] else float("nan")
        print(f"  {ev:35s} {pc:5.1f}% -> {pd:5.1f}%")
