import csv, glob, re, sys, statistics as st
from collections import defaultdict
T = lambda x: str(x).strip().lower() in ("true", "1")
rows_out = []
for f in sorted(glob.glob(f"{sys.argv[1]}/train_trace_exp_E1_2_*.csv")):
    g, s = re.search(r"E1_2_(\w+?)_s(\d)_", f).groups()
    eps = defaultdict(lambda: {"legal": 0, "ill": 0, "last": None})
    nstep = 0; ill_all = 0; steps = []
    with open(f, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            t = int(r["global_timestep"]); nstep += 1
            comp = T(r["action_compliant"]); e = eps[r["episode"]]
            if comp: e["legal"] += 1
            else: e["ill"] += 1; ill_all += 1
            steps.append((t, comp))
            if T(r["done"]): e["last"] = r; e["end"] = t
    maxt = max(t for t, _ in steps)
    win = [e for e in eps.values() if e["last"] and e["end"] > 0.8 * maxt]
    allep = [e for e in eps.values() if e["last"]]
    def split(es):
        real = sum(1 for e in es if T(e["last"]["accepting"]) and float(e["last"]["pending_after"] or 0) == 0)
        fake = sum(1 for e in es if T(e["last"]["accepting"]) and float(e["last"]["pending_after"] or 0) > 0)
        return real, fake, len(es)
    rw, fw, nw = split(win); ra, fa, na = split(allep)
    last10 = [c for t, c in steps if t > 0.9 * maxt]
    ill_final = 100 * sum(1 for c in last10 if not c) / max(1, len(last10))
    first_real = min((e["end"] for e in allep if T(e["last"]["accepting"]) and float(e["last"]["pending_after"] or 0) == 0), default=None)
    rows_out.append((g, int(s), nw, 100*rw/max(1,nw), 100*fw/max(1,nw), na, ra, fa, 100*ill_all/nstep, ill_final, first_real,
                     st.mean(e["legal"] for e in win) if win else 0))
order = {"Synth20":0,"Synth40":1,"Synth60":2,"Synth80":3,"Synth100":4,"Mined11":5,"Mined09":6}
rows_out.sort(key=lambda r: (order.get(r[0], 9), r[1]))
print("graph    seed | eps_win realAcc% fakeAcc% | eps_all real fake | illegal%_all illegal%_lastdecile | first_real_accept_step | mean_legal_steps_win")
for r in rows_out:
    print(f"{r[0]:8s} s{r[1]} | {r[2]:6d} {r[3]:6.1f} {r[4]:6.1f} | {r[5]:6d} {r[6]:6d} {r[7]:5d} | {r[8]:5.1f} {r[9]:5.1f} | {r[10]} | {r[11]:.1f}")
