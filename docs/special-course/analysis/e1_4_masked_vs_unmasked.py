import csv, glob, re, sys, statistics as st, os
from collections import defaultdict
T = lambda x: str(x).strip().lower() in ("true", "1")
LOG = os.path.expanduser("~/mnt/SpecialCourse/dcr-js/dcr-gymnasium-agent/python/scripts/logs")
for f in sorted(glob.glob(f"{LOG}/train_trace_exp_E1_4_{sys.argv[1]}_*.csv")):
    m = re.search(r"E1_4_(\w+?)_(masked_)?fixA2A3_s(\d)_", f)
    g, masked, s = m.group(1), bool(m.group(2)), m.group(3)
    eps = defaultdict(lambda: {"legal": 0, "ill": 0, "last": None, "end": 0})
    with open(f, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            e = eps[r["episode"]]
            if T(r["action_compliant"]): e["legal"] += 1
            else: e["ill"] += 1
            if T(r["done"]): e["last"] = r; e["end"] = int(r["global_timestep"])
    done = [e for e in eps.values() if e["last"]]
    maxt = max(e["end"] for e in done)
    win = [e for e in done if e["end"] > 0.8 * maxt]
    real = lambda e: T(e["last"]["accepting"]) and float(e["last"]["pending_after"] or 0) == 0
    fake = lambda e: T(e["last"]["accepting"]) and float(e["last"]["pending_after"] or 0) > 0
    racc = [e for e in win if real(e)]
    first = min((e["end"] for e in done if real(e)), default=None)
    ln = st.mean(e["legal"] for e in racc) if racc else float("nan")
    mn = min((e["legal"] for e in racc), default=None)
    print(f"{g:8s} {'MASK' if masked else 'PPO '} s{s} | eps {len(done):6d} win {len(win):6d} | real {100*len(racc)/max(1,len(win)):5.1f}% fake {100*sum(fake(e) for e in win)/max(1,len(win)):4.1f}% | first_real {first} | legal/acc-ep mean {ln:6.1f} min {mn} | all-run real eps {sum(real(e) for e in done)}")
