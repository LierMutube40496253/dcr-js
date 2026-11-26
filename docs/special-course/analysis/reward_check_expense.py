import csv, glob, os, re, statistics as st
from collections import defaultdict, Counter
LOG=os.path.expanduser("~/mnt/SpecialCourse/dcr-js/dcr-gymnasium-agent/python/scripts/logs")
T=lambda x: str(x).strip().lower() in ("true","1")
P1=("FillOutExpenseReport","Approve","PayOut"); P2=("FillOutExpenseReport","WithdrawExpenseReport"); D=("FillOutExpenseReport","Approve","WithdrawExpenseReport")
V={"a new":"ExpenseReport_Diaz_fixA2A3_shapeFix_g1p0","b noprog":"ExpenseReport_Diaz_fixA2A3_shapeFixNoProg_g1p0","c sofiaA1":"ExpenseReport_Diaz_fixA1A2A3"}
res={}
for name,base in V.items():
  for f in glob.glob(f"{LOG}/train_trace_exp_{base}_s*_a*_b*_kunlim_*.csv"):
    m=re.search(r"_s(\d)_a([\dp]+)_b([\dp]+)_kunlim",f); s=int(m.group(1)); w=float(m.group(2).replace("p","."))
    eps=defaultdict(list); maxt=0
    for r in csv.DictReader(open(f,newline="",encoding="utf-8")):
      eps[r["episode"]].append(r); maxt=max(maxt,int(r["global_timestep"]))
    done=[e for e in eps.values() if T(e[-1]["done"]) or T(e[-1].get("max_step_reached","false"))]
    win=[e for e in eps.values() if int(e[-1]["global_timestep"])>0.8*maxt]
    acc=[e for e in win if T(e[-1]["accepting"]) and float(e[-1]["pending_after"] or 0)==0]
    tr=Counter(tuple(r["action_label"] for r in e if T(r["action_compliant"])) for e in acc)
    n=max(1,len(acc))
    # first step after which P-share of eventual winner path ... simple: first real accept step
    res[(name,w,s)]=(100*len(acc)/max(1,len(win)),100*tr[P1]/n,100*tr[P2]/n,100*tr[D]/n)
for name in V:
  print("==",name)
  print(" w    acc%   P1%   P2%   D%   (mean of 4 seeds; P1 range)")
  for w in sorted({k[1] for k in res if k[0]==name}):
    rows=[res[(name,w,s)] for s in range(1,5) if (name,w,s) in res]
    mean=[st.mean(r[i] for r in rows) for i in range(4)]
    p1=[r[1] for r in rows]
    print(f" {w:.1f} {mean[0]:6.1f} {mean[1]:6.1f} {mean[2]:6.1f} {mean[3]:5.1f}   P1 {min(p1):.0f}-{max(p1):.0f}  n={len(rows)}")
