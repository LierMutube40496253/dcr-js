import csv, glob, os, re, statistics as st, sys
from collections import defaultdict
LOG=os.path.expanduser("~/mnt/SpecialCourse/dcr-js/dcr-gymnasium-agent/python/scripts/logs")
T=lambda x: str(x).strip().lower() in ("true","1")
def front(P): return sorted(p for p in P if not any(q[0]<=p[0] and q[1]<=p[1] and q!=p for q in P))
def load(f):
  eps=defaultdict(list); maxt=0
  for r in csv.DictReader(open(f,newline="",encoding="utf-8")):
    eps[r["episode"]].append(r); maxt=max(maxt,int(r["global_timestep"]))
  return list(eps.values()), maxt
real=lambda e: T(e[-1]["accepting"]) and float(e[-1]["pending_after"] or 0)==0
part=sys.argv[1]
if part=="synth":
  for g in ("Synth20","Synth40"):
    for v in ("fixA1A2A3","fixA2A3_shapeFix_g1p0","fixA2A3_shapeFixNoProg_g1p0","fixA2A3_shapeFix_g0p999"):
      out=[]
      for f in sorted(glob.glob(f"{LOG}/train_trace_exp_RW_{g}_{v}_s*_kunlim_*.csv")):
        eps,maxt=load(f); win=[e for e in eps if int(e[-1]["global_timestep"])>0.8*maxt]
        rw=[e for e in win if real(e)]; ra=[e for e in eps if real(e)]
        legal=st.mean(sum(T(r["action_compliant"]) for r in e) for e in win)
        first=min((int(e[-1]["global_timestep"]) for e in ra),default=None)
        out.append(f"{100*len(rw)/len(win):5.1f}% (all {len(ra)}, 1st {first}, legal/ep {legal:.0f})")
      print(f"{g} {v:30s} | "+" | ".join(out))
else:
  g={"m05":"RW_Mined05","m09":"RW_Mined09_masked"}[part]
  for v in ("fixA1A2A3","fixA2A3_shapeFix_g1p0"):
    R={}
    for f in glob.glob(f"{LOG}/train_trace_exp_{g}_{v}_s*_a*_b*_kunlim_*.csv"):
      m=re.search(r"_s(\d)_a([\dp]+)_b([\dp]+)_kunlim",f); s=int(m.group(1)); w=float(m.group(2).replace("p","."))
      eps,maxt=load(f); win=[e for e in eps if int(e[-1]["global_timestep"])>0.8*maxt]; acc=[e for e in win if real(e)]
      R[(w,s)]=dict(acc=100*len(acc)/max(1,len(win)),c=st.mean(float(e[-1]["episode_cost"]) for e in acc) if acc else float('nan'),
        d=st.mean(float(e[-1]["episode_duration"]) for e in acc) if acc else float('nan'),
        L=st.mean(sum(T(r["action_compliant"]) for r in e) for e in acc) if acc else float('nan'),
        pts={(round(float(e[-1]["episode_cost"]),1),round(float(e[-1]["episode_duration"]),1)) for e in acc})
    print("==",v)
    for w in sorted({k[0] for k in R}):
      rs=[R[(w,s)] for s in range(1,5) if (w,s) in R]
      print(f" w={w:.1f} acc {st.mean(r['acc'] for r in rs):5.1f}% cost {st.mean(r['c'] for r in rs):8.1f} dur {st.mean(r['d'] for r in rs):8.1f} steps {st.mean(r['L'] for r in rs):5.1f}  acc-range {min(r['acc'] for r in rs):.0f}-{max(r['acc'] for r in rs):.0f}")
    sz=[]
    for s in range(1,5):
      P=set().union(*[R[(w,s)]["pts"] for w in {k[0] for k in R} if (w,s) in R]); F=front(P); sz.append(len(F))
      print(f"  seed {s}: front {len(F)}: min-cost {F[0] if F else None} min-dur {F[-1] if F else None}")
