import csv, glob, os, re, statistics as st
from collections import defaultdict
LOG=os.path.expanduser("~/mnt/SpecialCourse/dcr-js/dcr-gymnasium-agent/python/scripts/logs")
T=lambda x: str(x).strip().lower() in ("true","1")
V={"new":"LoanApp_roles_fixA2A3_shapeFix_g1p0","sofA1":"LoanApp_roles_fixA1A2A3"}
def front(P): return sorted(p for p in P if not any(q[0]<=p[0] and q[1]<=p[1] and q!=p for q in P))
R={}
for name,base in V.items():
  for f in glob.glob(f"{LOG}/train_trace_exp_{base}_s*_a*_b*_kunlim_*.csv"):
    m=re.search(r"_s(\d)_a([\dp]+)_b([\dp]+)_kunlim",f); s=int(m.group(1)); w=float(m.group(2).replace("p","."))
    eps=defaultdict(list); maxt=0
    for r in csv.DictReader(open(f,newline="",encoding="utf-8")):
      eps[r["episode"]].append(r); maxt=max(maxt,int(r["global_timestep"]))
    win=[e for e in eps.values() if int(e[-1]["global_timestep"])>0.8*maxt]
    acc=[e for e in win if T(e[-1]["accepting"]) and float(e[-1]["pending_after"] or 0)==0]
    ex=defaultdict(lambda:[0,0])
    for e in acc:
      for r in e:
        if T(r["action_compliant"]) and r["action_role"]:
          ex[r["action_label"]][1]+=1; ex[r["action_label"]][0]+= r["action_role"]=="Expert"
    pts={(round(float(e[-1]["episode_cost"]),1),round(float(e[-1]["episode_duration"]),1)) for e in acc}
    dec=sum(1 for e in acc if any(r["action_label"] in ("Approve application","Reject application","Cancel application") and T(r["action_compliant"]) for r in e))
    R[(name,w,s)]=dict(acc=100*len(acc)/max(1,len(win)),c=st.mean(float(e[-1]["episode_cost"]) for e in acc),d=st.mean(float(e[-1]["episode_duration"]) for e in acc),
      alr=100*ex["Assess loan risk"][0]/max(1,ex["Assess loan risk"][1]),allex=100*sum(v[0] for v in ex.values())/max(1,sum(v[1] for v in ex.values())),pts=pts,dec=100*dec/max(1,len(acc)))
for name in V:
  print("==",name)
  print(" w   acc%   cost    dur   Expert%all  Expert%AssessRisk  decision%")
  for w in sorted({k[1] for k in R if k[0]==name}):
    rs=[R[(name,w,s)] for s in range(1,5) if (name,w,s) in R]
    print(f" {w:.1f} {st.mean(r['acc'] for r in rs):5.1f} {st.mean(r['c'] for r in rs):7.0f} {st.mean(r['d'] for r in rs):6.0f} {st.mean(r['allex'] for r in rs):6.1f} {min(r['alr'] for r in rs):5.1f}-{max(r['alr'] for r in rs):5.1f} {st.mean(r['dec'] for r in rs):5.1f}")
  sizes=[]
  for s in range(1,5):
    P=set().union(*[R[(name,w,s)]["pts"] for w in {k[1] for k in R if k[0]==name} if (name,w,s) in R])
    F=front(P); sizes.append(len(F)); print(f"  seed {s}: front {len(F)}, min-cost {F[0]}, min-dur {F[-1]}")
  print(f"  front mean {st.mean(sizes):.2f} +/- {st.stdev(sizes):.2f}")
