"""E1.4b: why does acceptance fall late in training on Synthetic_chain_20? Per 10% of training, per run:
policy entropy (SB3 table in the run log), share of episodes from the initial marking accepted, legal
steps per accepted episode, and the same for E1.4 (old reward) and RW_ (new reward, unmasked).

    python e1_4b_decay_check.py <dcr-gymnasium-agent/python/scripts/logs> ["fall test" | "duration test"]

The optional text keeps only the groups whose title contains it. "fall test" = the FT_ runs of
~/sweeps_fall20.sh and their control, the PS_ runs without partway starts. "duration test" = the FD_ runs
of ~/sweeps_defdur20.sh and the same control.
"""
import csv
import glob
import re
import statistics as st
import sys
from pathlib import Path

LOGS = Path(sys.argv[1])
ONLY = sys.argv[2] if len(sys.argv) > 2 else ""
T = lambda x: str(x).strip().lower() in ("true", "1")
BINS = 10
GROUPS = [
    ("chain 20, masked, new reward, none", "PS_Synth20_masked_fixA2A3D1_shapeFix_g1p0_s"),
    ("chain 20, masked, new reward, trace", "PS_Synth20_masked_fixA2A3D1_shapeFix_g1p0_psTrace_s"),
    ("chain 20, PPO, new reward (RW_)", "RW_Synth20_fix*_shapeFix_g1p0_s"),
    ("chain 20, masked, old reward (E1_4)", "E1_4_Synth20_masked_fixA2A3_s"),
    ("chain 40, masked, new reward, trace", "PS_Synth40_masked_fixA2A3D1_shapeFix_g1p0_psTrace_s"),
    ("chain 40, PPO, new reward, trace", "PS_Synth40_fixA2A3D1_shapeFix_g1p0_psTrace_s"),
    ("chain 40, masked, new reward, none", "PS_Synth40_masked_fixA2A3D1_shapeFix_g1p0_s"),
    ("fall test: control, entropy 0.1, gamma 1", "PS_Synth20_masked_fixA2A3D1_shapeFix_g1p0_s"),
    ("fall test: entropy 0.01, gamma 1", "FT_Synth20_ent0p01_masked_fixA2A3D1_shapeFix_g1p0_s"),
    ("fall test: entropy 0.1, gamma 0.99", "FT_Synth20_gam0p99_masked_fixA2A3D1_shapeFix_s"),
    ("duration test: control, no durations", "PS_Synth20_masked_fixA2A3D1_shapeFix_g1p0_s"),
    ("duration test: --default-duration 1", "FD_Synth20_masked_fixA2A3D1_shapeFix_g1p0_defDur1_s"),
    ("chain 40 rerun: PS masked none", "PS_Synth40_masked_fixA2A3D1_shapeFix_g1p0_s"),
    ("chain 40 rerun: PD masked none", "PD_Synth40_masked_fixA2A3D1_shapeFix_g1p0_defDur1_s"),
    ("chain 40 rerun: PS masked trace", "PS_Synth40_masked_fixA2A3D1_shapeFix_g1p0_psTrace_s"),
    ("chain 40 rerun: PD masked trace", "PD_Synth40_masked_fixA2A3D1_shapeFix_g1p0_defDur1_psTrace_s"),
    ("chain 40 rerun: PS PPO trace", "PS_Synth40_fixA2A3D1_shapeFix_g1p0_psTrace_s"),
    ("chain 40 rerun: PD PPO trace", "PD_Synth40_fixA2A3D1_shapeFix_g1p0_defDur1_psTrace_s"),
]


def fmt(values, digits=1):
    return " ".join("   . " if v is None else f"{v:5.{digits}f}" for v in values)


def mean_bins(rows):
    return [st.mean(v) if (v := [r[b] for r in rows if r[b] is not None]) else None for b in range(BINS)]


for title, stem in GROUPS:
    if ONLY not in title:
        continue
    ent_rows, acc_rows, len_rows, ev_rows, n_rows, final = [], [], [], [], [], []
    paths = [p for p in sorted(glob.glob(str(LOGS / f"train_trace_exp_{stem}*.csv")))
             if re.search(r"_s\d_", p)]
    if not paths:
        print(f"== {title}: no runs yet")
        continue
    # one weight pair per run is enough: chains have no costs, so w changes nothing
    seen = set()
    for path in paths:
        run = re.match(r"train_trace_exp_(.*)_\d{8}T\d{6}\.csv", Path(path).name).group(1)
        seed = re.search(r"_s(\d)_", run).group(1)
        if seed in seen:
            continue
        seen.add(seed)
        total = 100352
        acc = [[0, 0] for _ in range(BINS)]
        lens = [[] for _ in range(BINS)]
        legal, start, last = 0, None, None
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            for r in csv.DictReader(fh):
                if start is None:
                    start, legal = int(r.get("prefix_len") or 0), 0
                legal += T(r["action_compliant"])
                if T(r["done"]):
                    if start == 0:
                        b = min(BINS - 1, (int(r["global_timestep"]) - 1) * BINS // total)
                        ok = T(r["accepting"]) and float(r["pending_after"] or 0) == 0
                        acc[b][1] += 1
                        acc[b][0] += ok
                        if ok:
                            lens[b].append(legal)
                    start = None
        acc_rows.append([100 * a / n if n else None for a, n in acc])
        len_rows.append([st.mean(v) if v else None for v in lens])
        n_rows.append([n for _, n in acc])
        accepted_final, n_final = acc[8][0] + acc[9][0], acc[8][1] + acc[9][1]
        final.append((100 * accepted_final / n_final if n_final else None, n_final))
        ent = [[] for _ in range(BINS)]
        ev = [[] for _ in range(BINS)]
        log = LOGS / f"run_{run}.log"
        pending = {}
        for line in log.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"\|\s+(entropy_loss|explained_variance|n_updates)\s+\|\s+(-?[\d.e+-]+)", line)
            if m:
                pending[m[1]] = float(m[2])
                if m[1] == "n_updates":
                    t = (pending["n_updates"] / 10 + 1) * 2048
                    b = min(BINS - 1, int((t - 1) * BINS // total))
                    ent[b].append(-pending["entropy_loss"])
                    ev[b].append(pending["explained_variance"])
                    pending = {}
        ent_rows.append([st.mean(v) if v else None for v in ent])
        ev_rows.append([st.mean(v) if v else None for v in ev])
    print(f"== {title} ({len(seen)} seeds)")
    print("  accepted %   ", fmt(mean_bins(acc_rows)))
    for s, row in enumerate(acc_rows, 1):
        print(f"    seed {s}     ", fmt(row))
    print("  final 20%, accepted % and episodes, per seed:", [(None if r is None else round(r, 1), n) for r, n in final])
    print("  episodes     ", fmt(mean_bins(n_rows), 0))
    print("  legal steps  ", fmt(mean_bins(len_rows)))
    for s, row in enumerate(len_rows, 1):
        print(f"    seed {s}     ", fmt(row))
    print("  entropy      ", fmt(mean_bins(ent_rows), 2))
    for s, row in enumerate(ent_rows, 1):
        print(f"    seed {s}     ", fmt(row, 2))
    print("  explained var", fmt(mean_bins(ev_rows), 2))
