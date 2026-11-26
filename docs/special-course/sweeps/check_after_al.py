"""Check every run of ~/sweeps_after_al.sh: finished, and with the intended switches.

    python check_after_al.py <worktree dcr-gymnasium-agent/python dir> [--smoke]
"""
import csv
import glob
import json
import re
import sys
import zipfile
from pathlib import Path

PY_DIR = Path(sys.argv[1])
SMOKE = "--smoke" in sys.argv
LOGS, TB, MODELS = PY_DIR / "scripts" / "logs", PY_DIR / "dcr_tensorboard", PY_DIR / "models"
P1, P2 = ("ABSMOKE", "PTSMOKE") if SMOKE else ("AB", "PT")
S1, S2 = (2000, 2000) if SMOKE else (100000, 300000)
ROWS = {2000: 2048, 100000: 100352, 300000: 301056}
TAIL = "masked_fixA2A3D1_shapeFix_g1p0"
# job, run-id name, seeds, steps, graph file, default duration, partway (trace length or None)
JOBS = [("ab_m09", f"{P1}_Mined09_{TAIL}_absEP", [1] if SMOKE else [1, 2, 3, 4], S1, "Mined_09_LargeBankTransaction.xml", "off", None),
        ("ab_c40", f"{P1}_Synth40_{TAIL}_defDur1_absEP", [1] if SMOKE else [1, 2, 3, 4], S1, "Synthetic_chain_40.xml", "1", None)]
for s in ([1] if SMOKE else [1, 2]):
    JOBS.append((f"pt_c60_s{s}", f"{P2}_Synth60_{TAIL}_defDur1_psTraceTL3", [s], S2, "Synthetic_chain_60.xml", "1", 55))
for s in ([1] if SMOKE else [1, 2]):
    JOBS.append((f"pt_c80_s{s}", f"{P2}_Synth80_{TAIL}_defDur1_psTraceTL3", [s], S2, "Synthetic_chain_80.xml", "1", 77))


def field(lines, name):
    for line in lines:
        if line.startswith(name + ":"):
            return line.split(":", 1)[1].strip()
    return None


def check_run(run_id, seed, steps, xml, default_duration, trace_len, out_text):
    problems = []
    log = LOGS / f"run_{run_id}.log"
    if not log.exists():
        return ["no run log"]
    with open(log, encoding="utf-8", errors="replace") as fh:
        head = [next(fh, "").strip() for _ in range(70)]
    if "Model saved" not in log.read_bytes()[-500:].decode("utf-8", "replace"):
        problems.append("no 'Model saved'")
    partway = trace_len is not None
    expected = {
        "FIX_FALSE_ACCEPT": "true", "SHAPING_FIX": "true (gamma 1, progress term on)", "MAX_EPISODE_STEPS": "300",
        "DEFAULT_DURATION": default_duration, "SHIELD_DISABLED": "false", "VIOLATION_FIX": "false",
        "Truncation fix": "on (step limit -> truncated)", "Gamma": "1.0", "Seed": str(seed), "Total Steps": str(steps),
        "Entropy Coef": "0.1", "Experiment ID": run_id, "Dead ends": "terminated, not accepting (D1)",
        "Policy": "MaskablePPO (adapter action mask)",
        "Observation": None if partway else "enabled_pending (enabled and included-pending bits per event; E1.6)",
        "Partway starts": "trace" if partway else None, "Partway step": "1" if partway else None,
        "Partway time limit factor": "3.0" if partway else None,
    }
    for name, want in expected.items():
        got = field(head, name)
        if got != want:
            problems.append(f"{name}={got!r}, wanted {want!r}")
    if not (field(head, "Using XML") or "").endswith(xml):
        problems.append(f"graph {field(head, 'Using XML')!r}")
    if partway:
        traces = json.loads((field(head, "Partway traces") or "[]").replace("'", '"'))
        if [len(t) for t in traces] != [trace_len]:
            problems.append(f"trace lengths {[len(t) for t in traces]}")
    if f"[OK] {run_id} " not in out_text:
        problems.append("no [OK] line")
    traces = glob.glob(glob.escape(str(LOGS / f"train_trace_exp_{run_id}_")) + "*.csv")
    if len(traces) != 1:
        problems.append(f"{len(traces)} traces")
    else:
        rows = illegal = 0
        with open(traces[0], newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                rows += 1
                illegal += row["action_compliant"].strip().lower() != "true"
        if rows != ROWS[steps]:
            problems.append(f"{rows} trace rows, wanted {ROWS[steps]}")
        if illegal:
            problems.append(f"{illegal} forbidden actions in a masked run")
    frontier = glob.glob(glob.escape(str(LOGS / f"partway_frontier_exp_{run_id}_")) + "*.csv")
    if len(frontier) != (1 if partway else 0):
        problems.append(f"{len(frontier)} frontier logs")
    if len(glob.glob(glob.escape(str(TB / f"exp_{run_id}_")) + "*")) != 1:
        problems.append("TensorBoard dir count")
    models = glob.glob(str(MODELS / "*") + glob.escape(f"exp_{run_id}_") + "*.zip")
    if len(models) != 1:
        problems.append("model count")
    else:
        data = json.loads(zipfile.ZipFile(models[0]).read("data"))
        if abs(data["gamma"] - 1.0) > 1e-9 or abs(data["ent_coef"] - 0.1) > 1e-9:
            problems.append(f"model gamma {data['gamma']}, ent_coef {data['ent_coef']}")
    return problems


total = bad = 0
for job, name, seeds, steps, xml, dd, trace_len in JOBS:
    out_file = LOGS / f"sweep_after_al_{job}.out"
    out_text = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
    ok = 0
    for seed in seeds:
        run_id = f"{name}_s{seed}_a0p5_b0p5_kunlim"
        total += 1
        problems = check_run(run_id, seed, steps, xml, dd, trace_len, out_text)
        if problems:
            bad += 1
            print(f"PROBLEM {run_id}: " + "; ".join(problems))
        else:
            ok += 1
    print(f"{job}: {ok} of {len(seeds)} OK ({name})")
print(f"Total: {total - bad} of {total} OK" + ("" if bad else ": every run finished, with the intended switches"))
sys.exit(1 if bad else 0)
