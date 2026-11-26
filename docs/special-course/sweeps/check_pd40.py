"""Check every run of ~/sweeps_pd40.sh: finished, and with the intended switches.

    python check_pd40.py <dcr-gymnasium-agent/python dir> [--smoke]

--smoke checks the short test (prefix PDSMOKE_, seed 1, 2,000 steps).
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
PREFIX = "PDSMOKE" if SMOKE else "PD"
SEEDS = [1] if SMOKE else [1, 2, 3, 4]
STEPS, ROWS = (2000, 2048) if SMOKE else (100000, 100352)
# job, partway mode, masked
JOBS = [("none_mask", "none", True), ("trace_mask", "trace", True), ("trace_ppo", "trace", False)]
TRACE_LEN = 5


def field(lines, name):
    for line in lines:
        if line.startswith(name + ":"):
            return line.split(":", 1)[1].strip()
    return None


def check_run(run_id, seed, mode, masked, out_text):
    problems = []
    log = LOGS / f"run_{run_id}.log"
    if not log.exists():
        return ["no run log"]
    with open(log, encoding="utf-8", errors="replace") as fh:
        head = [next(fh, "").strip() for _ in range(60)]
    if "Model saved" not in log.read_bytes()[-500:].decode("utf-8", "replace"):
        problems.append("no 'Model saved'")
    expected = {
        "FIX_FALSE_ACCEPT": "true", "BUDGET_IN_MASK": "false", "FIX_FINAL_STEP": "false",
        "SHAPING_FIX": "true (gamma 1, progress term on)", "MAX_EPISODE_STEPS": "300", "DEFAULT_DURATION": "1",
        "Truncation fix": "on (step limit -> truncated)", "Gamma": "1.0", "Seed": str(seed),
        "Total Steps": str(STEPS), "Entropy Coef": "0.1", "Experiment ID": run_id,
        "Dead ends": "terminated, not accepting (D1)",
        "Policy": "MaskablePPO (adapter action mask)" if masked else "PPO (no action masking)",
        "Partway starts": None if mode == "none" else mode,
        "Partway initial share": None if mode == "none" else "0.2",
        "Partway step": None if mode == "none" else "1",
    }
    for name, want in expected.items():
        got = field(head, name)
        if got != want:
            problems.append(f"{name}={got!r}, wanted {want!r}")
    if not (field(head, "Using XML") or "").endswith("Synthetic_chain_40.xml"):
        problems.append(f"graph {field(head, 'Using XML')!r}")
    if mode == "trace":
        traces = json.loads((field(head, "Partway traces") or "[]").replace("'", '"'))
        if [len(t) for t in traces] != [TRACE_LEN]:
            problems.append(f"trace lengths {[len(t) for t in traces]}, wanted [{TRACE_LEN}]")
    run_line = re.search(rf"\[RUN\] {re.escape(run_id)} \|.*alpha=(\S+) eps=(\S+) seed=(\d+) steps=(\d+)", out_text)
    if not run_line:
        problems.append("no [RUN] line")
    elif (float(run_line[1]), float(run_line[2]), int(run_line[3]), int(run_line[4])) != (0.5, 0.5, seed, STEPS):
        problems.append(f"[RUN] line says {run_line.groups()}")
    if f"[OK] {run_id} " not in out_text:
        problems.append("no [OK] line")
    traces = glob.glob(glob.escape(str(LOGS / f"train_trace_exp_{run_id}_")) + "*.csv")
    if len(traces) != 1:
        problems.append(f"{len(traces)} traces")
    else:
        with open(traces[0], newline="", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh)
            types, rows, other_duration, illegal = set(), 0, 0, 0
            for row in reader:
                rows += 1
                types.add(row.get("start_type"))
                compliant = row["action_compliant"].strip().lower() == "true"
                illegal += not compliant
                # blocked moves are not executed, so they carry no duration
                if compliant and row.get("event_duration") not in ("1", "1.0"):
                    other_duration += 1
            columns = reader.fieldnames or []
        if rows != ROWS:
            problems.append(f"{rows} trace rows, wanted {ROWS}")
        if other_duration:
            problems.append(f"{other_duration} legal rows with event_duration other than 1")
        if masked and illegal:
            problems.append(f"{illegal} illegal moves in a masked run")
        if "dead_end" not in columns:
            problems.append("no dead_end column")
        if mode == "none" and "start_type" in columns:
            problems.append("start_type column in a none run")
        if mode != "none" and (types - {"initial", "partway"} or ("partway" not in types and not SMOKE)):
            problems.append(f"start types {types}")
    frontier = glob.glob(glob.escape(str(LOGS / f"partway_frontier_exp_{run_id}_")) + "*.csv")
    if len(frontier) != (1 if mode == "trace" else 0):
        problems.append(f"{len(frontier)} frontier logs")
    if len(glob.glob(glob.escape(str(TB / f"exp_{run_id}_")) + "*")) != 1:
        problems.append("TensorBoard dir count")
    models = glob.glob(str(MODELS / "*") + glob.escape(f"exp_{run_id}_") + "*.zip")
    if len(models) != 1:
        problems.append("model count")
    else:
        with zipfile.ZipFile(models[0]) as z:
            data = json.loads(z.read("data"))
        if abs(data["gamma"] - 1.0) > 1e-9 or abs(data["ent_coef"] - 0.1) > 1e-9:
            problems.append(f"model gamma {data['gamma']}, ent_coef {data['ent_coef']}")
    return problems


total = bad = 0
for job, mode, masked in JOBS:
    out_file = LOGS / f"sweep_pd40_{job}.out"
    out_text = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
    name = f"{PREFIX}_Synth40{'_masked' if masked else ''}_fixA2A3D1_shapeFix_g1p0_defDur1{'_psTrace' if mode == 'trace' else ''}"
    ok = 0
    for seed in SEEDS:
        run_id = f"{name}_s{seed}_a0p5_b0p5_kunlim"
        total += 1
        problems = check_run(run_id, seed, mode, masked, out_text)
        if problems:
            bad += 1
            print(f"PROBLEM {run_id}: " + "; ".join(problems))
        else:
            ok += 1
    print(f"{job}: {ok} of {len(SEEDS)} OK ({name})")
print(f"Total: {total - bad} of {total} OK" + ("" if bad else ": every run finished, with the intended switches"))
sys.exit(1 if bad else 0)
