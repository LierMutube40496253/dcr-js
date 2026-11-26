"""Check every run of ~/sweeps_ps6080.sh: finished, and with the intended switches.

    python check_ps6080.py <dcr-gymnasium-agent/python dir> [--smoke]

--smoke checks the short test (prefix PSSMOKE_, seed 1, 2,000 steps).
"""
import csv
import glob
import json
import re
import sys
from pathlib import Path

PY_DIR = Path(sys.argv[1])
SMOKE = "--smoke" in sys.argv
LOGS, TB, MODELS = PY_DIR / "scripts" / "logs", PY_DIR / "dcr_tensorboard", PY_DIR / "models"
PREFIX = "PSSMOKE_" if SMOKE else "PS_"
SEEDS = {"trace": [1] if SMOKE else [1, 2, 3, 4], "none": [1] if SMOKE else [1, 2]}
STEPS, ROWS = (2000, 2048) if SMOKE else (300000, 301056)
# job, graph, partway mode, step, trace length
JOBS = [("s60_none", "60", "none", None, None), ("s60_trace", "60", "trace", 3, 55),
        ("s80_none", "80", "none", None, None), ("s80_trace", "80", "trace", 4, 77)]


def field(lines, name):
    for line in lines:
        if line.startswith(name + ":"):
            return line.split(":", 1)[1].strip()
    return None


def check_run(run_id, seed, n, mode, step, trace_len, out_text):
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
        "Dead ends": "terminated, not accepting (D1)", "Policy": "MaskablePPO (adapter action mask)",
        "Partway starts": None if mode == "none" else mode,
        "Partway initial share": None if mode == "none" else "0.2",
        "Partway step": None if mode == "none" else str(step),
    }
    for name, want in expected.items():
        got = field(head, name)
        if got != want:
            problems.append(f"{name}={got!r}, wanted {want!r}")
    if not (field(head, "Using XML") or "").endswith(f"Synthetic_chain_{n}.xml"):
        problems.append(f"graph {field(head, 'Using XML')!r}")
    if mode == "trace":
        traces = json.loads((field(head, "Partway traces") or "[]").replace("'", '"'))
        if [len(t) for t in traces] != [trace_len]:
            problems.append(f"trace lengths {[len(t) for t in traces]}, wanted [{trace_len}]")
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
            types, rows, other_duration = set(), 0, 0
            for row in reader:
                rows += 1
                types.add(row.get("start_type"))
                other_duration += row.get("event_duration") not in ("1", "1.0")
            columns = reader.fieldnames or []
        if rows != ROWS:
            problems.append(f"{rows} trace rows, wanted {ROWS}")
        if other_duration:
            problems.append(f"{other_duration} rows with event_duration other than 1")
        if "dead_end" not in columns:
            problems.append("no dead_end column")
        if mode == "none" and "start_type" in columns:
            problems.append("start_type column in a none run")
        if mode != "none" and not types <= {"initial", "partway"}:
            problems.append(f"start types {types}")
    frontier = glob.glob(glob.escape(str(LOGS / f"partway_frontier_exp_{run_id}_")) + "*.csv")
    if len(frontier) != (1 if mode == "trace" else 0):
        problems.append(f"{len(frontier)} frontier logs")
    else:
        for path in frontier:
            with open(path, newline="") as fh:
                first = list(csv.DictReader(fh))[0]
            if int(first["j_new"]) != trace_len - 1:
                problems.append(f"frontier starts at {first['j_new']}, wanted {trace_len - 1}")
    if len(glob.glob(glob.escape(str(TB / f"exp_{run_id}_")) + "*")) != 1:
        problems.append("TensorBoard dir count")
    if len(glob.glob(str(MODELS / "*") + glob.escape(f"exp_{run_id}_") + "*.zip")) != 1:
        problems.append("model count")
    return problems


total = bad = 0
for job, n, mode, step, trace_len in JOBS:
    out_file = LOGS / f"sweep_ps6080_{job}.out"
    out_text = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
    tag = f"_psTraceStep{step}" if mode == "trace" else ""
    name = f"{PREFIX}Synth{n}_masked_fixA2A3D1_shapeFix_g1p0_defDur1{tag}"
    ok = 0
    for seed in SEEDS[mode]:
        run_id = f"{name}_s{seed}_a0p5_b0p5_kunlim"
        total += 1
        problems = check_run(run_id, seed, n, mode, step, trace_len, out_text)
        if problems:
            bad += 1
            print(f"PROBLEM {run_id}: " + "; ".join(problems))
        else:
            ok += 1
    print(f"{job}: {ok} of {len(SEEDS[mode])} OK ({name})")
print(f"Total: {total - bad} of {total} OK" + ("" if bad else ": every run finished, with the intended switches"))
sys.exit(1 if bad else 0)
