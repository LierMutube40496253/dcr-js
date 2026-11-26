"""Check every run of ~/sweeps_5nov_ps.sh: finished, and with the intended switches.

    python check_5nov_ps.py <dcr-gymnasium-agent/python dir> [--w05-only] [--smoke]

--w05-only: chain 40 ran w = 0.5 only. --smoke: the short copy (prefix PSSMOKE_, seed 1, 2,000 steps).
"""
import csv
import glob
import re
import sys
from pathlib import Path

PY_DIR = Path(sys.argv[1])
SMOKE = "--smoke" in sys.argv
LOGS, TB, MODELS = PY_DIR / "scripts" / "logs", PY_DIR / "dcr_tensorboard", PY_DIR / "models"
PREFIX = "PSSMOKE_" if SMOKE else "PS_"
OUT = "sweep_smokeps_" if SMOKE else "sweep_5nov_ps_"
SEEDS = [1] if SMOKE else [1, 2, 3, 4]
STEPS, ROWS = (2000, 2048) if SMOKE else (100000, 100352)
W40 = [(0.5, 0.5)] if SMOKE or "--w05-only" in sys.argv else [(0.0, 1.0), (0.5, 0.5), (1.0, 0.0)]
W05 = [(0.5, 0.5)]

JOBS = [("s40_none_mask", "Synth40", W40, "none", True), ("s40_none_ppo", "Synth40", W40, "none", False),
        ("s40_random_mask", "Synth40", W40, "random", True), ("s40_random_ppo", "Synth40", W40, "random", False),
        ("s40_trace_mask", "Synth40", W40, "trace", True), ("s40_trace_ppo", "Synth40", W40, "trace", False),
        ("s20_none_mask", "Synth20", W05, "none", True), ("s20_trace_mask", "Synth20", W05, "trace", True)]
GRAPH = {"Synth20": "Synthetic_chain_20.xml", "Synth40": "Synthetic_chain_40.xml"}
TAG = {"none": "", "random": "_psRandom", "trace": "_psTrace"}


def field(lines, name):
    for line in lines:
        if line.startswith(name + ":"):
            return line.split(":", 1)[1].strip()
    return None


def check_run(run_id, seed, alpha, eps, base, mode, masked, out_text):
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
        "SHAPING_FIX": "true (gamma 1, progress term on)", "MAX_EPISODE_STEPS": "300",
        "Truncation fix": "on (step limit -> truncated)", "Gamma": "1.0", "Seed": str(seed),
        "Total Steps": str(STEPS), "Entropy Coef": "0.1", "Experiment ID": run_id,
        "Dead ends": "terminated, not accepting (D1)",
        "Policy": "MaskablePPO (adapter action mask)" if masked else "PPO (no action masking)",
        "Partway starts": None if mode == "none" else mode,
        "Partway initial share": None if mode == "none" else "0.2",
    }
    for name, want in expected.items():
        got = field(head, name)
        if got != want:
            problems.append(f"{name}={got!r}, wanted {want!r}")
    if not (field(head, "Using XML") or "").endswith(GRAPH[base]):
        problems.append(f"graph {field(head, 'Using XML')!r}")
    run_line = re.search(rf"\[RUN\] {re.escape(run_id)} \|.*alpha=(\S+) eps=(\S+) seed=(\d+) steps=(\d+)", out_text)
    if not run_line:
        problems.append("no [RUN] line")
    elif (float(run_line[1]), float(run_line[2]), int(run_line[3]), int(run_line[4])) != (alpha, eps, seed, STEPS):
        problems.append(f"[RUN] line says {run_line.groups()}")
    if f"[OK] {run_id} " not in out_text:
        problems.append("no [OK] line")
    traces = glob.glob(glob.escape(str(LOGS / f"train_trace_exp_{run_id}_")) + "*.csv")
    if len(traces) != 1:
        problems.append(f"{len(traces)} traces")
    else:
        with open(traces[0], newline="", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh)
            types, rows = set(), 0
            for row in reader:
                rows += 1
                types.add(row.get("start_type"))
            columns = reader.fieldnames or []
        if rows != ROWS:
            problems.append(f"{rows} trace rows, wanted {ROWS}")
        if "dead_end" not in columns:
            problems.append("no dead_end column")
        if mode == "none" and "start_type" in columns:
            problems.append("start_type column in a none run")
        if mode != "none" and (types - {"initial", "partway"} or "partway" not in types):
            problems.append(f"start types {types}")
    frontier = glob.glob(glob.escape(str(LOGS / f"partway_frontier_exp_{run_id}_")) + "*.csv")
    if len(frontier) != (1 if mode == "trace" else 0):
        problems.append(f"{len(frontier)} frontier logs")
    if len(glob.glob(glob.escape(str(TB / f"exp_{run_id}_")) + "*")) != 1:
        problems.append("TensorBoard dir count")
    if len(glob.glob(str(MODELS / "*") + glob.escape(f"exp_{run_id}_") + "*.zip")) != 1:
        problems.append("model count")
    return problems


total = bad = 0
for job, base, pairs, mode, masked in JOBS:
    out_file = LOGS / f"{OUT}{job}.out"
    out_text = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
    ok = 0
    name = f"{PREFIX}{base}{'_masked' if masked else ''}_fixA2A3D1_shapeFix_g1p0{TAG[mode]}"
    for seed in SEEDS:
        for alpha, eps in pairs:
            weights = f"a{float(alpha)}_b{float(eps)}".replace(".", "p")
            run_id = f"{name}_s{seed}_{weights}_kunlim"
            total += 1
            problems = check_run(run_id, seed, alpha, eps, base, mode, masked, out_text)
            if problems:
                bad += 1
                print(f"PROBLEM {run_id}: " + "; ".join(problems))
            else:
                ok += 1
    print(f"{job}: {ok} of {len(SEEDS) * len(pairs)} OK ({name})")
print(f"Total: {total - bad} of {total} OK" + ("" if bad else ": every run finished, with the intended switches"))
sys.exit(1 if bad else 0)
