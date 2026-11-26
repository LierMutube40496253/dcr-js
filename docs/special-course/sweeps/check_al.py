"""Check every run of ~/sweeps_al.sh: finished, and with the intended settings.

    python check_al.py <dcr-gymnasium-agent/python dir> [--smoke]

--smoke checks the short test (prefix ALSMOKE_, seed 1, 2,000 steps, w = 0.5).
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
PREFIX = "ALSMOKE" if SMOKE else "AL"
SEEDS = [1] if SMOKE else [1, 2, 3, 4]
STEPS = 2000 if SMOKE else 100000
W3 = [(0.5, 0.5)] if SMOKE else [(0.0, 1.0), (0.5, 0.5), (1.0, 0.0)]
ALGOS = {"a2c": ("maskable_a2c", "maskedA2C", "Masked A2C (MaskablePPO with the A2C settings of Huang et al. 2022)", "A2C settings"),
         "dqn": ("maskable_dqn", "maskedDQN", "Masked DQN (invalid actions excluded in action choice and target max)", "DQN settings"),
         "tab": ("tabular_q", "tabQ", "Tabular Q-learning with the action mask", "Q settings")}
JOBS = [(g, a, base, xml, W3, "off") for g, base, xml in (("exp", "Expense", "Expense_Report_Diaz.xml"),
                                                         ("loan", "LoanApp", "LoanApp_junior_senior.xml"),
                                                         ("m05", "Mined05", "Mined_05_SyntheticReviewLarge.xml"))
        for a in ("a2c", "dqn", "tab")] + \
       [("s20", a, "Synth20", "Synthetic_chain_20.xml", [(0.5, 0.5)], "1") for a in ("a2c", "dqn")]


def field(lines, name):
    for line in lines:
        if line.startswith(name + ":"):
            return line.split(":", 1)[1].strip()
    return None


def check_run(run_id, seed, alpha, eps, xml, algo, default_duration, out_text):
    algo_name, _, policy, settings = ALGOS[algo]
    problems = []
    log = LOGS / f"run_{run_id}.log"
    if not log.exists():
        return ["no run log"]
    with open(log, encoding="utf-8", errors="replace") as fh:
        head = [next(fh, "").strip() for _ in range(70)]
    tail = log.read_bytes()[-800:].decode("utf-8", "replace")
    if "Model saved" not in tail:
        problems.append("no 'Model saved'")
    expected = {
        "FIX_FALSE_ACCEPT": "true", "BUDGET_IN_MASK": "false", "FIX_FINAL_STEP": "false",
        "SHAPING_FIX": "true (gamma 1, progress term on)", "MAX_EPISODE_STEPS": "300",
        "DEFAULT_DURATION": default_duration, "SHIELD_DISABLED": "false", "VIOLATION_FIX": "false",
        "Truncation fix": "on (step limit -> truncated)", "Gamma": "1.0", "Seed": str(seed),
        "Total Steps": str(STEPS), "Entropy Coef": "0.1", "Experiment ID": run_id,
        "Dead ends": "terminated, not accepting (D1)", "Policy": policy, "Partway starts": None, "Violations": None,
    }
    for name, want in expected.items():
        got = field(head, name)
        if got != want:
            problems.append(f"{name}={got!r}, wanted {want!r}")
    if field(head, settings) is None:
        problems.append(f"no '{settings}' line")
    if not (field(head, "Using XML") or "").endswith(xml):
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
        rows = illegal = 0
        with open(traces[0], newline="", encoding="utf-8", errors="replace") as fh:
            for row in csv.DictReader(fh):
                rows += 1
                illegal += row["action_compliant"].strip().lower() != "true"
        if rows != STEPS:
            problems.append(f"{rows} trace rows, wanted {STEPS}")
        if illegal:
            problems.append(f"{illegal} forbidden actions chosen in a masked run")
    if len(glob.glob(glob.escape(str(TB / f"exp_{run_id}_")) + "*")) != 1:
        problems.append("TensorBoard dir count")
    models = glob.glob(str(MODELS / glob.escape(f"{algo_name}_exp_{run_id}_")) + "*")
    if len(models) != 1:
        problems.append(f"{len(models)} model files")
    elif algo == "tab":
        if json.load(open(models[0]))["gamma"] != 1.0:
            problems.append("tabular gamma is not 1")
    else:
        data = json.loads(zipfile.ZipFile(models[0]).read("data"))
        if abs(data["gamma"] - 1.0) > 1e-9:
            problems.append(f"model gamma {data['gamma']}")
        if algo == "a2c" and (data["n_steps"], data["n_epochs"], data["batch_size"], data["gae_lambda"]) != (5, 1, 5, 1.0):
            problems.append("A2C settings in the model differ")
        if algo == "dqn" and (data["target_update_interval"], data["buffer_size"]) != (1000, 100000):
            problems.append("DQN settings in the model differ")
    return problems


total = bad = 0
for g, algo, base, xml, pairs, default_duration in JOBS:
    job = f"{g}_{algo}"
    out_file = LOGS / f"sweep_{PREFIX.lower()}_{job}.out"
    out_text = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
    name = f"{PREFIX}_{base}_{ALGOS[algo][1]}_fixA2A3D1_shapeFix_g1p0" + ("_defDur1" if default_duration == "1" else "")
    ok = 0
    for seed in SEEDS:
        for alpha, eps in pairs:
            weights = f"a{float(alpha)}_b{float(eps)}".replace(".", "p")
            run_id = f"{name}_s{seed}_{weights}_kunlim"
            total += 1
            problems = check_run(run_id, seed, alpha, eps, xml, algo, default_duration, out_text)
            if problems:
                bad += 1
                print(f"PROBLEM {run_id}: " + "; ".join(problems))
            else:
                ok += 1
    print(f"{job}: {ok} of {len(SEEDS) * len(pairs)} OK ({name})")
print(f"Total: {total - bad} of {total} OK" + ("" if bad else ": every run finished, with the intended settings"))
sys.exit(1 if bad else 0)
