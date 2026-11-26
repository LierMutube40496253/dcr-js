"""Check every run of ~/sweeps_e18.sh: finished, and with the intended switches.

    python check_e18.py <dcr-gymnasium-agent/python dir> [--smoke]

--smoke checks the short test (prefix SVSMOKE_, seed 1, 2,000 steps, w = 0.5).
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
PREFIX = "SVSMOKE" if SMOKE else "SV"
SEEDS = [1] if SMOKE else [1, 2, 3, 4]
STEPS, ROWS = (2000, 2048) if SMOKE else (100000, 100352)
W3 = [(0.5, 0.5)] if SMOKE else [(0.0, 1.0), (0.5, 0.5), (1.0, 0.0)]
GRAPHS = [("exp", "Expense", "Expense_Report_Diaz.xml", W3), ("loan", "LoanApp", "LoanApp_junior_senior.xml", W3),
          ("m05", "Mined05", "Mined_05_SyntheticReviewLarge.xml", W3),
          ("m09", "Mined09", "Mined_09_LargeBankTransaction.xml", [(0.5, 0.5)])]
VARIANTS = {"shield": "", "mask": "", "penalty": "_shieldOff_violFix", "lagrange": "_shieldOff_violFix_lagI1L3"}


def field(lines, name):
    for line in lines:
        if line.startswith(name + ":"):
            return line.split(":", 1)[1].strip()
    return None


def check_run(run_id, seed, alpha, eps, xml, variant, out_text):
    problems = []
    log = LOGS / f"run_{run_id}.log"
    if not log.exists():
        return ["no run log"]
    with open(log, encoding="utf-8", errors="replace") as fh:
        head = [next(fh, "").strip() for _ in range(70)]
    if "Model saved" not in log.read_bytes()[-500:].decode("utf-8", "replace"):
        problems.append("no 'Model saved'")
    shield_off = variant in ("penalty", "lagrange")
    expected = {
        "FIX_FALSE_ACCEPT": "true", "BUDGET_IN_MASK": "false", "FIX_FINAL_STEP": "false",
        "SHAPING_FIX": "true (gamma 1, progress term on)", "MAX_EPISODE_STEPS": "300", "DEFAULT_DURATION": "off",
        "SHIELD_DISABLED": "true" if shield_off else "false",
        "VIOLATION_FIX": ("true (price 10)" if variant == "penalty" else "true (price 1)") if shield_off else "false",
        "Truncation fix": "on (step limit -> truncated)", "Gamma": "1.0", "Seed": str(seed),
        "Total Steps": str(STEPS), "Entropy Coef": "0.1", "Experiment ID": run_id,
        "Dead ends": "terminated, not accepting (D1)",
        "Policy": "MaskablePPO (adapter action mask)" if variant == "mask" else "PPO (no action masking)",
        "Violations": "priced as legal steps plus a violation price (VIOLATION_FIX)" if shield_off else None,
        "Lagrangian": "lambda_0 1.0, lr 3.0, target 0 violations per step" if variant == "lagrange" else None,
        "Partway starts": None,
    }
    for name, want in expected.items():
        got = field(head, name)
        if got != want:
            problems.append(f"{name}={got!r}, wanted {want!r}")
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
        with open(traces[0], newline="", encoding="utf-8", errors="replace") as fh:
            reader = csv.DictReader(fh)
            rows = violations = blocked = 0
            for row in reader:
                rows += 1
                violations += row["intercepted_reason"] == "violation"
                blocked += row["intercepted_reason"] == "dcr_illegal"
            columns = reader.fieldnames or []
        if rows != ROWS:
            problems.append(f"{rows} trace rows, wanted {ROWS}")
        if shield_off != ("violation_price" in columns):
            problems.append("violation columns present/absent wrongly")
        if variant == "mask" and (violations or blocked):
            problems.append(f"masked run with {violations} violations, {blocked} blocked")
        if variant == "shield" and violations:
            problems.append(f"shield run with {violations} executed violations")
        if shield_off and blocked:
            problems.append(f"shield-off run with {blocked} blocked moves")
    lag = glob.glob(glob.escape(str(LOGS / f"lagrange_exp_{run_id}_")) + "*.csv")
    if len(lag) != (1 if variant == "lagrange" else 0):
        problems.append(f"{len(lag)} lagrange logs")
    elif lag:
        with open(lag[0], newline="") as fh:
            n = len(list(csv.DictReader(fh)))
        if n != ROWS // 2048 + 1:
            problems.append(f"{n} lagrange rows, wanted {ROWS // 2048 + 1}")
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
for short, base, xml, pairs in GRAPHS:
    for variant, tag in VARIANTS.items():
        job = f"{short}_{variant}"
        out_file = LOGS / f"sweep_{PREFIX.lower()}_{job}.out"
        out_text = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
        name = f"{PREFIX}_{base}{'_masked' if variant == 'mask' else ''}_fixA2A3D1_shapeFix_g1p0{tag}"
        ok = 0
        for seed in SEEDS:
            for alpha, eps in pairs:
                weights = f"a{float(alpha)}_b{float(eps)}".replace(".", "p")
                run_id = f"{name}_s{seed}_{weights}_kunlim"
                total += 1
                problems = check_run(run_id, seed, alpha, eps, xml, variant, out_text)
                if problems:
                    bad += 1
                    print(f"PROBLEM {run_id}: " + "; ".join(problems))
                else:
                    ok += 1
        print(f"{job}: {ok} of {len(SEEDS) * len(pairs)} OK ({name})")
print(f"Total: {total - bad} of {total} OK" + ("" if bad else ": every run finished, with the intended switches"))
sys.exit(1 if bad else 0)
