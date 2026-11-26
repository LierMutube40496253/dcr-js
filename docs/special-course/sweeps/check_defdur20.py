"""Check every run of ~/sweeps_defdur20.sh: finished, and with the intended switches.

    python check_defdur20.py <dcr-gymnasium-agent/python dir> [--smoke]

--smoke checks the short test (prefix FDSMOKE_, seed 1, 6,000 steps) and compares it with the PS_ control:
the control settings must repeat the PS_ run row for row, and the default-duration run must choose the same
actions until the first update, with each step's reward 0.5 lower.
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
PREFIX = "FDSMOKE" if SMOKE else "FD"
SEEDS = [1] if SMOKE else [1, 2, 3, 4]
STEPS, ROWS = (6000, 6144) if SMOKE else (100000, 100352)
FIRST_ROLLOUT = 2048
TAIL = "masked_fixA2A3D1_shapeFix_g1p0"
# job, run-id name, DEFAULT_DURATION as the adapter prints it
JOBS = [("defdur", f"{PREFIX}_Synth20_{TAIL}_defDur1", "1")]
if SMOKE:
    JOBS.append(("ctrl", f"{PREFIX}_Synth20_ctrl_{TAIL}", "off"))


def field(lines, name):
    for line in lines:
        if line.startswith(name + ":"):
            return line.split(":", 1)[1].strip()
    return None


def trace_file(run_id):
    return glob.glob(glob.escape(str(LOGS / f"train_trace_exp_{run_id}_")) + "*.csv")


def read_rows(path, limit=None):
    rows = []
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        for r in csv.DictReader(fh):
            rows.append(r)
            if limit and len(rows) == limit:
                break
    return rows


def check_run(run_id, seed, default_duration, out_text):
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
        "DEFAULT_DURATION": default_duration,
        "Truncation fix": "on (step limit -> truncated)", "Gamma": "1.0", "Seed": str(seed),
        "Total Steps": str(STEPS), "Entropy Coef": "0.1", "Experiment ID": run_id,
        "Dead ends": "terminated, not accepting (D1)", "Policy": "MaskablePPO (adapter action mask)",
        "Partway starts": None,
    }
    for name, want in expected.items():
        got = field(head, name)
        if got != want:
            problems.append(f"{name}={got!r}, wanted {want!r}")
    if not (field(head, "Using XML") or "").endswith("Synthetic_chain_20.xml"):
        problems.append(f"graph {field(head, 'Using XML')!r}")
    run_line = re.search(rf"\[RUN\] {re.escape(run_id)} \|.*alpha=(\S+) eps=(\S+) seed=(\d+) steps=(\d+)", out_text)
    if not run_line:
        problems.append("no [RUN] line")
    elif (float(run_line[1]), float(run_line[2]), int(run_line[3]), int(run_line[4])) != (0.5, 0.5, seed, STEPS):
        problems.append(f"[RUN] line says {run_line.groups()}")
    if f"[OK] {run_id} " not in out_text:
        problems.append("no [OK] line")
    traces = trace_file(run_id)
    if len(traces) != 1:
        problems.append(f"{len(traces)} traces")
    else:
        rows = read_rows(traces[0])
        if len(rows) != ROWS:
            problems.append(f"{len(rows)} trace rows, wanted {ROWS}")
        illegal = sum(r["action_compliant"].strip().lower() != "true" for r in rows)
        if illegal:
            problems.append(f"{illegal} illegal moves in a masked run")
        wrong = sum((r["event_duration"] not in ("1", "1.0")) for r in rows) if default_duration == "1" else \
            sum(r["event_duration"] != "" for r in rows)
        if wrong:
            problems.append(f"{wrong} rows with an unexpected event_duration")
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
for job, name, default_duration in JOBS:
    out_file = LOGS / f"sweep_{PREFIX.lower()}_{job}.out"
    out_text = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
    ok = 0
    for seed in SEEDS:
        run_id = f"{name}_s{seed}_a0p5_b0p5_kunlim"
        total += 1
        problems = check_run(run_id, seed, default_duration, out_text)
        if problems:
            bad += 1
            print(f"PROBLEM {run_id}: " + "; ".join(problems))
        else:
            ok += 1
    print(f"{job}: {ok} of {len(SEEDS)} OK ({name})")

if SMOKE:
    control = read_rows(trace_file(f"PS_Synth20_{TAIL}_s1_a0p5_b0p5_kunlim")[0], ROWS)
    ctrl = read_rows(trace_file(f"FDSMOKE_Synth20_ctrl_{TAIL}_s1_a0p5_b0p5_kunlim")[0])
    same = sum(a == b for a, b in zip(control, ctrl))
    print(f"control settings vs PS_ control: {same} of {len(ctrl)} rows identical")
    bad += same != len(ctrl)
    rows = read_rows(trace_file(f"FDSMOKE_Synth20_{TAIL}_defDur1_s1_a0p5_b0p5_kunlim")[0])
    first = rows[:FIRST_ROLLOUT]
    same_action = sum(a["action_idx"] == b["action_idx"] for a, b in zip(control, first))
    lower = sum(abs(float(a["reward"]) - float(b["reward"]) - 0.5) < 1e-6 for a, b in zip(control, first))
    later = sum(a["action_idx"] == b["action_idx"] for a, b in zip(control[FIRST_ROLLOUT:], rows[FIRST_ROLLOUT:]))
    print(f"default duration: same action as control in {same_action} of {FIRST_ROLLOUT} rows before the first update, "
          f"reward 0.5 lower in {lower}; same action in {later} of {len(rows) - FIRST_ROLLOUT} after")
    bad += same_action != FIRST_ROLLOUT or lower != FIRST_ROLLOUT
print(f"Total: {total - bad} of {total} OK" + ("" if bad else ": every run finished, with the intended switches"))
sys.exit(1 if bad else 0)
