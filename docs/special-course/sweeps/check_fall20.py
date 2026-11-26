"""Check every run of ~/sweeps_fall20.sh: finished, and with the intended switches.

    python check_fall20.py <dcr-gymnasium-agent/python dir> [--smoke]

--smoke checks the short test (prefix FTSMOKE_, seed 1, 6,000 steps) and compares it with the PS_ control:
the control settings must repeat the PS_ run row for row, including after learning updates, and both
versions must choose the same actions as the control until the first update (same seed, same start policy).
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
PREFIX = "FTSMOKE" if SMOKE else "FT"
SEEDS = [1] if SMOKE else [1, 2, 3, 4]
STEPS, ROWS = (6000, 6144) if SMOKE else (100000, 100352)
FIRST_ROLLOUT = 2048
# job, setting in the run id, entropy coefficient, gamma as printed by the trainer and by the adapter, g tag
JOBS = [("ent001", "ent0p01", "0.01", "1.0", "1", "_g1p0"), ("gam099", "gam0p99", "0.1", "0.99", "0.99", "")]
if SMOKE:
    JOBS.append(("ctrl", "ctrl", "0.1", "1.0", "1", "_g1p0"))


def field(lines, name):
    for line in lines:
        if line.startswith(name + ":"):
            return line.split(":", 1)[1].strip()
    return None


def trace_file(run_id):
    return glob.glob(glob.escape(str(LOGS / f"train_trace_exp_{run_id}_")) + "*.csv")


def read_rows(path, limit=None):
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        rows = []
        for r in csv.DictReader(fh):
            rows.append(r)
            if limit and len(rows) == limit:
                break
    return rows


def check_run(run_id, seed, ent, gamma, adapter_gamma, out_text):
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
        "SHAPING_FIX": f"true (gamma {adapter_gamma}, progress term on)", "MAX_EPISODE_STEPS": "300",
        "Truncation fix": "on (step limit -> truncated)", "Seed": str(seed),
        # the trainer prints a Gamma line only when gamma is not its default 0.99
        "Gamma": None if gamma == "0.99" else gamma,
        "Total Steps": str(STEPS), "Entropy Coef": ent, "Experiment ID": run_id,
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
        if "dead_end" not in rows[0]:
            problems.append("no dead_end column")
        if "start_type" in rows[0]:
            problems.append("start_type column in a run without partway starts")
        illegal = sum(r["action_compliant"].strip().lower() != "true" for r in rows)
        if illegal:
            problems.append(f"{illegal} illegal moves in a masked run")
    if glob.glob(glob.escape(str(LOGS / f"partway_frontier_exp_{run_id}_")) + "*.csv"):
        problems.append("frontier log in a run without partway starts")
    if len(glob.glob(glob.escape(str(TB / f"exp_{run_id}_")) + "*")) != 1:
        problems.append("TensorBoard dir count")
    models = glob.glob(str(MODELS / "*") + glob.escape(f"exp_{run_id}_") + "*.zip")
    if len(models) != 1:
        problems.append("model count")
    else:
        # what the agent really used, from the saved model
        with zipfile.ZipFile(models[0]) as z:
            data = json.loads(z.read("data"))
        if abs(data["gamma"] - float(gamma)) > 1e-9:
            problems.append(f"model gamma {data['gamma']}, wanted {gamma}")
        if abs(data["ent_coef"] - float(ent)) > 1e-9:
            problems.append(f"model ent_coef {data['ent_coef']}, wanted {ent}")
    return problems


total = bad = 0
for job, tag, ent, gamma, adapter_gamma, g_tag in JOBS:
    out_file = LOGS / f"sweep_{PREFIX.lower()}_{job}.out"
    out_text = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
    name = f"{PREFIX}_Synth20_{tag}_masked_fixA2A3D1_shapeFix{g_tag}"
    ok = 0
    for seed in SEEDS:
        run_id = f"{name}_s{seed}_a0p5_b0p5_kunlim"
        total += 1
        problems = check_run(run_id, seed, ent, gamma, adapter_gamma, out_text)
        if problems:
            bad += 1
            print(f"PROBLEM {run_id}: " + "; ".join(problems))
        else:
            ok += 1
    print(f"{job}: {ok} of {len(SEEDS)} OK ({name})")

if SMOKE:
    control = read_rows(trace_file("PS_Synth20_masked_fixA2A3D1_shapeFix_g1p0_s1_a0p5_b0p5_kunlim")[0], ROWS)
    keep = lambda r: {k: v for k, v in r.items()}
    ctrl = read_rows(trace_file("FTSMOKE_Synth20_ctrl_masked_fixA2A3D1_shapeFix_g1p0_s1_a0p5_b0p5_kunlim")[0])
    same = sum(keep(a) == keep(b) for a, b in zip(control, ctrl))
    print(f"control settings vs PS_ control: {same} of {len(ctrl)} rows identical")
    bad += same != len(ctrl)
    for label, run in (("entropy 0.01", "FTSMOKE_Synth20_ent0p01_masked_fixA2A3D1_shapeFix_g1p0_s1_a0p5_b0p5_kunlim"),
                       ("gamma 0.99", "FTSMOKE_Synth20_gam0p99_masked_fixA2A3D1_shapeFix_s1_a0p5_b0p5_kunlim")):
        rows = read_rows(trace_file(run)[0])
        first = sum(a["action_idx"] == b["action_idx"] for a, b in zip(control[:FIRST_ROLLOUT], rows))
        later = sum(a["action_idx"] == b["action_idx"] for a, b in zip(control[FIRST_ROLLOUT:], rows[FIRST_ROLLOUT:]))
        print(f"{label}: same action as control in {first} of {FIRST_ROLLOUT} rows before the first update, "
              f"{later} of {len(rows) - FIRST_ROLLOUT} after")
        bad += first != FIRST_ROLLOUT
        if label.startswith("gamma"):
            neutral = next(r for r in rows if r["progress_delta"] and int(r["pending_before"]) > 0
                           and r["pending_before"] == r["pending_after"] and r["accepting"].strip().lower() != "true")
            print(f"gamma 0.99, step with {neutral['pending_before']} pending, none resolved: reward {neutral['reward']} "
                  f"(expected 0.02 x pending)")
print(f"Total: {total - bad} of {total} OK" + ("" if bad else ": every run finished, with the intended switches"))
sys.exit(1 if bad else 0)
