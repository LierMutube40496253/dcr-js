"""Check every run of ~/sweeps_4nov_rw.sh: finished, and with the intended switches.

    python check_4nov_rw.py <dcr-gymnasium-agent/python dir> [--smoke]

--smoke checks the short test copy of the sweep (prefix SMOKE_, seed 1, one pair per version).
"""
import glob
import re
import sys
from pathlib import Path

PY_DIR = Path(sys.argv[1])
SMOKE = "--smoke" in sys.argv
LOGS, TB, MODELS = PY_DIR / "scripts" / "logs", PY_DIR / "dcr_tensorboard", PY_DIR / "models"
PREFIX = "SMOKE_" if SMOKE else "RW_"
SEEDS = [1] if SMOKE else [1, 2, 3, 4]
STEPS, ROWS = (64, 2048) if SMOKE else (100000, 100352)

SWEEP = [(0.3, 0.7)] if SMOKE else [(i / 10, round(1 - i / 10, 1)) for i in range(11)]
HALF = [(0.5, 0.5)]
THREE = [(0.0, 1.0)] if SMOKE else [(0.0, 1.0), (0.5, 0.5), (1.0, 0.0)]

# version: run-id tag, FIX_FINAL_STEP, SHAPING_FIX log text, gamma line in the trainer log (None = 0.99)
FINAL = ("fixA1A2A3", "true", "false", None)
SHAPE = ("fixA2A3_shapeFix_g1p0", "false", "true (gamma 1, progress term on)", "1.0")
NOPROG = ("fixA2A3_shapeFixNoProg_g1p0", "false", "true (gamma 1, progress term off)", "1.0")
SHAPE999 = ("fixA2A3_shapeFix_g0p999", "false", "true (gamma 0.999, progress term on)", "0.999")

JOBS = [
    ("m05_a", "Mined05", SWEEP, FINAL, False), ("m05_b", "Mined05", SWEEP, SHAPE, False),
    ("s20_a", "Synth20", HALF, FINAL, False), ("s20_b", "Synth20", HALF, SHAPE, False),
    ("s20_c", "Synth20", HALF, NOPROG, False), ("s20_d", "Synth20", HALF, SHAPE999, False),
    ("s40_a", "Synth40", HALF, FINAL, False), ("s40_b", "Synth40", HALF, SHAPE, False),
    ("s40_c", "Synth40", HALF, NOPROG, False), ("s40_d", "Synth40", HALF, SHAPE999, False),
    ("m09_a", "Mined09", THREE, FINAL, True), ("m09_b", "Mined09", THREE, SHAPE, True),
]
GRAPH = {"Mined05": "Mined_05_SyntheticReviewLarge.xml", "Mined09": "Mined_09_LargeBankTransaction.xml",
         "Synth20": "Synthetic_chain_20.xml", "Synth40": "Synthetic_chain_40.xml"}


def field(lines, name):
    """Value of a 'NAME:   value' line of the adapter or trainer start-up output."""
    for line in lines:
        if line.startswith(name + ":"):
            return line.split(":", 1)[1].strip()
    return None


def check_run(run_id, seed, alpha, eps, tag_spec, masked, base, out_text):
    tag, final, shaping, gamma = tag_spec
    problems = []
    log = LOGS / f"run_{run_id}.log"
    if not log.exists():
        return [f"no run log"]
    with open(log, encoding="utf-8", errors="replace") as fh:
        head = [next(fh, "").strip() for _ in range(60)]
    if "Model saved" not in log.read_bytes()[-500:].decode("utf-8", "replace"):
        problems.append("no 'Model saved'")
    expected = {
        "FIX_FALSE_ACCEPT": "true", "BUDGET_IN_MASK": "false", "FIX_FINAL_STEP": final, "SHAPING_FIX": shaping,
        "MAX_EPISODE_STEPS": "300", "STEP_PENALTY": "-1.5", "Truncation fix": "on (step limit -> truncated)",
        "Gamma": gamma, "Seed": str(seed), "Total Steps": str(STEPS), "Entropy Coef": "0.1",
        "Policy": "MaskablePPO (adapter action mask)" if masked else "PPO (no action masking)",
        "Experiment ID": run_id,
    }
    for name, want in expected.items():
        got = field(head, name)
        if got != want:
            problems.append(f"{name}={got!r}, wanted {want!r}")
    using = field(head, "Using XML") or ""
    if not using.endswith(GRAPH[base]):
        problems.append(f"graph {using!r}")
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
        with open(traces[0], "rb") as fh:
            rows = sum(1 for _ in fh) - 1
        if rows != ROWS:
            problems.append(f"{rows} trace rows, wanted {ROWS}")
    if len(glob.glob(glob.escape(str(TB / f"exp_{run_id}_")) + "*")) != 1:
        problems.append("TensorBoard dir count")
    if len(glob.glob(str(MODELS / "*") + glob.escape(f"exp_{run_id}_") + "*.zip")) != 1:
        problems.append("model count")
    return problems


total = bad = 0
for job, base, pairs, spec, masked in JOBS:
    out_file = LOGS / f"sweep_4nov_rw_{job}.out" if not SMOKE else LOGS / f"sweep_smoke_{job}.out"
    out_text = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
    ok = 0
    for seed in SEEDS:
        for alpha, eps in pairs:
            weights = f"a{float(alpha)}_b{float(eps)}".replace(".", "p")
            middle = ("masked_" if masked else "") + spec[0]
            run_id = f"{PREFIX}{base}_{middle}_s{seed}_{weights}_kunlim"
            total += 1
            problems = check_run(run_id, seed, alpha, eps, spec, masked, base, out_text)
            if problems:
                bad += 1
                print(f"PROBLEM {run_id}: " + "; ".join(problems))
            else:
                ok += 1
    print(f"{job}: {ok} of {len(SEEDS) * len(pairs)} OK ({PREFIX}{base}_{('masked_' if masked else '') + spec[0]})")
print(f"Total: {total - bad} of {total} OK" + ("" if bad else ": every run finished, with the intended switches"))
sys.exit(1 if bad else 0)
