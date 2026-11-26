"""Check every run of ~/sweeps_gaps.sh: finished, and with the intended switches.

    python check_gaps.py <dcr-gymnasium-agent/python dir> [--smoke]
"""
import csv
import glob
import json
import sys
import zipfile
from pathlib import Path

PY_DIR = Path(sys.argv[1])
SMOKE = "--smoke" in sys.argv
LOGS, TB, MODELS = PY_DIR / "scripts" / "logs", PY_DIR / "dcr_tensorboard", PY_DIR / "models"
X, TAG = ("GSMOKE_", "gsmoke") if SMOKE else ("", "gaps")
S1, S2 = (2000, 2000) if SMOKE else (100000, 300000)
SEEDS, SEEDS2 = ([1], [1]) if SMOKE else ([1, 2, 3, 4], [1, 2])
WS = [(0.5, 0.5)] if SMOKE else [(0.0, 1.0), (0.5, 0.5), (1.0, 0.0)]
PPO_ROWS = {2000: 2048, 100000: 100352, 300000: 301056}
GRAPHS = {"Expense": "Expense_Report_Diaz.xml", "LoanApp": "LoanApp_junior_senior.xml",
          "Mined05": "Mined_05_SyntheticReviewLarge.xml"}
MASKED_PPO, DQN, PPO = "MaskablePPO (adapter action mask)", \
    "Masked DQN (invalid actions excluded in action choice and target max)", "PPO (no action masking)"
OBS = "enabled_pending (enabled and included-pending bits per event; E1.6)"


def wtag(a, b):
    return f"a{a}_b{b}".replace(".", "p")


# group, run id, xml, steps, expected header fields, checks
RUNS = []
for n in (60, 80):
    for s in SEEDS2:
        RUNS.append(("pa", f"{X}PA_Synth{n}_masked_fixA2A3D1_shapeFix_g1p0_defDur1_psTraceTL3_absEP_s{s}_a0p5_b0p5_kunlim",
                     f"Synthetic_chain_{n}.xml", S2, s,
                     {"Policy": MASKED_PPO, "Gamma": "1.0", "Observation": OBS, "DEFAULT_DURATION": "1",
                      "Partway starts": "trace", "Partway step": "1", "Partway time limit factor": "3.0"},
                     dict(gamma=1.0, masked=True, frontier=True, trace_len={60: 55, 80: 77}[n])))
for g, xml in GRAPHS.items():
    for s in SEEDS:
        RUNS.append(("dc_g099", f"{X}DC_{g}_maskedDQN_fixA2A3D1_shapeFix_s{s}_a0p5_b0p5_kunlim", xml, S1, s,
                     {"Policy": DQN, "Gamma": None, "DQN check": None}, dict(gamma=0.99, masked=True, eps=0.05, dqn=True)))
        RUNS.append(("dc_eps001", f"{X}DC_{g}_maskedDQN_fixA2A3D1_shapeFix_g1p0_eps0p01_s{s}_a0p5_b0p5_kunlim", xml, S1, s,
                     {"Policy": DQN, "Gamma": "1.0", "DQN check": "final epsilon 0.01 instead of 0.05"},
                     dict(gamma=1.0, masked=True, eps=0.01, dqn=True)))
for g, xml in GRAPHS.items():
    for s in SEEDS:
        RUNS.append(("sv_vp150", f"{X}SV_{g}_fixA2A3D1_shapeFix_g1p0_shieldOff_violFix_vp150_s{s}_a0p5_b0p5_kunlim", xml, S1, s,
                     {"Policy": PPO, "Gamma": "1.0", "SHIELD_DISABLED": "true", "VIOLATION_FIX": "true (price 150)",
                      "Violations": "priced as legal steps plus a violation price (VIOLATION_FIX)"},
                     dict(gamma=1.0, masked=False)))
for g, xml in GRAPHS.items():
    for s in SEEDS:
        for a, b in WS:
            RUNS.append(("ab", f"{X}AB_{g}_masked_fixA2A3D1_shapeFix_g1p0_absEP_s{s}_{wtag(a, b)}_kunlim", xml, S1, s,
                         {"Policy": MASKED_PPO, "Gamma": "1.0", "Observation": OBS},
                         dict(gamma=1.0, masked=True)))


def field(lines, name):
    for line in lines:
        if line.startswith(name + ":"):
            return line.split(":", 1)[1].strip()
    return None


def check_run(run_id, xml, steps, seed, fields, c, out_text):
    problems = []
    log = LOGS / f"run_{run_id}.log"
    if not log.exists():
        return ["no run log"]
    with open(log, encoding="utf-8", errors="replace") as fh:
        head = [next(fh, "").strip() for _ in range(80)]
    if "Model saved" not in log.read_bytes()[-500:].decode("utf-8", "replace"):
        problems.append("no 'Model saved'")
    expected = {"FIX_FALSE_ACCEPT": "true", "MAX_EPISODE_STEPS": "300", "Truncation fix": "on (step limit -> truncated)",
                "Dead ends": "terminated, not accepting (D1)", "Seed": str(seed), "Total Steps": str(steps),
                "Entropy Coef": "0.1", "Experiment ID": run_id, "DEFAULT_DURATION": "off", "SHIELD_DISABLED": "false",
                "VIOLATION_FIX": "false", "Observation": None, "Partway starts": None}
    expected.update(fields)
    for name, want in expected.items():
        got = field(head, name)
        if got != want:
            problems.append(f"{name}={got!r}, wanted {want!r}")
    shaping = field(head, "SHAPING_FIX") or ""
    if not shaping.startswith(f"true (gamma {c['gamma']:g}, progress term on"):
        problems.append(f"SHAPING_FIX={shaping!r}")
    if not (field(head, "Using XML") or "").endswith(xml):
        problems.append(f"graph {field(head, 'Using XML')!r}")
    if c.get("trace_len"):
        traces = json.loads((field(head, "Partway traces") or "[]").replace("'", '"'))
        if [len(t) for t in traces] != [c["trace_len"]]:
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
        want_rows = steps if c.get("dqn") else PPO_ROWS[steps]
        if rows != want_rows:
            problems.append(f"{rows} trace rows, wanted {want_rows}")
        if illegal and c["masked"]:
            problems.append(f"{illegal} forbidden actions in a masked run")
    frontier = glob.glob(glob.escape(str(LOGS / f"partway_frontier_exp_{run_id}_")) + "*.csv")
    if len(frontier) != (1 if c.get("frontier") else 0):
        problems.append(f"{len(frontier)} frontier logs")
    if len(glob.glob(glob.escape(str(TB / f"exp_{run_id}_")) + "*")) != 1:
        problems.append("TensorBoard dir count")
    models = glob.glob(str(MODELS / "*") + glob.escape(f"exp_{run_id}_") + "*.zip")
    if len(models) != 1:
        problems.append(f"{len(models)} models")
    else:
        data = json.loads(zipfile.ZipFile(models[0]).read("data"))
        if abs(data["gamma"] - c["gamma"]) > 1e-9:
            problems.append(f"model gamma {data['gamma']}")
        if "eps" in c and abs(data["exploration_final_eps"] - c["eps"]) > 1e-12:
            problems.append(f"model final epsilon {data['exploration_final_eps']}")
        if not c.get("dqn") and abs(data["ent_coef"] - 0.1) > 1e-9:
            problems.append(f"model ent_coef {data['ent_coef']}")
    return problems


total = bad = 0
by_group = {}
for group, run_id, xml, steps, seed, fields, c in RUNS:
    out_file = LOGS / f"sweep_{TAG}_{group}.out"
    out_text = out_file.read_text(encoding="utf-8", errors="replace") if out_file.exists() else ""
    total += 1
    problems = check_run(run_id, xml, steps, seed, fields, c, out_text)
    ok_, n_ = by_group.get(group, (0, 0))
    by_group[group] = (ok_ + (not problems), n_ + 1)
    if problems:
        bad += 1
        print(f"PROBLEM {run_id}: " + "; ".join(problems))
for group, (ok_, n_) in by_group.items():
    print(f"{group}: {ok_} of {n_} OK")
print(f"Total: {total - bad} of {total} OK" + ("" if bad else ": every run finished, with the intended switches"))
sys.exit(1 if bad else 0)
