"""
Test s (greedy evaluation of saved models, scripts/eval_greedy.py):
1. Run ids are rebuilt exactly: for one run of each job of ~/sweeps_gaps.sh (PA_, DC_ gamma 0.99, DC_ eps 0.01,
   SV_ vp150, AB_) and of the older experiments (SV_ masked, shielded PPO, Lagrangian; AL_ A2C, DQN, tabular Q;
   PS_/PD_/PT_ partway; AB_ chain 40), the id that run_local.py makes is parsed back by eval_greedy.parse_run,
   and the rebuilt arguments give the same tag, the same adapter environment and the same trainer settings.
2. --check-only on all saved models with the default prefixes: every model's settings are rebuilt and agree with
   its run log (skipped if no saved models are present).
3. Three saved models are played (port 5028), with known results: tabular Q on the Expense Report (w = 0.5,
   seed 1) accepts in 2 steps at the exact optimum; MaskablePPO on LoanApp (SV_, w = 0.5, seed 1) accepts in
   5 steps at the exact optimum; masked DQN on Mined 05 (AL_, w = 0.5, seed 1) does not accept: it repeats one
   event until the 300-step limit. Their final-20% training columns equal analysis/E1_5_algorithms_results.md
   (gap 0.009, 14.04 and 0.114). Three more models must play without error (shielded PPO on the Expense
   Report, shield off with the Lagrangian price on LoanApp, abstract observation on Mined 09).
Output goes to a temporary folder and is deleted. About a minute.

    cd dcr-gymnasium-agent/python
    python scripts/special_course_tests/test_s_eval_greedy.py
"""
import csv
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PY_DIR = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PY_DIR / "scripts"))
import eval_greedy as eg  # noqa: E402
import run_local  # noqa: E402

D = run_local.ROOT / "app" / "public" / "examples" / "diagrams"
BASELINE = ["--shaping-fix", "--fix-false-accept", "--truncation-fix", "--fix-dead-end"]
TRACE = "../../docs/special-course/analysis/data/E1_4b_trace_Synthetic_chain_60_short.json"
JOBS = [  # (graph, base, pair, switches): one per sweep job
    ("synthetic/Synthetic_chain_60.xml", "PA_Synth60", "0.5,0.5", "--gamma 1.0 --algo maskable_ppo --obs-abstraction "
     f"enabled_pending --default-duration 1 --partway-starts trace --partway-trace-file {TRACE} --partway-step 1 "
     "--partway-timelimit-factor 3"),
    ("Expense_Report_Diaz.xml", "DC_Expense", "0.5,0.5", "--gamma 0.99 --algo maskable_dqn"),
    ("LoanApp_junior_senior.xml", "DC_LoanApp", "0.5,0.5", "--gamma 1.0 --algo maskable_dqn --dqn-final-eps 0.01"),
    ("Mined_05_SyntheticReviewLarge.xml", "SV_Mined05", "0.5,0.5",
     "--gamma 1.0 --shield-off --violation-fix --violation-price 150"),
    ("Expense_Report_Diaz.xml", "AB_Expense", "1,0", "--gamma 1.0 --algo maskable_ppo --obs-abstraction enabled_pending"),
    ("LoanApp_junior_senior.xml", "SV_LoanApp", "0.5,0.5", "--gamma 1.0 --algo maskable_ppo"),
    ("LoanApp_junior_senior.xml", "SV_LoanApp", "0.5,0.5", "--gamma 1.0"),
    ("LoanApp_junior_senior.xml", "SV_LoanApp", "0.5,0.5",
     "--gamma 1.0 --shield-off --violation-fix --lagrange --lagrange-init 1 --lagrange-lr 3"),
    ("Expense_Report_Diaz.xml", "AL_Expense", "0,1", "--gamma 1.0 --algo maskable_a2c"),
    ("Expense_Report_Diaz.xml", "AL_Expense", "0,1", "--gamma 1.0 --algo tabular_q"),
    ("synthetic/Synthetic_chain_40.xml", "PS_Synth40", "0.5,0.5", "--gamma 1.0 --partway-starts random"),
    ("synthetic/Synthetic_chain_80.xml", "PS_Synth80", "0.5,0.5", "--gamma 1.0 --algo maskable_ppo --default-duration 1 "
     f"--partway-starts trace --partway-trace-file {TRACE} --partway-step 4"),
    ("synthetic/Synthetic_chain_40.xml", "AB_Synth40", "0.5,0.5",
     "--gamma 1.0 --algo maskable_ppo --default-duration 1 --obs-abstraction enabled_pending"),
]
TRAINER_FIELDS = ("algo", "truncation_fix", "gamma", "fix_dead_end", "obs_abstraction", "shield_off", "k")
PLAY = {"AL_Expense_tabQ_fixA2A3D1_shapeFix_g1p0_s1_a0p5_b0p5_kunlim": dict(accepted="True", steps="2", gap=0.0, train_gap=0.009),
        "SV_LoanApp_masked_fixA2A3D1_shapeFix_g1p0_s1_a0p5_b0p5_kunlim": dict(accepted="True", steps="5", gap=0.0, train_gap=0.114),
        "AL_Mined05_maskedDQN_fixA2A3D1_shapeFix_g1p0_s1_a0p5_b0p5_kunlim": dict(accepted="False", steps="300", gap=None, train_gap=14.04)}
MORE = ["SV_Expense_fixA2A3D1_shapeFix_g1p0_s1_a0p5_b0p5_kunlim",
        "SV_LoanApp_fixA2A3D1_shapeFix_g1p0_shieldOff_violFix_lagI1L3_s1_a0p5_b0p5_kunlim",
        "AB_Mined09_masked_fixA2A3D1_shapeFix_g1p0_absEP_s1_a0p5_b0p5_kunlim"]


def main():
    ok = True
    parser = run_local.build_parser()
    # 1. run ids rebuilt
    for graph, base, pair, switches in JOBS:
        cli = ["--graph", str(D / graph), "--base", base, "--pairs", pair, "--seeds", "2"] + BASELINE + switches.split()
        made = parser.parse_args(cli)
        run_local.check_args(parser, made)
        run_id = run_local.make_exp_id(base, 2, *run_local.parse_pairs(pair)[0], made.k, run_local.switch_tag(made))
        b, tag, rebuilt_cli, seed, alpha, eps, k = eg.parse_run(run_id)
        back = parser.parse_args(["--graph", str(D / graph), "--base", b] + rebuilt_cli)
        run_local.check_args(parser, back)
        same = (b == base and tag == run_local.switch_tag(made) == run_local.switch_tag(back) and seed == 2
                and run_local.adapter_env(made, D / graph, alpha, eps) == run_local.adapter_env(back, D / graph, alpha, eps)
                and all(getattr(made, f) == getattr(back, f) for f in TRAINER_FIELDS))
        print(f"1. {'PASS' if same else 'FAIL'} {run_id}")
        ok &= same

    # 2. all saved models in scope
    r = subprocess.run([sys.executable, "scripts/eval_greedy.py", "--check-only"], cwd=PY_DIR, capture_output=True,
                       text=True, encoding="utf-8")
    last = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-500:]
    if r.stdout.startswith("0 models"):
        print("2. SKIP no saved models")
    else:
        n = last.split()
        good = r.returncode == 0 and n[0] == "settings" and n[3] == n[5] and "[SKIP]" not in r.stdout
        print(f"2. {'PASS' if good else 'FAIL'} {last}")
        ok &= good

    # 3. play saved models
    out = Path(tempfile.mkdtemp(prefix="test_s_"))
    try:
        r = subprocess.run([sys.executable, "scripts/eval_greedy.py", "--port", "5028", "--out-dir", str(out),
                            "--match", ",".join(list(PLAY) + MORE)], cwd=PY_DIR, capture_output=True, text=True,
                           encoding="utf-8")
        rows = {}
        for f in out.glob("greedy_*.csv"):
            rows.update({row["run"]: row for row in csv.DictReader(open(f, encoding="utf-8"))})
        if not rows:
            print("3. FAIL no output\n" + r.stdout[-2000:] + r.stderr[-2000:])
            return 1
        for run, want in PLAY.items():
            row = rows.get(run)
            good = (row is not None and row["status"] == "ok" and row["accepted"] == want["accepted"]
                    and row["steps"] == want["steps"] and row["compliant"] == "True"
                    and (row["gap"] == "" if want["gap"] is None else abs(float(row["gap"]) - want["gap"]) < 1e-6)
                    and abs(float(row["train_gap"]) - want["train_gap"]) < 0.006)
            print(f"3. {'PASS' if good else 'FAIL'} {run}: accepted {row and row['accepted']}, steps "
                  f"{row and row['steps']}, gap {row and row['gap']!r}, train gap {row and row['train_gap']}")
            ok &= good
        for run in MORE:
            row = rows.get(run)
            good = row is not None and row["status"] == "ok" and row["steps"] not in ("", "0")
            print(f"3. {'PASS' if good else 'FAIL'} {run} played: status {row and row['status']}, accepted "
                  f"{row and row['accepted']}, compliant {row and row['compliant']}, steps {row and row['steps']}, "
                  f"blocked {row and row['blocked']}, violations {row and row['violations']}")
            ok &= good
        md = sorted(p.name for p in out.glob("*.md"))
        good = md == ["greedy_AB.md", "greedy_AL.md", "greedy_SV.md"]
        print(f"3. {'PASS' if good else 'FAIL'} md tables {md}")
        ok &= good
    finally:
        shutil.rmtree(out, ignore_errors=True)
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
