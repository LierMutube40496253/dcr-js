"""
Test r (options for the E1.5 DQN check and the E1.8 fixed-penalty variant; run ids for the sweep):
1. run_local.py --print-ids prints the ids and runs nothing: --dqn-final-eps adds eps<X>, --violation-price 150
   adds vp150, gamma 0.99 adds no g tag; --dqn-final-eps without --algo maskable_dqn is refused.
2. Masked DQN on the Expense Report, 2,000 steps, w = 0.5, through run_local.py: without the option the saved
   model has final epsilon 0.05 and gamma 1 (as the AL_ runs); with --gamma 0.99 --dqn-final-eps 0.01 it has
   0.01 and 0.99. No forbidden action in either run.
3. node-adapter/scripts/visited_states.ts replays the first run's trace: the replayed pending counts agree with
   the logged ones at every step, at most 17 full and 5 abstract states (the reachable counts, test q).
Port 5027, a few minutes; its files are deleted afterwards.

    cd dcr-gymnasium-agent/python
    python scripts/special_course_tests/test_r_run_options.py
"""
import csv
import glob
import json
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

PY_DIR = Path(__file__).resolve().parents[2]
ROOT = PY_DIR.parents[1]
DIAGRAMS = ROOT / "app" / "public" / "examples" / "diagrams"
LOGS, TB, MODELS = PY_DIR / "scripts" / "logs", PY_DIR / "dcr_tensorboard", PY_DIR / "models"
BASE = "TESTR"
EXP = str(DIAGRAMS / "Expense_Report_Diaz.xml")
BASELINE = ["--shaping-fix", "--fix-false-accept", "--truncation-fix", "--fix-dead-end"]


def local(*extra):
    return subprocess.run([sys.executable, "scripts/run_local.py", "--graph", EXP, "--base", BASE,
                           "--pairs", "0.5,0.5", "--seeds", "1", *extra], cwd=PY_DIR, capture_output=True, text=True)


def cleanup():
    for f in glob.glob(str(LOGS / f"*{BASE}_*")) + glob.glob(str(MODELS / f"*{BASE}_*")):
        Path(f).unlink()
    for d in glob.glob(str(TB / f"*{BASE}_*")):
        shutil.rmtree(d, ignore_errors=True)


def main():
    ok = True
    cases = [
        (["--algo", "maskable_dqn", "--gamma", "1.0", *BASELINE], f"{BASE}_maskedDQN_fixA2A3D1_shapeFix_g1p0_s1_a0p5_b0p5_kunlim"),
        (["--algo", "maskable_dqn", "--gamma", "1.0", "--dqn-final-eps", "0.01", *BASELINE],
         f"{BASE}_maskedDQN_fixA2A3D1_shapeFix_g1p0_eps0p01_s1_a0p5_b0p5_kunlim"),
        (["--algo", "maskable_dqn", *BASELINE], f"{BASE}_maskedDQN_fixA2A3D1_shapeFix_s1_a0p5_b0p5_kunlim"),
        (["--gamma", "1.0", *BASELINE, "--shield-off", "--violation-fix", "--violation-price", "150"],
         f"{BASE}_fixA2A3D1_shapeFix_g1p0_shieldOff_violFix_vp150_s1_a0p5_b0p5_kunlim"),
        (["--algo", "maskable_ppo", "--gamma", "1.0", *BASELINE, "--obs-abstraction", "enabled_pending"],
         f"{BASE}_masked_fixA2A3D1_shapeFix_g1p0_absEP_s1_a0p5_b0p5_kunlim"),
    ]
    before = set(glob.glob(str(LOGS / "*")))
    for args, want in cases:
        r = local(*args, "--print-ids")
        good = r.returncode == 0 and r.stdout.strip() == want
        print(f"ids: {r.stdout.strip()}: {'ok' if good else 'WRONG, expected ' + want}")
        ok &= good
    r = local("--algo", "maskable_ppo", "--dqn-final-eps", "0.01", "--print-ids")
    good = r.returncode != 0 and "--dqn-final-eps needs" in r.stderr
    good &= set(glob.glob(str(LOGS / "*"))) == before  # --print-ids wrote nothing
    print(f"--dqn-final-eps with PPO refused, nothing written: {'ok' if good else 'WRONG'}")
    ok &= good

    cleanup()
    runs = [([], 0.05, 1.0, f"{BASE}_maskedDQN_fixA2A3D1_shapeFix_g1p0_s1_a0p5_b0p5_kunlim"),
            (["--dqn-final-eps", "0.01"], 0.01, 0.99, f"{BASE}_maskedDQN_fixA2A3D1_shapeFix_eps0p01_s1_a0p5_b0p5_kunlim")]
    first_trace = None
    for extra, eps, gamma, run_id in runs:
        g = ["--gamma", "1.0"] if gamma == 1.0 else []
        r = local("--steps", "2000", "--port", "5027", "--algo", "maskable_dqn", *g, *BASELINE, *extra)
        trace = glob.glob(str(LOGS / f"train_trace_exp_{run_id}_*.csv"))
        model = glob.glob(str(MODELS / f"maskable_dqn_exp_{run_id}_*"))
        if r.returncode != 0 or len(trace) != 1 or len(model) != 1:
            print(r.stdout[-1500:], r.stderr[-1500:])
            print(f"{run_id}: run failed or files missing")
            ok = False
            continue
        rows = list(csv.DictReader(open(trace[0], newline="")))
        data = json.loads(zipfile.ZipFile(model[0]).read("data"))
        illegal = sum(x["action_compliant"] != "True" for x in rows)
        good = len(rows) == 2000 and illegal == 0 and data["exploration_final_eps"] == eps and data["gamma"] == gamma
        print(f"DQN {extra or 'default'}: {len(rows)} steps, {illegal} forbidden, final epsilon "
              f"{data['exploration_final_eps']}, gamma {data['gamma']}: {'ok' if good else 'WRONG'}")
        ok &= good
        first_trace = first_trace or trace[0]

    if first_trace:
        out = Path(tempfile.mkdtemp(prefix="testr_")) / "visited.json"
        npx = shutil.which("npx") or "npx"
        subprocess.run([npx, "tsx", "scripts/visited_states.ts", EXP, str(out), first_trace],
                       cwd=ROOT / "node-adapter", capture_output=True, text=True, check=True)
        v = json.loads(out.read_text())["results"][0]
        shutil.rmtree(out.parent, ignore_errors=True)
        good = v["pendingMismatches"] == 0 and 0 < v["full"] <= 17 and 0 < v["abstract"] <= 5
        print(f"replay: {v['steps']} steps, {v['pendingMismatches']} mismatches, {v['full']} full, "
              f"{v['abstract']} abstract states: {'ok' if good else 'WRONG'}")
        ok &= good
    cleanup()
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
