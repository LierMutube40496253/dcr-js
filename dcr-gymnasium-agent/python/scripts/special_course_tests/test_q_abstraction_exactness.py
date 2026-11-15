"""
Test q (E1.6 exactness check, node-adapter/scripts/abstraction_check.ts), no training:
1. Expense Report: 17 reachable markings (E1.3), 5 abstract states; the best objective from the initial marking
   equals exact_optimum.ts at w = 0, 0.5, 1; no merged group has markings with different best futures.
2. LoanApp with roles: 283 markings, 94 abstract states; at every w, 8 merged groups have markings with
   different best futures and no shared optimal action, 3 of them on an optimal route; the "best shared action"
   policy still reaches the optimum from the initial marking (gap 0).
3. The refinement --variant pending_executed removes every such group on LoanApp (116 states).
4. Mined 05: 200 markings, 31 abstract states, exact.

    cd dcr-gymnasium-agent/python
    python scripts/special_course_tests/test_q_abstraction_exactness.py
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PY_DIR = Path(__file__).resolve().parents[2]
ROOT = PY_DIR.parents[1]
DIAGRAMS = ROOT / "app" / "public" / "examples" / "diagrams"


def tsx(script, graph, *extra):
    out = Path(tempfile.mkdtemp(prefix="testq_")) / "out.json"
    npx = shutil.which("npx") or "npx"
    subprocess.run([npx, "tsx", f"scripts/{script}", str(graph), str(out), *extra],
                   cwd=ROOT / "node-adapter", capture_output=True, text=True, check=True)
    result = json.loads(out.read_text())
    shutil.rmtree(out.parent, ignore_errors=True)
    return result


def main():
    ok = True
    exp = DIAGRAMS / "Expense_Report_Diaz.xml"
    r = tsx("abstraction_check.ts", exp)
    e = {o["w"]: o["objective"] for o in tsx("exact_optimum.ts", exp)["optima"]}
    j0 = {x["w"]: x["J0"] for x in r["byWeight"]}
    good = (r["nodes"], r["fullStates"], r["abstractStates"]) == (17, 17, 5)
    good &= all(abs(j0[w] - e[w]) < 1e-9 for w in (0, 0.5, 1))
    good &= all(x["mergedWithDifferentJ"] == 0 and x["harmful"] == 0 for x in r["byWeight"])
    print(f"Expense: {r['nodes']} markings, {r['abstractStates']} abstract; J0 {j0} vs exact {e}; "
          f"harmful {[x['harmful'] for x in r['byWeight']]}: {'ok' if good else 'WRONG'}")
    ok &= good

    loan = DIAGRAMS / "LoanApp_junior_senior.xml"
    r = tsx("abstraction_check.ts", loan)
    e = {o["w"]: o["objective"] for o in tsx("exact_optimum.ts", loan)["optima"]}
    by = r["byWeight"]
    good = (r["nodes"], r["abstractStates"]) == (283, 94)
    good &= all((x["harmful"], x["harmfulOnOptimalRoute"]) == (8, 3) for x in by)
    good &= all(abs(x["J0"] - e[x["w"]]) < 1e-9 and abs(x["greedyAbstractPolicy"]["gap"]) < 1e-9 for x in by)
    print(f"LoanApp: {r['nodes']} markings, {r['abstractStates']} abstract; harmful "
          f"{[(x['harmful'], x['harmfulOnOptimalRoute']) for x in by]}; policy gaps "
          f"{[round(x['greedyAbstractPolicy']['gap'], 9) for x in by]}: {'ok' if good else 'WRONG'}")
    ok &= good

    r = tsx("abstraction_check.ts", loan, "--variant", "pending_executed")
    good = r["abstractStates"] == 116 and all(x["harmful"] == 0 and x["mergedWithDifferentJ"] == 0 for x in r["byWeight"])
    print(f"LoanApp, pending_executed: {r['abstractStates']} states, harmful {[x['harmful'] for x in r['byWeight']]}: "
          f"{'ok' if good else 'WRONG'}")
    ok &= good

    r = tsx("abstraction_check.ts", DIAGRAMS / "Mined_05_SyntheticReviewLarge.xml")
    good = (r["nodes"], r["abstractStates"]) == (200, 31) and all(x["harmful"] == 0 for x in r["byWeight"])
    print(f"Mined 05: {r['nodes']} markings, {r['abstractStates']} abstract, harmful "
          f"{[x['harmful'] for x in r['byWeight']]}: {'ok' if good else 'WRONG'}")
    ok &= good
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
