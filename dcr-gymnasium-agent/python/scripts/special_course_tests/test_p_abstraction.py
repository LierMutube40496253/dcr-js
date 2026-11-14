"""
Test p (E1.6 observation abstraction, --obs-abstraction enabled_pending), Expense Report and LoanApp:
1. Off: the observation is her 3 bits per event (included, executed, pending), unchanged.
2. On: 2 bits per event, (enabled, included-and-pending). Enabled = some action of the event is allowed by the
   adapter's mask (LoanApp: either role). Checked against the adapter's mask and state after every step of a
   masked random walk.
3. Two markings with the same enabled set and the same included-pending set but different executed sets give the
   same observation with the switch on, and different observations with it off.

    cd dcr-gymnasium-agent/python
    python scripts/special_course_tests/test_p_abstraction.py
"""
import random
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

from _adapter import adapter, DIAGRAMS

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from envs.dcr_env import DCRGymEnv  # noqa: E402


def expected(env, state, mask):
    inc, pen = set(state.get("included", [])), set(state.get("pending", []))
    out = []
    for ev in env.event_list:
        out += [int(any(mask[i] for i, p in enumerate(env.event_role_pairs) if p["event"] == ev)), int(ev in inc and ev in pen)]
    return out


def main():
    tmp = Path(tempfile.mkdtemp(prefix="testp_"))
    ok = True
    for graph, port in (("Expense_Report_Diaz.xml", 5026), ("LoanApp_junior_senior.xml", 5026)):
        with adapter(DIAGRAMS / graph, port, tmp / f"{graph}.log", SHAPING_FIX="1", SHAPING_GAMMA="1", FIX_FALSE_ACCEPT="1") as url:
            full = DCRGymEnv(node_url=url, truncation_fix=True)
            obs, _ = full.reset()
            n = len(full.event_list)
            ok &= obs.shape == (3 * n,)
            env = DCRGymEnv(node_url=url, truncation_fix=True, obs_abstraction="enabled_pending")
            rng = random.Random(1)
            checked = 0
            for episode in range(20):
                obs, _ = env.reset()
                for _ in range(40):
                    mask = env.action_masks()
                    if not mask.any():
                        break
                    obs, _, term, trunc, info = env.step(rng.choice(list(np.flatnonzero(mask))))
                    res = info["engine_result"]
                    good = list(obs) == expected(env, res["state"], info["action_mask"])
                    ok &= good and obs.shape == (2 * n,)
                    checked += 1
                    if term or trunc:
                        break
            print(f"{graph}: off {3 * n} bits, on {2 * n} bits; {checked} steps checked against mask and state")
            # same enabled and included-pending sets, different executed sets
            state_a = {"included": list(env.event_list), "executed": [], "pending": []}
            state_b = {"included": list(env.event_list), "executed": list(env.event_list[:2]), "pending": []}
            mask = [1] * len(env.event_role_pairs)
            same_on = list(env._state_to_obs(state_a, None, mask)) == list(env._state_to_obs(state_b, None, mask))
            same_off = list(full._state_to_obs(state_a)) == list(full._state_to_obs(state_b))
            print(f"  two markings differing only in executed: same observation on {same_on}, off {same_off}")
            ok &= same_on and not same_off
    shutil.rmtree(tmp, ignore_errors=True)
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
