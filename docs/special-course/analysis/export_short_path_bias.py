"""Export, for sharing: one row per episode ending in the final 20% of training, for the reward-comparison runs.

    python export_short_path_bias.py <dcr-gymnasium-agent/python/scripts/logs> <out_dir>

Writes <out_dir>/episodes.csv. The README and the zip are made by the caller.
"""
import csv
import glob
import re
import sys
from pathlib import Path

LOGS, OUT = Path(sys.argv[1]), Path(sys.argv[2])
T = lambda x: str(x).strip().lower() in ("true", "1")
# run-id stem -> (reward version, graph name, agent)
FAMILIES = [
    ("ExpenseReport_Diaz_fixA2A3_shapeFix_g1p0", "new", "Expense Report", "PPO with shield"),
    ("ExpenseReport_Diaz_fixA1A2A3", "sofia_A1", "Expense Report", "PPO with shield"),
    ("LoanApp_roles_fixA2A3_shapeFix_g1p0", "new", "Loan Application (Junior/Expert roles)", "PPO with shield"),
    ("LoanApp_roles_fixA1A2A3", "sofia_A1", "Loan Application (Junior/Expert roles)", "PPO with shield"),
    ("RW_Mined09_masked_fixA2A3_shapeFix_g1p0", "new", "Mined graph 09 (Large Bank Transaction)", "masked PPO"),
    ("RW_Mined09_masked_fixA1A2A3", "sofia_A1", "Mined graph 09 (Large Bank Transaction)", "masked PPO"),
    ("FD_Synth20_masked_fixA2A3D1_shapeFix_g1p0_defDur1", "new", "Synthetic chain 20 (duration 1 per activity)", "masked PPO"),
    ("PS_Synth20_masked_fixA2A3D1_shapeFix_g1p0", "new", "Synthetic chain 20 (no durations)", "masked PPO"),
]
COLUMNS = ["reward_version", "graph", "agent", "w", "seed", "episode", "end_timestep", "accepted", "end_reason",
           "steps", "blocked_attempts", "trace", "roles", "expert_share", "cost", "duration"]

OUT.mkdir(parents=True, exist_ok=True)
rows_written = 0
with open(OUT / "episodes.csv", "w", newline="", encoding="utf-8") as fh:
    writer = csv.DictWriter(fh, fieldnames=COLUMNS)
    writer.writeheader()
    for stem, version, graph, agent in FAMILIES:
        pattern = re.compile(re.escape(stem) + r"_s(\d)_a([\dp]+)_b([\dp]+)_kunlim_\d{8}T\d{6}\.csv$")
        for path in sorted(glob.glob(str(LOGS / f"train_trace_exp_{stem}_s*.csv"))):
            m = pattern.search(Path(path).name)
            if not m:
                continue
            seed, w = int(m[1]), float(m[2].replace("p", "."))
            with open(path, newline="", encoding="utf-8", errors="replace") as tf:
                rows = list(csv.DictReader(tf))
            total = int(rows[-1]["global_timestep"])
            labels, roles, blocked, ep = [], [], 0, 0
            for r in rows:
                if T(r["action_compliant"]):
                    labels.append(r["action_label"])
                    roles.append(r.get("action_role", ""))
                else:
                    blocked += 1
                if T(r["done"]):
                    ep += 1
                    end = int(r["global_timestep"])
                    if end > 0.8 * total:
                        accepted = T(r["accepting"]) and float(r["pending_after"] or 0) == 0
                        reason = ("accepted" if accepted else "dead end" if T(r.get("dead_end", ""))
                                  else "step limit" if T(r["max_step_reached"]) else "other")
                        has_roles = any(roles)
                        writer.writerow({
                            "reward_version": version, "graph": graph, "agent": agent, "w": w, "seed": seed,
                            "episode": ep, "end_timestep": end, "accepted": int(accepted), "end_reason": reason,
                            "steps": len(labels), "blocked_attempts": blocked, "trace": " > ".join(labels),
                            "roles": " > ".join(roles) if has_roles else "",
                            "expert_share": round(sum(x == "Expert" for x in roles) / len(roles), 4) if has_roles and roles else "",
                            "cost": round(float(r["episode_cost"] or 0), 4),
                            "duration": round(float(r["episode_duration"] or 0), 4)})
                        rows_written += 1
                    labels, roles, blocked = [], [], 0
            print(f"{Path(path).name}: episodes {ep}", flush=True)
print(f"rows written: {rows_written}")
