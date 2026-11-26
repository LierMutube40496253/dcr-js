# E1.1 Expense Report reproduction, 21 Oct 2026

Setup: her code (special-course branch, fe01d1c), Windows, run_local.py, seed 1, 100,352 steps,
MAX_EPISODE_STEPS 300, STEP_PENALTY -1.5, ent_coef 0.1. Window = episodes ending in the final
20% of training. Script: analysis/expense_vs_table63.py.
P1 = FillOut>Approve>PayOut (cost 50, 10,500 min). P2 = FillOut>Withdraw (710, 2,700).
D = FillOut>Approve>Withdraw (735, 9,900), valid but dominated.

| alpha, eps | Accept (ours / thesis) | P1 % (ours / thesis) | P2 % (ours / thesis) | D % (ours) | Median cost, duration (ours / thesis) |
| --- | --- | --- | --- | --- | --- |
| 0, 0 | 100 / 100 | 48.2 / 41 | 0.7 / 1 | 44.5 | 70, 10,500 / 735, 9,900 |
| 1, 0 | 100 / 100 | 41.5 / 44 | 0.3 / 0 | 54.4 | 735, 9,900 / 735, 10,500 |
| 0, 1 | 100 / 100 | 0.5 / 0 | 91.4 / 98 | 0.5 | 710, 2,700 / 710, 2,700 |
| 0.5, 0.5 | 100 / 100 | 6.9 / 2 | 80.6 / 79 | 8.4 | 710, 2,700 / 710, 2,700 |
| 2, 0.5 | 100 / 100 | 3.3 / 2 | 96.3 / 95 | 0.1 | 710, 2,700 / 710, 2,700 |
| 0.5, 2 | 100 / 100 | 4.5 / 0 | 76.2 / 90 | 5.3 | 710, 2,700 / 710, 2,700 |

- Illegal-action share over the whole run: 4.47-8.70% (thesis 6.1.2: 4.4-8.7%).
- Episodes with zero illegal attempts in the window: 86.0-99.4% (thesis Table 6.2: 85.9-99.6%,
  but the low values fall on different weight pairs).
- False acceptances (A3, accepting with events still pending): 0 in all runs. Longest episode
  in the window: 25 steps, far below the 100-legal-step trigger.
- Both medians at (0,0) sit between P1 and D because the two are almost 50/50; the cost-focused
  agent picks the dominated Withdraw ending more often than the cheap one, as predicted by A1.
- Run time: 8-10 min per run (thesis 9.4.1: 13.6 min per configuration on her machine).
