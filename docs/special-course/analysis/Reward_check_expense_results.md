# Reward check on the Expense Report (runs 3 Nov 2026, 132 runs, all OK)

All with A2 + A3 fixes, weights (w, 1 - w) for w = 0, 0.1, ..., 1, seeds 1-4, 100,352 steps.
(a) new reward (--shaping-fix, gamma 1); (b) same without progress term; (c) Sofia's reward + A1,
gamma 0.99. Window = final 20%; shares of really accepted episodes; mean of 4 seeds.
Script: analysis/reward_check_expense.py. Acceptance 100% everywhere.

Prediction (METHOD_NOTES 3 Nov): (a) and (b): cheap path P1 for w > 0.535, fast path P2 below,
dominated D never. (c): P2 at every w (P1 would need w > 1.28).

| w | (a) P1 / P2 / D | (b) P1 / P2 / D | (c) P1 / P2 / D |
| --- | --- | --- | --- |
| 0.0 | 0.4 / 96.3 / 1.0 | 1.4 / 90.5 / 2.7 | 3.0 / 87.0 / 0.6 |
| 0.1 | 0.9 / 90.2 / 0.9 | 1.5 / 87.4 / 0.8 | 0.3 / 94.5 / 0.2 |
| 0.2 | 0.2 / 91.2 / 0.3 | 0.7 / 94.9 / 0.6 | 0.6 / 91.0 / 0.3 |
| 0.3 | 1.4 / 89.4 / 0.0 | 0.7 / 89.4 / 0.4 | 1.8 / 95.0 / 0.2 |
| 0.4 | 2.5 / 90.4 / 0.0 | 1.5 / 96.0 / 0.2 | 2.0 / 92.9 / 0.0 |
| 0.5 | 3.0 / 87.4 / 0.1 | 1.5 / 96.3 / 0.0 | 0.2 / 97.2 / 0.0 |
| 0.6 | 72.5 / 18.0 / 0.2 | 86.5 / 4.3 / 0.2 | 1.4 / 90.4 / 0.1 |
| 0.7 | 59.6 / 25.2 / 0.5 | 60.9 / 23.1 / 2.2 | 1.1 / 97.1 / 0.0 |
| 0.8 | 66.9 / 0.6 / 0.3 | 89.9 / 0.3 / 0.3 | 6.1 / 88.6 / 0.2 |
| 0.9 | 75.0 / 0.6 / 0.1 | 60.5 / 23.7 / 1.6 | 1.9 / 95.2 / 0.1 |
| 1.0 | 70.3 / 0.3 / 0.1 | 79.8 / 0.4 / 1.1 | 3.2 / 93.0 / 0.0 |

Findings
- The new reward follows the prediction: the switch from P2 to P1 happens between w = 0.5 and
  0.6, D stays near 0. Both Pareto points are found again, now because the reward ranks them
  correctly. Sofia's reward with A1 never prefers P1, as predicted.
- Not every seed converges: (a) w = 0.7 one seed stays on P2 (P1 0%); (b) w = 0.9 one seed (1%).
- Above w = 0.6 the shares of P1 + P2 + D do not reach 100%: 20-35% of accepted cases follow other
  (longer) traces. To check: which traces, and whether the greedy policy picks P1.
- The progress term makes no clear difference on this 2-3 step graph (expected: shaping should
  matter on long graphs). The test that matters for it is on the larger graphs.
