# Late-fall check on the earlier new-reward runs (9 Nov 2026, existing logs only)

Runs: the 3-4 Nov reward checks with `--shaping-fix --gamma 1.0` (A2 + A3, no D1, no default duration), seeds
1-4, 100,352 steps, at w = 0, 0.5, 1. Expense, LoanApp and Mined 05 with PPO (unmasked, shield); Mined 09
masked. Script: `analysis/late_fall_check.py`. Accepted = 0 pending at the end; every episode starts at the
initial marking.

**Result: no late fall anywhere.** Acceptance is 100% in every 10% window, every seed and every w. Steps per
case are flat or falling in the last windows. Entropy stays low (0.2-1.3) and does not climb back.

| Graph, w | Accepted %, all windows | Steps per case, windows 1 / 5 / 8 / 10 | Entropy, windows 5 / 10 |
| --- | --- | --- | --- |
| Expense, 0 | 100 | 3.6 / 2.1 / 2.1 / 2.0 | 0.29 / 0.37 |
| Expense, 0.5 | 100 | 3.6 / 2.4 / 2.1 / 2.1 | 0.39 / 0.28 |
| Expense, 1 | 100 | 3.6 / 3.0 / 3.5 / 3.4 | 0.61 / 0.35 |
| LoanApp, 0 | 100 | 15.3 / 5.9 / 5.8 / 5.6 | 1.47 / 0.85 |
| LoanApp, 0.5 | 100 | 15.3 / 5.7 / 5.5 / 5.3 | 1.50 / 1.25 |
| LoanApp, 1 | 100 | 15.4 / 6.0 / 5.7 / 5.4 | 1.45 / 0.80 |
| Mined 05, 0 | 100 | 9.8 / 6.3 / 6.2 / 6.1 | 0.70 / 0.75 |
| Mined 05, 0.5 | 100 | 9.7 / 6.3 / 6.3 / 6.1 | 0.73 / 0.51 |
| Mined 05, 1 | 100 | 9.8 / 6.3 / 6.2 / 6.2 | 0.69 / 0.54 |
| Mined 09, 0 | 100 | 74.5 / 59.8 / 59.0 / 58.7 | 0.42 / 0.36 |
| Mined 09, 0.5 | 100 | 74.2 / 58.5 / 55.9 / 55.6 | 0.43 / 0.34 |
| Mined 09, 1 | 100 | 74.4 / 57.7 / 55.5 / 55.7 | 0.43 / 0.34 |

- **Expense at w = 1 is not wandering.** Steps rise from 2.1 to 3.4 because the agent moves to the 3-step cheap
  path P1: mean cost per case falls from 706 to 61 over the same windows.
- **At w = 1 a tiny step price is enough here**, at least up to 100,000 steps: 0.014 at the cheapest on Expense,
  0.0013 on LoanApp.
- **Limits:**
  - These graphs are easy to finish. A random walk accepts often, and the Mined graphs accept after one step,
    so a fall would show mainly as longer cases.
  - The unmasked runs also pay -10 for blocked moves, a second pressure that the masked chains do not have.
  - Mined 09 is the masked case, and it shows no fall either.
