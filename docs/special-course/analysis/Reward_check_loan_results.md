# Reward check on the Loan Application (runs 4 Nov 2026, 88 runs, all OK)

Both with A2 + A3 fixes, weights (w, 1 - w), w = 0, 0.1, ..., 1 (w = cost weight), seeds 1-4.
new = --shaping-fix, gamma 1. sofA1 = Sofia's reward + A1 fix, gamma 0.99.
Window = final 20%, really accepted cases. Script: analysis/reward_check_loan.py.

| w | new: cost / duration / Expert% | sofA1: cost / duration / Expert% |
| --- | --- | --- |
| 0.0 | 3,319 / 489 / 93.8 | 3,085 / 551 / 82.4 |
| 0.1 | 3,234 / 508 / 91.6 | 3,068 / 571 / 80.9 |
| 0.2 | 3,095 / 593 / 83.5 | 3,052 / 597 / 79.3 |
| 0.3 | 3,011 / 609 / 82.5 | 2,922 / 699 / 72.9 |
| 0.4 | 2,715 / 751 / 71.6 | 2,633 / 757 / 68.4 |
| 0.5 | 1,961 / 1,173 / 44.8 | 2,042 / 1,101 / 48.2 |
| 0.6 | 1,666 / 1,405 / 31.3 | 1,642 / 1,332 / 35.4 |
| 0.7 | 1,426 / 1,529 / 21.2 | 1,496 / 1,480 / 30.6 |
| 0.8 | 1,260 / 1,626 / 12.2 | 1,406 / 1,586 / 21.9 |
| 0.9 | 1,234 / 1,665 / 9.2 | 1,355 / 1,627 / 18.3 |
| 1.0 | 1,212 / 1,673 / 7.4 | 1,272 / 1,605 / 17.0 |

(cost and duration: mean of the accepted cases; Expert%: share of all activities done by an Expert)

- Both: 100% acceptance; 26 Pareto points in every seed (her original runs: 25.75 +/- 0.50, thesis
  26.25 +/- 0.5); the same cheapest (1,092, 1,632) and fastest (3,120, 408) points in every seed.
- New reward follows the weights more strongly at the ends: time-focused (w = 0) 11% faster
  (489 vs 551 min, Expert 94% vs 82%); cost-focused (w = 1) 5% cheaper (1,212 vs 1,272, Expert
  7% vs 17%). In the middle both are similar.
- No version makes a loan decision (0-0.4% of cases): the model issue M1 is unchanged.
