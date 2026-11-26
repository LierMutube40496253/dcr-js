# Reward check on larger graphs (runs 4-5 Nov 2026, 144 runs, all OK, prefix RW_)

All with A2 + A3 fixes, seeds 1-4, 100,352 steps. "Sofia" = her reward + A1 fix, gamma 0.99.
"New" = --shaping-fix, gamma 1. Window = final 20%; real acceptance = no included event pending.
Script: analysis/reward_check_larger.py (synth | m05 | m09).

## Synthetic chains (no costs; weights irrelevant; PPO unmasked)
Real acceptance, final 20%, per seed (legal steps per episode in brackets):
| Version | Synth20 | Synth40 |
| --- | --- | --- |
| Sofia + A1 | 99.4 (35), 91.2 (37), 99.3 (8), 98.7 (33) | 0, 0, 0, 0 (1 real completion in all runs) |
| New, gamma 1 | 99.1 (15), 98.3 (25), 99.0 (16), 97.7 (99) | 0, 0, 1.4, 0 |
| New, no progress | 98.9 (12), 87.1 (123), 97.5 (15), 98.5 (84) | 0 (one completion), 0, 0, 0 |
| New, gamma 0.999 | 93.9 (95), 96.6 (40), 99.6 (10), 98.7 (33) | 0, 0, 1.4, 0 |
- Synth20: all versions learn in 4 of 4 seeds. No sign that removing the step penalty causes
  wandering overall; episode length varies by seed in every version (shortest path is 5).
- Synth40: no version solves it. That is the open problem for E1.4b (partway starts).

## Mined 05 (14 events, PPO, weights w = 0 ... 1)
Both versions: 100% acceptance, about 6.2 steps per case (minimum 6), front of 2 points in every
seed: (335, 410) and (339, 387). The two trade-off points differ very little, so the weight has
almost no effect. No difference between the versions.

## Mined 09 (113 events, masked PPO, weights (0,1), (0.5,0.5), (1,0))
| w | Sofia: cost / duration / steps | New: cost / duration / steps |
| --- | --- | --- |
| 0 (time) | 3,085 / 3,739 / 56 | 3,170 / 3,621 / 59 |
| 0.5 | 3,133 / 3,831 / 58 | 2,970 / 3,723 / 55 |
| 1 (cost) | 3,115 / 3,857 / 58 | 2,943 / 3,747 / 56 |
Acceptance 99.7% for both (shortest path 51 steps).
- New reward follows the weights: the cost-focused agent is cheaper than the time-focused one
  (2,943 vs 3,170) and the time-focused one faster (3,621 vs 3,747). With Sofia's reward the
  cost-focused agent is not cheaper than the time-focused one (3,115 vs 3,085).
- Best points found: new (2,786, 3,601) in every seed, which beats Sofia's cheapest (2,874, 3,702)
  on both cost and duration; best duration 3,481-3,499 vs 3,515-3,545.

## Decision (rule set on 4 Nov: correct where the answer is known, not worse elsewhere)
Correct where known (Expense prediction; Loan extremes), equal on Mined 05 and Synth20, better on
Mined 09, both fail on Synth40. Adopt the new reward (--shaping-fix, gamma 1, progress on) with
A2 + A3 as the baseline for all later Study 1 experiments. gamma 0.999 and no-progress gave no
advantage (no-progress had the one weak Synth20 seed).
