# Default duration and the late fall, Synthetic_chain_20 (run 6 Nov 2026, 4 runs, all OK, prefix FD_)

Setup: code 0bb8e71, WSL, run_local.py, masked, no partway starts, w = 0.5, seeds 1-4, 100,352 steps,
gamma 1, entropy 0.1, --shaping-fix --fix-false-accept --truncation-fix --fix-dead-end, --default-duration 1.
Sweep time 15:20-15:43 (23 min, one run at a time, 5-6 min each).
Checked with check_defdur20.py: 4 of 4 finished, with the intended switches and event_duration 1 on every row.
Control, not rerun: PS_Synth20_masked_fixA2A3D1_shapeFix_g1p0_s{1-4} (same settings, no durations). In the smoke
test the control settings repeated that run in 6,144 of 6,144 rows.
Report script: `analysis/e1_4b_decay_check.py <logs> "duration test"`.

On a chain every event gets duration 1 and the largest duration is 1, so each legal step costs
(1 - w) x 1 / 1 = 0.5 at w = 0.5. In effect it is a step penalty of 0.5.

All figures are episodes from the initial marking, during training, with actions sampled from the policy.

## Result in short
**The fall disappears.** Every seed is at 99.9-100% in the final 20%, with 6-7.5 steps per case, at gamma 1.
**One caveat:** entropy rose a little in the last 10% in seeds 2 and 3, while acceptance stayed at 100%.

## Accepted, final 20% of training, per seed
| Version | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Episodes in window |
| --- | --- | --- | --- | --- | --- |
| Control | 81.5 | 88.7 | 34.1 | 85.6 | 85-248 |
| Default duration 1 | 100.0 | 100.0 | 99.9 | 100.0 | 2,696-3,335 |
| Gamma 0.99, for reference (FT_ runs) | 100.0 | 100.0 | 99.9 | 100.0 | 2,811-3,764 |

## Over training (mean of 4 seeds, per 10% of training)
Accepted %:
| Version | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Control | 27.1 | 65.4 | 92.6 | 99.4 | 99.8 | 99.9 | 99.1 | 88.3 | 79.8 | 60.5 |
| Default duration 1 | 26.8 | 73.8 | 88.0 | 96.2 | 99.6 | 100.0 | 100.0 | 100.0 | 100.0 | 100.0 |

Legal steps per accepted case (minimum 5):
| Version | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Control | 114.6 | 111.9 | 72.5 | 27.5 | 11.8 | 14.8 | 24.5 | 59.1 | 66.4 | 94.1 |
| Default duration 1 | 111.1 | 117.5 | 95.0 | 62.0 | 21.9 | 10.2 | 7.3 | 7.3 | 6.3 | 6.9 |

Policy entropy:
| Version | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Control | 2.54 | 2.44 | 2.30 | 2.02 | 1.50 | 1.50 | 1.67 | 2.09 | 2.21 | 2.33 |
| Default duration 1 | 2.53 | 2.41 | 2.27 | 2.12 | 1.85 | 1.43 | 1.04 | 0.89 | 0.68 | 0.86 |

Episodes from the initial marking (mean per run):
| Version | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Control | 40 | 59 | 138 | 438 | 826 | 662 | 424 | 172 | 112 | 66 |
| Default duration 1 | 41 | 64 | 100 | 239 | 525 | 969 | 1,380 | 1,438 | 1,573 | 1,478 |

Last two windows per seed, default duration 1:
| Seed | Accepted % | Steps per case | Entropy |
| --- | --- | --- | --- |
| 1 | 100.0, 100.0 | 6.1, 7.7 | 0.77, 0.74 |
| 2 | 100.0, 100.0 | 7.4, 7.5 | 0.77, 1.17 |
| 3 | 99.9, 100.0 | 5.7, 6.0 | 0.49, 0.83 |
| 4 | 99.9, 100.0 | 5.9, 6.3 | 0.68, 0.70 |

No dead ends in any run. 61-71 episodes per run hit the 300-step limit, against 86-154 in the control.

## What this shows
1. **A price on each step is enough, at gamma 1.** With a step costing 0.5, the policy keeps finishing and stays
   near the shortest case. This supports the explanation in E1_4b_fall_test_results.md: the fall comes from a
   long finish being worth as much as a short one, and the entropy bonus only sets how fast the policy drifts.
2. **Slower early, steadier late.** The early windows are slower than the control (96.2% against 99.4% at 40%),
   and the cases are longer until 50%. From 60% on it is at 100% while the control falls.
3. **Close to gamma 0.99 on this graph**, with gamma kept at 1: the same final acceptance, slightly longer cases
   (6.9 against 5.8 steps in the last window) and slightly higher entropy (0.86 against 0.60).

Limits: 4 seeds and 100,000 steps; the small entropy rise in seeds 2 and 3 at the end is not enough to judge
whether a fall would come later.

## What it means for the other graphs (from Graph_costs_durations.md; not run)
- Every graph we train on except the chains has both a cost and a duration on every event. So every legal step
  already has a price at every w, except "request loan" in Loan_Application_Diaz (cost 0, duration 0).
- **So the late fall is a chain problem** among our graphs.
- **But the price can be much smaller than 0.5**, and whether a small price is enough is untested. The cheapest
  step is 0.014 on the Expense Report at w = 1 (cost 10 / 700) and 0.0013 on LoanApp at w = 1 (cost 1 / 767).
  Masked Mined 09 stayed at 99.7% at gamma 1, but nobody checked its windows for a late fall.
- On a chain the flag adds nothing at w = 1, where the duration weight is 0. Chains have no costs, so w changes
  nothing else there; running chains at w = 0.5 keeps the penalty.
