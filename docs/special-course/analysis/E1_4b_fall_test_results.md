# Test of the late fall in acceptance, Synthetic_chain_20 (run 5 Nov 2026, 8 runs, all OK, prefix FT_)

Setup: code ea5cffb, WSL, run_local.py, masked, no partway starts, w = 0.5, seeds 1-4, 100,352 steps,
--shaping-fix --fix-false-accept --truncation-fix --fix-dead-end. Sweep time 21:28-22:01 (32 min).
Checked with check_fall20.py: 8 of 8 finished, and the saved models hold the intended gamma and ent_coef.
Report script: `analysis/e1_4b_decay_check.py <logs> "fall test"`.

| Version | Entropy coefficient | Gamma | Runs |
| --- | --- | --- | --- |
| Control (not rerun) | 0.1 | 1 | PS_Synth20_masked_fixA2A3D1_shapeFix_g1p0_s* |
| Entropy test | 0.01 | 1 | FT_Synth20_ent0p01_masked_fixA2A3D1_shapeFix_g1p0_s* |
| Gamma test | 0.1 | 0.99 | FT_Synth20_gam0p99_masked_fixA2A3D1_shapeFix_s* |

The control is valid at this commit: the same settings repeated the PS_ run in 6,144 of 6,144 rows.
All figures are episodes from the initial marking, during training, with actions sampled from the
policy. Chain 20 has no costs or durations, so these runs test learning only.

## Result in short
- **Gamma 0.99 removes the fall:** 99.9-100% in every seed, cases of about 6 steps, entropy down to 0.6.
- **Entropy 0.01 only slows it:** 3 of 4 seeds hold at 98-100%, one falls to 10.5%, and entropy is
  rising again in all four by the end.
- **Gamma 0.99 should not become the baseline for graphs with costs without testing.** By hand
  calculation it would stop the agent choosing the cheap path on the Expense Report (below).

## Accepted, final 20% of training, per seed
| Version | Seed 1 | Seed 2 | Seed 3 | Seed 4 | Episodes in window |
| --- | --- | --- | --- | --- | --- |
| Control | 81.5 | 88.7 | 34.1 | 85.6 | 85-248 |
| Entropy 0.01 | 99.2 | 35.2 | 99.8 | 98.0 | 91-1,873 |
| Gamma 0.99 | 100.0 | 100.0 | 99.9 | 100.0 | 2,811-3,764 |

## Over training (mean of 4 seeds, per 10% of training)
Accepted %:
| Version | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Control | 27.1 | 65.4 | 92.6 | 99.4 | 99.8 | 99.9 | 99.1 | 88.3 | 79.8 | 60.5 |
| Entropy 0.01 | 23.0 | 70.6 | 91.7 | 99.3 | 99.8 | 99.7 | 99.5 | 98.1 | 87.0 | 77.1 |
| Gamma 0.99 | 22.8 | 57.6 | 86.8 | 97.5 | 99.9 | 100.0 | 100.0 | 100.0 | 99.9 | 100.0 |

Legal steps per accepted case (minimum 5):
| Version | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Control | 114.6 | 111.9 | 72.5 | 27.5 | 11.8 | 14.8 | 24.5 | 59.1 | 66.4 | 94.1 |
| Entropy 0.01 | 92.0 | 99.6 | 66.5 | 19.4 | 8.9 | 9.1 | 12.2 | 11.8 | 30.3 | 10.2 |
| Gamma 0.99 | 84.9 | 128.4 | 89.4 | 48.1 | 25.1 | 9.9 | 6.5 | 6.0 | 5.7 | 5.8 |

Policy entropy:
| Version | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Control | 2.54 | 2.44 | 2.30 | 2.02 | 1.50 | 1.50 | 1.67 | 2.09 | 2.21 | 2.33 |
| Entropy 0.01 | 2.53 | 2.38 | 2.13 | 1.75 | 1.17 | 0.99 | 1.06 | 1.13 | 1.32 | 1.55 |
| Gamma 0.99 | 2.54 | 2.45 | 2.29 | 2.07 | 1.59 | 1.14 | 0.86 | 0.65 | 0.61 | 0.60 |

Episodes from the initial marking (mean per run):
| Version | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Control | 40 | 59 | 138 | 438 | 826 | 662 | 424 | 172 | 112 | 66 |
| Entropy 0.01 | 39 | 72 | 142 | 532 | 1,071 | 1,032 | 980 | 954 | 640 | 568 |
| Gamma 0.99 | 40 | 56 | 117 | 348 | 864 | 1,268 | 1,518 | 1,666 | 1,726 | 1,741 |

Entropy 0.01, the last four windows per seed:
| Seed | Accepted % | Entropy |
| --- | --- | --- |
| 1 | 99.7, 99.8, 99.5, 98.8 | 1.14, 1.02, 1.08, 1.40 |
| 2 | 98.2, 92.5, 52.8, 10.5 | 1.63, 1.75, 2.06, 2.16 |
| 3 | 99.9, 100.0, 99.9, 99.8 | 0.78, 1.02, 1.01, 1.29 |
| 4 | 99.9, 99.9, 95.8, 99.2 | 0.71, 0.72, 1.13, 1.36 |

The legal-steps means for entropy 0.01 are mixed: the last window's 10.2 includes seed 2 with very few
accepted cases, and its 90% window (30.3) is mostly seed 2 (88.8).

## What this shows
1. **The fall depends on gamma.** Only gamma differs between the control and the gamma test, and the fall
   goes. Steps and entropy end up like the E1.4 runs (old reward: 5.8 steps, entropy 0.49), so gamma alone
   is enough on this graph; the step penalty is not needed for this.
2. **The entropy bonus is only part of it.** With a tenth of the bonus, the same drift starts later and
   one seed still collapses. So this corrects the earlier explanation in E1_4b_partway_results.md: the
   root is that a long finish is worth as much as a short one, and the bonus sets the speed of the drift.
3. **Gamma 0.99 costs little in learning speed here:** 97.5% against 99.4% in the 40% window, then ahead.
   Seed 4 is the slowest to settle.

Limits: 4 seeds and 100,000 steps. Entropy 0.01 might fall in more seeds later, and gamma 0.99 is only
shown stable to here (entropy stays low; seed 3 rises slightly, 0.71 to 0.99). Chain 40 with trace starts
and gamma 0.99 has not been run.

## Why gamma 0.99 is not a general fix (hand calculation, no run)
Gamma 1 was chosen on purpose, because with 0.99 "the discount alone favours shorter paths" (METHOD_NOTES,
3 Nov). On the Expense Report, the cheap path P1 is 3 steps (cost 50) and the fast path P2 is 2 steps (cost
710). Their shaping terms cancel out, since both start at the same marking and end with Phi = 0.
- Gamma 0.99: the +100 arrives one step later on P1, which loses 99.00 - 98.01 = 0.99.
- P1's largest advantage on the objective, at w = 1: (710 - 50) / 700 = 0.94. Discounting the penalties
  themselves changes this by about 0.01.
- So P2 scores higher at every w, and P1 would never be preferred. That is the same failure as Sofía's
  reward with A1 (P2 at every w, Reward_check_expense_results.md).
- Gamma 0.999: the extra step loses 0.10. P1 still wins above w = 0.58, against 0.535 at gamma 1
  (1.183 / 2.026, with the duration gap 7,800 / 7,200 = 1.083). On the 0.1 grid the switch stays between 0.5 and 0.6.

Chains have no costs, so gamma 0.99 does no such harm there: on chains the only thing to optimise is finishing.

## Options
- **Gamma 0.999 on chain 20**, masked, same design, 4 runs, about 30 min. If it holds, one baseline could
  serve all graphs, with only a small known shift on Expense. It may be too weak: an extra step
  loses 0.1 rather than 1. The RW_ gamma 0.999 runs do not answer this, since they were unmasked and
  still learning at 100,000 steps. Recommended next.
- **Chain 60/80 with gamma 0.99**, as a chain-only setting, reported as a departure from the baseline.
- **Graphs with costs:** masked Mined 09 at gamma 1 stayed at 99.7%, so the fall has not been seen there,
  but they were not checked window by window for it.
