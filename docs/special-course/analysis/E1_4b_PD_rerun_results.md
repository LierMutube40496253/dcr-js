# Chain 40 rerun with a step price (run 9 Nov 2026, 12 runs, all OK, prefix PD_)

Setup: code 96a38ca, WSL, run_local.py, Synthetic_chain_40, w = 0.5, seeds 1-4, 100,352 steps, entropy 0.1,
baseline --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix --fix-dead-end, plus --default-duration 1:
every step costs 0.5. Three versions: masked none, masked trace, PPO trace; demonstration `1 2 3 4 5`.
Sweep 16:01-16:56, about 8 min per run alone. Seed 2 of each version took 27 min because an E1.8 smoke test was
running beside it; the trace-mode results do not depend on wall time.
Checked with check_pd40.py: 12 of 12 OK, event_duration 1 on every legal step.
Compared with the PS_ runs of 5 Nov: the same settings without the step price.
Scripts: `analysis/e1_4b_decay_check.py <logs> "chain 40 rerun"`, `analysis/e1_4b_partway.py <logs>`.
Episodes from the initial marking only, during training, with actions sampled from the policy.

## Result in short
1. **The step price alone solves chain 40 with masking.** Masked runs with no partway starts reach 77-98% in the
   final 20%, against 0-29% without the price. No demonstration is needed.
2. **Trace starts add speed, not final level.** 90% is reached at 42,000-65,000 steps with trace starts and at
   63,000-96,000 without. The final 20% is about the same: 90-99% with, 77-98% without.
3. **Unmasked PPO with trace starts did worse with the price:** 39-70%, against 58-80% without it. Only 2 of 4
   seeds reached j = 0.
4. **The masked trace runs dip at the end in two seeds** (seed 1 to 74.7% at 90%, seed 3 to 77.2% at 100%), with
   entropy rising. This looks like the start of a late fall, smaller than chain 20's without the price, and is not
   settled at 100,000 steps.

## Accepted, final 20% of training, per seed
| Version | PS_ (no price) | PD_ (price 0.5 per step) | Initial episodes in window, PD_ |
| --- | --- | --- | --- |
| Masked, none | 1.5, 0, 29.0, 2.9 | **87.9, 76.7, 93.0, 98.2** | 253-1,538 |
| Masked, trace | 97.3, 97.9, 92.3, 98.5 | 90.6, 98.7, 89.9, 98.0 | 352-1,412 |
| PPO, trace | 74.7, 79.7, 57.8, 65.9 | 38.9, 70.1, 47.7, 46.9 | 36-107 |

No false finishes and no dead ends in any PD_ run. PPO runs attempted 37,000-43,000 forbidden moves each, all blocked.

## Over training (mean of 4 seeds, per 10% of training)
Accepted %:
| Version | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PS masked none | 0.0 | 1.5 | 0.0 | 3.3 | 2.1 | 1.4 | 4.1 | 3.8 | 6.8 | 9.6 |
| PD masked none | 0.0 | 0.0 | 2.1 | 15.4 | 35.0 | 50.6 | 66.7 | 76.9 | 84.2 | 91.6 |
| PS masked trace | 0.0 | 8.0 | 7.6 | 37.0 | 58.0 | 77.0 | 75.5 | 83.6 | 93.3 | 97.4 |
| PD masked trace | 0.0 | 6.7 | 23.8 | 44.6 | 66.8 | 89.5 | 96.5 | 98.4 | 91.4 | 92.2 |
| PS PPO trace | 0.0 | 0.0 | 0.0 | 5.1 | 5.4 | 11.5 | 4.4 | 30.6 | 53.2 | 74.2 |
| PD PPO trace | 0.0 | 0.0 | 0.0 | 0.0 | 3.6 | 2.6 | 12.0 | 13.5 | 28.0 | 63.3 |

Legal steps per accepted case (minimum 5):
| Version | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PD masked none | 11.2 | 46.3 | 43.9 | 24.1 | 15.8 | 10.8 | 10.9 | 9.9 |
| PS masked trace | 30.5 | 6.7 | 6.1 | 6.2 | 6.2 | 6.9 | 7.0 | 6.8 |
| PD masked trace | 12.6 | 13.8 | 6.7 | 9.2 | 6.5 | 6.4 | 6.5 | 7.3 |

Policy entropy:
| Version | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| PS masked none | 2.95 | 2.92 | 2.88 | 2.83 | 2.82 | 2.79 | 2.79 | 2.77 | 2.79 | 2.79 |
| PD masked none | 2.96 | 2.89 | 2.77 | 2.74 | 2.73 | 2.73 | 2.63 | 2.48 | 2.35 | 2.07 |
| PS masked trace | 2.97 | 2.93 | 2.87 | 2.82 | 2.70 | 2.37 | 1.95 | 2.06 | 1.92 | 1.83 |
| PD masked trace | 2.98 | 2.90 | 2.77 | 2.70 | 2.58 | 2.17 | 1.85 | 1.51 | 1.77 | 1.93 |

PD masked trace, the last three windows per seed:
| Seed | Accepted % | Entropy |
| --- | --- | --- |
| 1 | 97.5, 74.7, 94.9 | 1.61, 2.52, 2.24 |
| 2 | 99.5, 99.0, 98.4 | 1.28, 1.17, 1.24 |
| 3 | 98.4, 94.1, 77.2 | 1.49, 1.86, 2.67 |
| 4 | 98.2, 97.9, 98.1 | 1.66, 1.54, 1.55 |

## When j reached 0, and when 90% was reached
| Version | j = 0 (step), seeds 1-4 | 90% over the last 50 initial episodes, seeds 1-4 |
| --- | --- | --- |
| PS masked trace | 39,010; 36,338; 85,341; 52,417 | 47,656; 43,943; 90,799; 56,752 |
| PD masked trace | 42,067; 44,585 (1 move forward); 46,891; 59,487 | 42,193; 49,009; 50,540; 64,731 |
| PD masked none | - | 84,352; 96,449; 75,350; 62,555 |
| PS PPO trace | 95,754; 84,041; not reached; 95,052 | never |
| PD PPO trace | not reached (j = 1); 85,708; 99,958; not reached (j = 1) | never |

## Traces found
- **Masked none, with the price:** every accepted case up to 12 events contains `1 2 3 4 5` in order. 24-33% are
  exactly the demonstration; the rest have extra events. Seed 2 also has 4 longer accepted cases that do not
  contain all five events.
- **Masked trace:** 48-53% exactly the demonstration over the run, with no other route.
- No run on chain 40 found a different trace of length 5.
- Cost of accepted cases: 0. Duration: 1 per step, the step price itself, so it says nothing about a real trade-off.

## What this means
- On chain 40 the obstacle was the missing step price, not the size of the search. Without the price (PS_), masked
  PPO almost never kept a found route; with it, it learns the route in all four seeds without help.
- E1.3's masked random walks finish 0.17% of the time on chain 40 and never on chain 60. So the price may not be
  enough on chain 60/80, where a route has to be found at all. The none control in the chain 60/80 sweep (2 seeds)
  will show this.
- For unmasked PPO the price makes things worse here. A likely reason, not tested: each blocked move still costs 10
  and uses a step, and now every legal wandering step also costs 0.5. Its value estimates had barely started to
  work by the end (explained variance 0.13), so 100,000 steps is too short for it in any version.
- The end-of-run dips in two masked trace seeds deserve a look in the chain 60/80 runs, which are 3 times longer.
