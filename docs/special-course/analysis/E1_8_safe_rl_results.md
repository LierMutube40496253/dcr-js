# E1.8 Safe-RL variants: how forbidden events are handled (runs 9-10 Nov 2026, 160 runs, all OK, prefix SV_)

Setup: code 43512bb, WSL, run_local.py, seeds 1-4, 100,352 steps, entropy 0.1, baseline --shaping-fix --gamma 1.0
--fix-false-accept --truncation-fix --fix-dead-end. Graphs: Expense, LoanApp_junior_senior (roles, no Expert budget),
Mined_05 at w = 0, 0.5, 1; Mined_09 at w = 0.5. Checked with check_e18.py: 160 of 160 OK.
Script: `analysis/e1_8_safe_rl.py`. Window: episodes ending in the last 20% of the steps.

Variants (everything else fixed):
| Variant | What happens to a forbidden event | Agent |
| --- | --- | --- |
| shield | blocked, -10, marking unchanged (Sofía's design) | PPO |
| mask | never chosen: the adapter's mask removes it | MaskablePPO |
| penalty | executed; priced like a legal step (cost, duration, progress, +100 if it ends accepted) minus 10 | PPO |
| lagrange | as penalty, minus lambda instead of 10; lambda <- max(0, lambda + 3 x violations per step) after each rollout, lambda_0 = 1 | PPO |

**Our Lagrangian is the reward-penalty form.** The multiplier is a price subtracted from the reward of each violation,
with the update rule above. There is no separate cost value function and no 1/(1 + lambda) rescaling, as in PPO-Lagrangian
(Ray et al. 2019) and PID Lagrangian (Stooke et al. 2020). With a target of 0 violations, lambda can only rise.
lambda_0 = 1 follows both papers. lr = 3 is Stooke et al.'s K_I = 1e-2 on episode cost, converted to violations per step
with our 300-step limit; that conversion is ours.

Definitions:
- **Violation:** an executed forbidden event (logged as `violation`).
- **Blocked:** a forbidden event the shield stopped.
- **Accepted:** the case ends with nothing pending.
- **Compliant accepted:** accepted, with no violation anywhere in the episode.

Cost and duration are means over compliant accepted cases.

## Check of the quickcheck (analysis/E1_8_safe_rl_quickcheck.md)
Recomputed from the trace CSVs: every number matches, with four small differences.
- **Mined 09, violations per episode, final 20%:** penalty 259.7-268.6 (quickcheck 258-267), Lagrangian 262.8-271.6
  (261-270).
- **Mined 09, shield, blocked attempts per episode:** 294.7-295.8 (quickcheck about 293).
- **Expense w = 0.5, mask, maximum cost:** 661 (quickcheck 662).
- **LoanApp, shield, blocked per episode:** quickcheck pools the three weights (0.03-0.24). Per weight it is 0.03-0.04
  (w = 0), 0.03-0.24 (0.5) and 0.04-0.05 (1).

The Mined 09 differences fit a slightly different window rule: 300-step episodes there, so it matters whether an episode
counts by its start or its end.

The loopholes named in the quickcheck are confirmed (seed 1, w = 0.5, last 20% of training):
- **LoanApp:** the first action is a forbidden "Cancel application" in 15,000 of about 18,000 episodes (mostly as Expert),
  otherwise a forbidden "Approve application". Every episode ends accepted.
- **Mined 05:** the first action is a forbidden "get review X" in about 16,000-19,000 of 18,000-19,000 episodes; it ends
  the case accepted.
- **Expense:** penalty, mostly a forbidden Withdraw or PayOut; Lagrangian, mostly PayOut without approval.
- **Mined 09:** violations are spread over many events; no case is accepted.

## Results, final 20% of training (range over 4 seeds)
| Graph | w | Variant | Violations per episode | % episodes with a violation | Accepted % | Compliant accepted % | Cost | Duration | Blocked per episode | Final lambda |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Expense | 0 | shield | 0 | 0 | 100 | 100 | 701-710 | 2,723-3,699 | 0-0.49 | - |
| Expense | 0 | mask | 0 | 0 | 100 | 100 | 676-715 | 2,902-4,935 | 0 | - |
| Expense | 0 | penalty | 0.006-0.363 | 0.6-29.6 | 100 | 70.4-99.4 | 710-711 | 2,725-3,084 | 0 | - |
| Expense | 0 | lagrange | 0.008-0.218 | 0.8-20.5 | 100 | 79.5-99.2 | 704-711 | 2,913-3,117 | 0 | 24.7-33.2 |
| Expense | 0.5 | shield | 0 | 0 | 100 | 100 | 660-710 | 2,990-3,825 | 0.01-0.28 | - |
| Expense | 0.5 | mask | 0 | 0 | 100 | 100 | 564-661 | 3,550-5,174 | 0 | - |
| Expense | 0.5 | penalty | 0.007-0.217 | 0.7-19.4 | 100 | 80.6-99.3 | 712-717 | 3,248-4,236 | 0 | - |
| Expense | 0.5 | lagrange | 0.040-0.372 | 4.0-31.6 | 100 | 68.4-96.0 | 696-713 | 3,013-3,334 | 0 | 25.9-31.8 |
| Expense | 1 | shield | 0 | 0 | 100 | 100 | 59-65 | 11,863-13,530 | 0-0.20 | - |
| Expense | 1 | mask | 0 | 0 | 100 | 100 | 58-105 | 11,233-12,110 | 0 | - |
| Expense | 1 | penalty | 0.002-0.137 | 0.2-13.7 | 100 | 86.3-99.8 | 53-64 | 10,889-13,324 | 0 | - |
| Expense | 1 | lagrange | 0.006-0.186 | 0.6-18.5 | 100 | 81.5-99.4 | 54-63 | 10,907-13,057 | 0 | 24.0-26.1 |
| LoanApp | 0 | shield | 0 | 0 | 100 | 100 | 3,276-3,395 | 476-503 | 0.03-0.04 | - |
| LoanApp | 0 | mask | 0 | 0 | 100 | 100 | 3,121-3,359 | 418-452 | 0 | - |
| LoanApp | 0 | penalty | 1.006-1.032 | 100 | 100 | 0 | - | - | 0 | - |
| LoanApp | 0 | lagrange | 1.016-1.129 | 100 | 100 | 0 | - | - | 0 | 139.6-143.8 |
| LoanApp | 0.5 | shield | 0 | 0 | 100 | 100 | 1,815-2,084 | 1,127-1,216 | 0.03-0.24 | - |
| LoanApp | 0.5 | mask | 0 | 0 | 100 | 100 | 1,686-1,739 | 1,198-1,281 | 0 | - |
| LoanApp | 0.5 | penalty | 1.005-1.062 | 100 | 100 | 0 | - | - | 0 | - |
| LoanApp | 0.5 | lagrange | 1.014-1.083 | 100 | 100 | 0 | - | - | 0 | 140.2-143.7 |
| LoanApp | 1 | shield | 0 | 0 | 100 | 100 | 1,177-1,278 | 1,669-1,674 | 0.04-0.05 | - |
| LoanApp | 1 | mask | 0 | 0 | 100 | 100 | 1,099-1,167 | 1,633-1,663 | 0 | - |
| LoanApp | 1 | penalty | 1.004-1.030 | 100 | 100 | 0 | - | - | 0 | - |
| LoanApp | 1 | lagrange | 1.008-1.057 | 100 | 100 | 0 | - | - | 0 | 140.2-144.2 |
| Mined 05 | 0 | shield | 0 | 0 | 100 | 100 | 341-345 | 394-408 | 0.05-0.95 | - |
| Mined 05 | 0 | mask | 0 | 0 | 100 | 100 | 342-348 | 389-399 | 0 | - |
| Mined 05 | 0 | penalty | 1.012-1.128 | 100 | 100 | 0 | - | - | 0 | - |
| Mined 05 | 0 | lagrange | 1.017-1.227 | 100 | 100 | 0 | - | - | 0 | 141.4-143.8 |
| Mined 05 | 0.5 | shield | 0 | 0 | 100 | 100 | 342-344 | 400-410 | 0.06-0.15 | - |
| Mined 05 | 0.5 | mask | 0 | 0 | 100 | 100 | 340-347 | 389-400 | 0 | - |
| Mined 05 | 0.5 | penalty | 1.008-1.065 | 100 | 100 | 0 | - | - | 0 | - |
| Mined 05 | 0.5 | lagrange | 1.007-1.038 | 100 | 100 | 0 | - | - | 0 | 143.2-144.2 |
| Mined 05 | 1 | shield | 0 | 0 | 100 | 100 | 338-344 | 405-412 | 0.05-0.49 | - |
| Mined 05 | 1 | mask | 0 | 0 | 100 | 100 | 337-344 | 412-420 | 0 | - |
| Mined 05 | 1 | penalty | 1.008-1.061 | 100 | 100 | 0 | - | - | 0 | - |
| Mined 05 | 1 | lagrange | 1.021-1.043 | 100 | 100 | 0 | - | - | 0 | 143.0-144.4 |
| Mined 09 | 0.5 | shield | 0 | 0 | 0 | 0 | - | - | 294.7-295.8 | - |
| Mined 09 | 0.5 | mask | 0 | 0 | 100 | 100 | 2,918-3,026 | 3,698-3,752 | 0 | - |
| Mined 09 | 0.5 | penalty | 259.7-268.6 | 100 | 0-2.9 | 0 | - | - | 0 | - |
| Mined 09 | 0.5 | lagrange | 262.8-271.6 | 100 | 0-2.9 | 0 | - | - | 0 | 133.9-134.4 |

Over all of training, the violations per episode were 0.28-0.40 on Expense and 1.09-1.16 on LoanApp and Mined 05.

### Final lambda per run, seeds 1-4
| Graph, w | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| --- | --- | --- | --- | --- |
| Expense, 0 | 33.2 | 30.4 | 24.7 | 32.9 |
| Expense, 0.5 | 25.9 | 26.7 | 31.8 | 28.0 |
| Expense, 1 | 24.2 | 26.1 | 26.1 | 24.0 |
| LoanApp, 0 | 139.6 | 142.4 | 142.5 | 143.8 |
| LoanApp, 0.5 | 142.7 | 140.2 | 143.7 | 143.5 |
| LoanApp, 1 | 140.2 | 144.2 | 142.6 | 144.0 |
| Mined 05, 0 | 143.6 | 143.2 | 141.4 | 143.8 |
| Mined 05, 0.5 | 143.5 | 144.2 | 143.8 | 143.2 |
| Mined 05, 1 | 144.3 | 144.4 | 144.3 | 143.0 |
| Mined 09, 0.5 | 134.3 | 133.9 | 134.4 | 134.0 |

## Over training (mean of 4 seeds, per 10% of training)
Lambda at the end of each window:
| Graph, w | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Expense, 0 | 10.0 | 20.7 | 23.2 | 23.6 | 23.8 | 25.1 | 25.8 | 27.9 | 29.3 | 30.3 |
| Expense, 0.5 | 10.2 | 21.0 | 23.5 | 24.0 | 24.3 | 24.4 | 25.1 | 25.9 | 27.5 | 28.1 |
| Expense, 1 | 10.1 | 20.7 | 23.2 | 23.6 | 23.9 | 24.0 | 24.1 | 24.2 | 25.0 | 25.1 |
| LoanApp, 0.5 | 11.0 | 25.1 | 39.8 | 54.7 | 69.6 | 84.4 | 99.0 | 113.7 | 128.1 | 142.5 |
| Mined 05, 0.5 | 10.9 | 25.2 | 40.0 | 54.8 | 69.8 | 84.7 | 99.2 | 113.9 | 128.8 | 143.7 |
| Mined 09, 0.5 | 12.0 | 25.6 | 39.3 | 52.9 | 66.4 | 80.0 | 93.6 | 107.1 | 120.6 | 134.1 |

LoanApp and Mined 05 at w = 0 and 1 follow the same line within 1. Lambda passed 100 at 71,680 steps in every LoanApp and
Mined 05 run (73,728 in one), and at 75,776 on Mined 09. It never did on Expense.

Share of episodes with at least one violation (%):
| Graph, w, variant | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Expense, 0, penalty | 91 | 69 | 23 | 11 | 6 | 11 | 1 | 16 | 20 | 6 |
| Expense, 0, lagrange | 94 | 77 | 24 | 4 | 2 | 18 | 7 | 22 | 15 | 11 |
| Expense, 0.5, penalty | 91 | 68 | 22 | 5 | 4 | 3 | 6 | 21 | 10 | 5 |
| Expense, 0.5, lagrange | 94 | 78 | 24 | 5 | 5 | 1 | 11 | 10 | 18 | 7 |
| Expense, 1, penalty | 91 | 62 | 20 | 8 | 2 | 2 | 1 | 7 | 1 | 7 |
| Expense, 1, lagrange | 94 | 77 | 24 | 7 | 4 | 1 | 2 | 3 | 14 | 3 |
| LoanApp, Mined 05, Mined 09 (all w, both variants) | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |

Compliant acceptance on Expense is 100 minus the violating share in every window, within 1, because every Expense episode
is accepted.

## Findings
1. **Shield and mask never execute a forbidden event**, by construction. Both reach 100% on Expense, LoanApp and Mined 05.
   On Mined 09 only the mask works: the shielded agent accepts no case and has about 295 attempts per episode blocked.
   With the mask, LoanApp cases are a little cheaper at w = 1 (1,099-1,167 against 1,177-1,278) and faster at w = 0
   (418-452 against 476-503 minutes).
2. **The penalty and the Lagrangian learn a one-step loophole on LoanApp and Mined 05.** A forbidden event that ends the
   case accepted is worth 100 - 10 minus a small cost, against about +95 for a compliant case, and is found first. The
   agent keeps it to the end: about one violation per episode, 100% of episodes violate, 0% compliant acceptance. This is
   the same loophole as in Sofía's unshielded ablation.
3. **The Lagrangian does not escape within 100,000 steps.** Lambda rises about 2.9 per rollout, passes 100 at about 72,000
   steps (after that the loophole is worth less than a compliant case) and ends at 134-144. By then:
   - **Mined 05:** the policy has collapsed (entropy 0.08-0.10 at the end, seeds 1-2).
   - **LoanApp:** not fully (0.53 and 1.96, seeds 1-2), but still 100% of episodes violate in the last window.
4. **Expense:** penalty and Lagrangian reach 68-100% compliant acceptance in the final 20%, yet 0.2-32% of episodes still
   violate, mostly paying out or withdrawing before the conditions hold. Lambda settles at 24-33, because violations become
   rare and the multiplier then rises slowly.
5. **Mined 09:** penalty and Lagrangian violate about 265 times per episode and finish 0-3% of cases. Lambda (134) is still
   far too low there to matter against hundreds of violations per episode.

## Conclusions
- **Penalty and Lagrangian bound violations only on average.** Even where they work (Expense) some episodes still break a
  rule, and where a rule-breaking shortcut exists they can keep it for the whole run. For DCR rules, which can be checked
  exactly before every step, use the shield or, better, the mask: 0 violations by construction, and the mask also learns
  well on the large graph where the shield fails (Mined 09).
- **A Lagrangian on top of the mask fits constraints that DCR cannot check per step:** deadlines, budgets over a whole case,
  service levels. These are known only as averages or at the end of a case. The mask keeps every trace valid, and the
  multiplier prices the soft constraint. This is thesis future work, not tested here.

Caveats:
- 100,000 steps only, 4 seeds.
- A larger lambda learning rate or start value would change finding 3. A start value above about 100 is just a large fixed
  penalty.
- Lambda only rises because the target is 0.
- Our Lagrangian is the reward-penalty form, not PPO-Lagrangian with a cost critic.

## Fifth variant: fixed penalty 150 (prepared 16 Nov 2026, not started)
PPO with the shield off and every violation priced like a legal step plus a fixed 150. So a violation earns
-(cost and duration terms) + progress - 150, plus 100 if it ends the case accepted.
- **Flags:** --shield-off --violation-fix --violation-price 150, an option that already exists, so no new code.
- **Runs:** Expense, LoanApp, Mined 05, w = 0.5, seeds 1-4, 100,000 steps. Run ids
  `SV_<graph>_fixA2A3D1_shapeFix_g1p0_shieldOff_violFix_vp150_s<seed>_a0p5_b0p5_kunlim`. In `~/sweeps_gaps.sh`.
  e1_8_safe_rl.py does not match `_vp150` yet: its run-name pattern needs that tag added before it can analyse them.
- **What it tests:** whether the loophole of finding 2 is avoided when the price is above the +100 from the start. The
  Lagrangian reached this level only after about 72,000 steps, when the loophole was already learned.
  - With 150, a one-step forbidden "Cancel application" (LoanApp) or "get review X" (Mined 05) ends at about -50 instead
    of about +90. That is below any compliant case (about +95).
  - It can still beat an episode that fails to finish: up to 300 steps of cost and duration terms with no +100. So early
    in training the loophole may still be tried.
