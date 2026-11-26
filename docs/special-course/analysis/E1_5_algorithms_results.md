# E1.5 Other algorithms, all masked (runs 11-14 Nov 2026, 116 runs, all OK, prefix AL_)

Setup:
- **Code and tools:** d664415, WSL, run_local.py.
- **Reward and budget:** new reward (cost and duration penalties plus potential-based progress, +100 on completion,
  gamma 1), baseline --fix-false-accept --truncation-fix --fix-dead-end, seeds 1-4, 100,000 steps.
- **Graphs:** Expense, LoanApp (roles, unlimited Expert), Mined 05 at w = 0, 0.5, 1; chain 20 (--default-duration 1)
  at w = 0.5.
- **Reference, not rerun:** MaskablePPO from the E1.8 masked runs (SV_*_masked, 100,352 steps) and, on chain 20,
  the FD_ runs.

Checked with check_al.py: 116 of 116 OK. Scripts: `analysis/e1_5_algorithms.py`; exact optima from
`node-adapter/scripts/exact_optimum.ts` (`analysis/E1_5_exact/`).

Algorithms:
| Algorithm | How it is masked | Settings |
| --- | --- | --- |
| MaskablePPO (reference) | sb3-contrib | SB3 defaults, entropy 0.1 |
| masked A2C | MaskablePPO with the A2C settings of Huang et al. 2022 | 5-step rollouts, 1 epoch, full batch, no GAE, no advantage normalisation, RMSprop, lr 7e-4, entropy 0.1 |
| masked DQN | mask in the action choice and in the target max | SB3 defaults except buffer 100,000, learning starts 1,000, target copied every 1,000 steps, epsilon 1 -> 0.05 over 20% |
| tabular Q | mask in the action choice and in the target max | alpha 0.1, gamma 1, the same epsilon schedule, Q starts at 0 |

Measures:
- **Window:** episodes ending in the final 20% of training, during training (actions sampled, epsilon-greedy for
  DQN and tabular).
- **Accepted:** the case ends with nothing pending.
- **Objective:** w x cost / max cost + (1 - w) x duration / max duration, mean over accepted cases.
- **Gap:** that mean minus the exact optimum.
- **% optimal:** share of accepted cases exactly at the optimum.
- **95% at:** the first step where the last 50 episodes reach 95% accepted.
- **Wall-clock:** per run. The 3 DQN runs that spanned the laptop's sleep on 11-13 Nov are excluded: Expense seed 2
  w = 0, LoanApp seed 2 w = 0, Mined 05 seed 1 w = 1.

## Results (range over 4 seeds)
Exact optima: Expense w = 0 and 0.5 take the fast path (710, 2,700), w = 1 the cheap path (50, 10,500). LoanApp:
(3,120, 408) at w = 0, (1,757.6, 1,161) at 0.5, (1,092, 1,632) at 1. Mined 05: (339, 387) at w = 0 and 0.5, (335, 410)
at 1. Chain 20: 5 steps.

| Graph | w | Algorithm | Accepted % | Gap to optimum | % optimal | Cost | Duration | 95% at (step) | Wall min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Expense | 0 | MaskablePPO | 100 | 0.028-0.310 | 76-91 | 676-715 | 2,902-4,935 | 192-222 | 6.9-8.8 |
| Expense | 0 | masked A2C | 100 | 0.157-0.168 | 80 | 696-699 | 3,834-3,910 | 121-143 | 19.4-23.1 |
| Expense | 0 | masked DQN | 99.0-100 | 13.2-13.7 | 0.3-1.6 | 1,141-1,183 | 97,739-101,684 | 181-213 | 20.1-21.8 |
| Expense | 0 | tabular Q | 100 | 0.027-0.029 | 96 | 711 | 2,893-2,905 | 203-227 | 4.3-7.6 |
| Expense | 0.5 | MaskablePPO | 100 | 0.024-0.105 | 71-83 | 564-661 | 3,550-5,174 | 192-222 | 7.3-9.1 |
| Expense | 0.5 | masked A2C | 100 | 0.098-0.102 | 62-63 | 575-584 | 5,442-5,513 | 138-188 | 19.4-24.2 |
| Expense | 0.5 | masked DQN | 99.4-100 | 7.06-7.21 | 0.3-1.9 | 1,150-1,174 | 99,815-101,937 | 181-213 | 19.7-32.7 |
| Expense | 0.5 | tabular Q | 100 | 0.009 | 96 | 702-703 | 2,899-2,913 | 203-227 | 4.2-5.0 |
| Expense | 1 | MaskablePPO | 100 | 0.011-0.079 | 72-86 | 58-105 | 11,233-12,110 | 192-222 | 7.7-9.1 |
| Expense | 1 | masked A2C | 100 | 0.229-0.246 | 17-19 | 210-222 | 19,356-19,865 | 138-210 | 18.2-21.4 |
| Expense | 1 | masked DQN | 99.4-100 | 1.47-1.93 | 0-0.6 | 1,079-1,398 | 114,608-178,848 | 181-213 | 20.2-31.1 |
| Expense | 1 | tabular Q | 100 | 0.022-0.026 | 92-93 | 65-68 | 10,681-10,756 | 203-227 | 3.8-4.6 |
| LoanApp | 0 | MaskablePPO | 100 | 0.021-0.093 | 74-94 | 3,121-3,359 | 418-452 | 761-865 | 8.1-9.8 |
| LoanApp | 0 | masked A2C | 100 | 0.601-0.628 | 13-15 | 3,691-3,711 | 695-708 | 533-603 | 18.0-21.9 |
| LoanApp | 0 | masked DQN | 56.6-88.0 | 18.2-22.2 | 0 | 42,985-52,831 | 9,085-11,017 | 811-907 | 22.3-25.8 |
| LoanApp | 0 | tabular Q | 100 | 0.107-0.125 | 82-83 | 3,108-3,128 | 459-468 | 735-823 | 3.5-4.0 |
| LoanApp | 0.5 | MaskablePPO | 100 | 0.011-0.114 | 53-80 | 1,686-1,739 | 1,198-1,281 | 761-865 | 8.0-8.9 |
| LoanApp | 0.5 | masked A2C | 100 | 0.492-0.516 | 2 | 2,318-2,368 | 1,257-1,282 | 572-636 | 18.2-24.1 |
| LoanApp | 0.5 | masked DQN | 54.9-71.3 | 33.3-40.6 | 0 | 29,211-37,850 | 15,900-17,516 | 811-907 | 23.5-35.3 |
| LoanApp | 0.5 | tabular Q | 100 | 0.059-0.087 | 81-84 | 1,824-1,869 | 1,174-1,189 | 735-823 | 3.6-4.5 |
| LoanApp | 1 | MaskablePPO | 100 | 0.009-0.098 | 82-97 | 1,099-1,167 | 1,633-1,663 | 761-865 | 7.8-9.8 |
| LoanApp | 1 | masked A2C | 100 | 0.644-0.683 | 13-14 | 1,586-1,616 | 1,851-1,878 | 591-654 | 18.4-20.9 |
| LoanApp | 1 | masked DQN | 56.6-81.2 | 25.6-39.5 | 0 | 20,724-31,380 | 24,188-41,353 | 811-907 | 11.6-33.6 |
| LoanApp | 1 | tabular Q | 100 | 0.097-0.167 | 82-83 | 1,166-1,220 | 1,627-1,652 | 735-823 | 3.5-3.9 |
| Mined 05 | 0 | MaskablePPO | 100 | 0.021-0.103 | 82-97 | 342-348 | 389-399 | 488-526 | 9.0-11.6 |
| Mined 05 | 0 | masked A2C | 100 | 0.307-0.325 | 49-51 | 368-370 | 422-424 | 370-418 | 18.1-22.0 |
| Mined 05 | 0 | masked DQN | 100 | 0.87-13.8 | 0.7-51 | 417-1,593 | 487-1,979 | 483-522 | 21.8-36.8 |
| Mined 05 | 0 | tabular Q | 100 | 0.059-0.065 | 89-90 | 344-346 | 394 | 501-530 | 3.5-3.8 |
| Mined 05 | 0.5 | MaskablePPO | 100 | 0.015-0.106 | 78-96 | 340-347 | 389-400 | 488-526 | 9.0-9.2 |
| Mined 05 | 0.5 | masked A2C | 100 | 0.326-0.347 | 38-41 | 363-365 | 430-433 | 370-393 | 18.1-24.1 |
| Mined 05 | 0.5 | masked DQN | 100 | 0.36-14.0 | 0.7-28 | 366-1,582 | 435-1,993 | 483-522 | 11.4-32.8 |
| Mined 05 | 0.5 | tabular Q | 100 | 0.041-0.061 | 90 | 342-344 | 392-395 | 501-530 | 3.4-4.1 |
| Mined 05 | 1 | MaskablePPO | 100 | 0.022-0.098 | 83-93 | 337-344 | 412-420 | 488-526 | 9.1-10.3 |
| Mined 05 | 1 | masked A2C | 100 | 0.284-0.298 | 34-38 | 360-361 | 445-447 | 370-399 | 18.4-20.9 |
| Mined 05 | 1 | masked DQN | 100 | 0.09-14.1 | 0.6-79 | 343-1,572 | 424-2,028 | 483-522 | 7.3-27.4 |
| Mined 05 | 1 | tabular Q | 100 | 0.058-0.066 | 88-89 | 340-341 | 415-416 | 501-530 | 3.5-5.2 |
| Chain 20 | 0.5 | MaskablePPO | 99.9-100 | 0.42-1.22 | 61-86 | 0 | 6-7 | 27,998-37,767 | 5.0-6.2 |
| Chain 20 | 0.5 | masked A2C | 86.0-99.2 | 0.70-12.4 | 71-94 | 0 | 6-30 | 42,111-98,608 | 8.5-10.6 |
| Chain 20 | 0.5 | masked DQN | 10.0-93.7 | 0.59-81.3 | 0-94 | 0 | 6-168 | 31,376-92,271 | 7.0-8.4 |

Notes:
- Tabular Q visited 7 markings on Expense (17 reachable), 164-190 on LoanApp (358) and 104-112 on Mined 05 (324).
  It does not run on chain 20, which has more than 2 million markings.
- DQN's mean of the largest valid next Q-value peaked at 111-163 and ended at 100-155 on the three small graphs. The
  best possible return is about 100, so Q is overestimated by up to about 60%, but it does not diverge with gamma 1.
  On chain 20 it stayed at -11 to 38.

## What this shows
1. **Tabular Q is the most reliable near-optimal learner where it fits.**
   - **Quality:** 100% acceptance everywhere, 81-96% of cases optimal, gap 0.009-0.17.
   - **Spread over seeds:** the smallest of all four.
   - **Speed:** about twice as fast as MaskablePPO, 3.4-7.6 min a run.
   - **Expense and Mined 05:** it matches or beats MaskablePPO.
   - **LoanApp:** MaskablePPO reaches smaller gaps (0.01-0.11 against 0.06-0.17).
2. **MaskablePPO is the best all-round method:** 100% acceptance on every graph, gaps of 0.01-0.31, and the only one
   that also works well on chain 20.
3. **Masked A2C completes cases but settles on worse paths.**
   - **Acceptance:** 100% on the three small graphs, and it reaches 95% earliest on LoanApp and Mined 05.
   - **Gaps:** 3-10 times larger than MaskablePPO's (LoanApp 0.49-0.68, Mined 05 0.28-0.35), with few optimal cases.
   - **Chain 20:** 86-99% acceptance, slower.
   - **Wall time:** 18-24 min a run, 2-3 times MaskablePPO's, because it updates every 5 steps.
4. **Masked DQN, with these settings and gamma 1, does not learn good policies in 100,000 steps.**
   - **Expense:** it completes almost every case, but only after long detours: durations around 100,000 minutes
     against 2,700-10,500 on the real paths.
   - **LoanApp:** 55-88% acceptance.
   - **Mined 05 and chain 20:** very seed-dependent.

   A likely reason: with no time pressure and an overestimated Q, epsilon-greedy wandering costs almost nothing,
   which is the same weak-price effect seen elsewhere. Tuning it (gamma, a smaller final epsilon, a longer budget)
   was not tried.

Caveats:
- 4 seeds, 100,000 steps.
- The reference ran in another sweep (E1.8), under a different machine load, so wall-clock is only roughly comparable.
- These are training-time measures: DQN and tabular still explore with epsilon 0.05 at the end, and the PPO-type
  agents sample from their policy.

## DQN check (prepared 16 Nov 2026, not started)
Masked DQN, w = 0.5, Expense, LoanApp and Mined 05, seeds 1-4, 100,000 steps, prefix DC_, in `~/sweeps_gaps.sh`.
All other settings as in the AL_ runs (DQN_SETTINGS in train_agent.py). Two variants, each changing one thing:
- **(a) gamma 0.99, final epsilon 0.05.** Run id without a g tag (0.99 is the default), e.g.
  `DC_Expense_maskedDQN_fixA2A3D1_shapeFix_s1_a0p5_b0p5_kunlim`. The adapter's progress term uses the same gamma
  (SHAPING_GAMMA), so the shaping stays potential-based.
  - **Why:** with gamma 1, the bootstrapped target max Q(next) passes every overestimate back unshrunk along episodes of
    up to 300 steps. In the AL_ runs Q was overestimated by up to about 60%. Gamma 0.99, the usual DQN value and the
    SB3 default, shrinks every backup by 1% and bounds the error.
  - **Does gamma 0.99 change the target?** With gamma < 1 the +100 on acceptance is worth less the later it comes, so
    every extra step costs about 1 reward unit. The exact discounted optimum (new script
    `node-adapter/scripts/discounted_optimum.ts`, results in `analysis/E1_5_exact/*_gamma0p99.json`) shows that at
    w = 0.5 the best route is the same as with gamma 1 on all three graphs. So the gap to the exact optimum stays a fair
    measure. It would not be at w = 1 on Expense: there gamma 0.99 prefers the 2-step fast path P2 (objective 1.01)
    over the 3-step cheap path P1 (0.07). That is why this check runs at w = 0.5 only.
- **(b) gamma 1, final epsilon 0.01** (new switch `--dqn-final-eps`, off by default; tag `eps0p01`).
  - **Why:** the statistics come from training episodes. With epsilon 0.05, about 1 step in 20 is random in the final
    20%; with cases of 5-20 steps, 23-64% of episodes contain at least one random step. On Expense every random step can
    start a detour, and with no step price, detours are cheap to finish. Epsilon 0.01 cuts this to 5-18% of episodes.
  - **What it separates:** if the long Expense durations and the low LoanApp acceptance come from exploration noise,
    (b) fixes them; if they come from the learned Q, it does not.
  - **Why 0.01:** it is the final epsilon of the later DQN variants (e.g. Double DQN). It still explores, unlike 0.
- **Not combined:** each variant changes one setting against the AL_ runs (gamma 1, epsilon 0.05). If both help, a
  combined run is the next step.
