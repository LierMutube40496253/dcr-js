# Study 1: results overview (started 11 Nov 2026)

One table per experiment with the key numbers and the file each comes from (all in `SpecialCourse/analysis/`).
Unless a table says otherwise, numbers are over episodes ending in the **final 20% of training**, as a range
over 4 seeds.

Common definitions:
- **Accepted:** the case ends with no included activity pending. Earlier "fake" acceptances (issue A3) are
  excluded from E1.2 on.
- **Cost / duration:** means over accepted cases. w is the cost weight; the duration weight is 1 - w.
- **Spread:** how far an agent moves along the trade-off, given as cost at w = 0 against w = 1 and duration at
  w = 0 against w = 1.
- **Gap:** distance to the exact optimum (E1.5) in the weighted objective w x cost / max cost + (1 - w) x
  duration / max duration, mean over accepted cases. 0 means every accepted case is optimal.
- **Shared settings:** 100,352 training steps per run, at most 300 steps per episode, entropy 0.1, seeds 1-4.

## E1.1 Reproduction of the thesis (her code unchanged)
Sources: `E1_1_expense_report_results.md`, `E1_1_loanapp_results.md`.
| Graph | Measure | Thesis | Ours |
| --- | --- | --- | --- |
| Expense Report (seed 1, 6 weight pairs) | acceptance | 100% | 100% |
| | median (cost, duration) per weight pair | matches in 5 of 6 pairs | (0,0) differs: P1 and D almost 50/50 |
| | illegal-action share | 4.4-8.7% | 4.47-8.70% |
| Loan Application, roles (4 seeds, 6 pairs) | Pareto points per seed | 26.25 +/- 0.5 | 26.0 +/- 0.8 |
| | cheapest / fastest point | (1092, 1632) / (3120, 408) | same, all seeds |
| | mean cost at (1,0) / duration at (0,1) | 1503 / 657 | 1437 / 641 |
- Found here: A1. The step that completes a case was not priced, so Assess loan risk (which ends 99.9% of LoanApp
  cases) gets its role at random, and on the Expense Report P1 and D tie.

## E1.2 Scaling baseline (her PPO, weights (0,0))
Source: `E1_2_scaling_results.md`.
| Graph | Activities | Real acceptance | Fake acceptance (A3) | Thesis |
| --- | --- | --- | --- | --- |
| Synthetic chain 20 | 20 | 78-100% | 0.3-22% | 100% |
| Synthetic chain 40 | 40 | 0% | 100% | 100% |
| Synthetic chain 60 / 80 / 100 | 60-100 | 0% | 4-73% | 0-7.7% |
| Mined 11 | 42 | 100% (any one step completes a case) | 0% | 99.98% |
| Mined 09 | 113 | 0% (98.5% of actions blocked) | 0% | 0% |
- Her successes from 40 activities on were fake: the agent learned to make exactly 100 legal moves, which triggers
  the engine's limit (A3). Real completion works at 20 activities and fails from 40.

## E1.3 State spaces (no training)
Source: `E1_3_state_counts.md`.
| Graph | Activities | Reachable markings | Shortest accepting trace | Random legal walks that accept |
| --- | --- | --- | --- | --- |
| Expense Report | 5 | 17 | 2 | 100% |
| LoanApp (roles) | 12 (24 actions) | 358 | 5 | 100% |
| Mined 05 | 14 | 324 | 6 | 100% |
| Mined 09 | 113 | >= 2,000,000 | 51 | 100% (but a random action is legal only 2.6% of the time) |
| Synthetic chain 20 / 40 | 20 / 40 | >= 2,000,000 | 5 / 5 | 8.84% / 0.17% |
| Synthetic chain 60 / 80 | 60 / 80 | >= 2,000,000 | not found by search; greedy traces of 213 / 154 events, shortened to 55 / 77 | 0% |

## Reward: A1 / A3 fixes and the new reward (3-5 Nov)
Sources: `A1_A3_switch_results.md`, `Reward_check_expense_results.md`, `Reward_check_loan_results.md`,
`Reward_check_larger_graphs_results.md`, `Late_fall_check_results.md`.
"Sofía + A1" = her reward with the completing step priced, gamma 0.99. "New" = cost and duration penalties plus a
potential-based progress term, +100 on completion, gamma 1. Both with the A2 and A3 fixes. PPO with shield, except
Mined 09 (masked).
| Graph | Measure | Sofía + A1 | New |
| --- | --- | --- | --- |
| Expense | path chosen, w = 0 / w = 1 | fast P2 / fast P2 (cheap P1 at no w) | fast P2 / cheap P1 (switch between w = 0.5 and 0.6, as predicted) |
| Expense | spread: mean cost at w = 0 / w = 1 | about 710 / about 700 | about 710 / about 61 (P1 costs 50; the rest are other paths) |
| LoanApp | cost at w = 1, duration at w = 0 | 1,272 / 551 | 1,212 / 489 |
| LoanApp | Pareto points per seed | 26 | 26 |
| Mined 05 | front | (335, 410), (339, 387) | same |
| Mined 09 (masked) | cost at w = 1 / duration at w = 0 | 3,115 / 3,739 | 2,943 / 3,621 |
| Synthetic chain 20 / 40 (PPO) | acceptance | 91.2-99.4% / 0% | 97.7-99.1% / 0-1.4% |
- Late fall: none on Expense, LoanApp, Mined 05 or Mined 09 at w = 0, 0.5, 1 (acceptance 100% in every 10% window).
- Expense, new reward, w >= 0.8: 24-31% of accepted cases are the cheap path with repeated activities (cost 60-100,
  duration 12,000-24,900); only 0.1-0.6% take P2 or D (`Expense_off_path_traces.md`).
- Episode export for sharing: `short_path_bias_episodes.zip` (1,041,421 episodes from the final 20%, with README).
- Decision (5 Nov): the new reward with gamma 1, A2, A3 and the dead-end fix D1 is the baseline from then on.

## E1.4 Masking (A2 + A3, weights (0,0), her reward)
Source: `E1_4_masking_results.md`.
| Graph | PPO with shield | MaskablePPO |
| --- | --- | --- |
| Synthetic chain 20 | 92.6-99.8% | 99.8-100% (3-8x more completed cases) |
| Synthetic chain 40 | 0% | 0-1.5% |
| Synthetic chain 60 / 80 / 100 | 0% | 0% |
| Mined 09 | 0% | 100% (58-61 steps per case, shortest 51) |

## E1.4b Partway starts, the late fall and the step price (new reward)
Sources: `E1_4b_partway_results.md`, `E1_4b_fall_test_results.md`, `E1_4b_default_duration_results.md`,
`E1_4b_PD_rerun_results.md`, `E1_4b_chain6080_results.md`.
| Run (masked unless stated, w = 0.5) | Final 20% accepted | Notes |
| --- | --- | --- |
| Chain 20, no step price | 34-89% | learns to 99.9%, then falls late (entropy rises again) |
| Chain 20, no price, entropy 0.01 | 35-100% | the fall is slowed, not stopped |
| Chain 20, no price, gamma 0.99 | 99.9-100% | no fall, but gamma 0.99 would break the Expense trade-off |
| Chain 20, price 0.5 per step (default duration 1) | 99.9-100% | no fall, gamma kept at 1 |
| Chain 40, no price: none / trace / random | 0-29% / 92-98% / 0% | trace starts from a 5-event demonstration |
| Chain 40, price: none / trace | 77-98% / 90-99% | the price alone solves chain 40; trace reaches 90% sooner |
| Chain 40, PPO trace: no price / price | 58-80% / 39-70% | |
| Chain 60 / 80, price, 300,000 steps: none / trace | 0% / 0% | trace frontier stuck at the first stage (4-5 events left: 0-31% success); no accepted case from the initial marking in any run |
| Chain 60 / 80, second try: trace, step 1, time limit 3 x events left + 10 | 0% | the last 2-3 events are learned (78-88%), then a wall at 3-4 events left (0-0.4%); initial-marking episodes used 89-92% of the steps |

## E1.5 Other algorithms (masked; new reward)
Sources: `E1_5_exact/` (exact optima), `E1_5_algorithms_results.md` (116 AL_ runs, 11-14 Nov).
Exact optimum per w (Dijkstra over reachable markings; agrees with the stored MiniZinc results and Diaz et al.):
| Graph | w = 0 | w = 0.5 | w = 1 |
| --- | --- | --- | --- |
| Expense | P2 (710, 2,700) | P2 (710, 2,700) | P1 (50, 10,500) |
| LoanApp (roles) | (3,120, 408), all Expert | (1,757.6, 1,161) | (1,092, 1,632), all Junior |
| Mined 05 | (339, 387) | (339, 387) | (335, 410) |
| Chain 20, duration 1 | - | 5 steps, objective 2.5 | - |

MaskablePPO reference (E1.8 masked runs; FD_ on chain 20): gap to the optimum in the weighted objective, and the
share of accepted cases that are optimal:
| Graph | w = 0 | w = 0.5 | w = 1 |
| --- | --- | --- | --- |
| Expense | 0.03-0.31 (76-91% optimal) | 0.02-0.10 (71-83%) | 0.01-0.08 (72-86%) |
| LoanApp | 0.02-0.09 (74-94%) | 0.01-0.11 (53-80%) | 0.01-0.10 (82-97%) |
| Mined 05 | 0.02-0.10 (82-97%) | 0.01-0.11 (78-96%) | 0.02-0.10 (83-93%) |
| Chain 20 | - | 0.42-1.22 (61-86%) | - |

All algorithms, final 20%: acceptance / gap to the optimum (range over seeds and the three weights):
| Graph | MaskablePPO | masked A2C | masked DQN | tabular Q |
| --- | --- | --- | --- | --- |
| Expense | 100% / 0.01-0.31 | 100% / 0.10-0.25 | 99-100% / 1.5-13.7 (long detours) | 100% / 0.009-0.029 |
| LoanApp | 100% / 0.01-0.11 | 100% / 0.49-0.68 | 55-88% / 18-41 | 100% / 0.06-0.17 |
| Mined 05 | 100% / 0.01-0.11 | 100% / 0.28-0.35 | 100% / 0.09-14.1 | 100% / 0.04-0.07 |
| Chain 20 (w = 0.5) | 99.9-100% / 0.42-1.22 | 86-99% / 0.70-12.4 | 10-94% / 0.59-81 | - (too many markings) |
| Wall-clock per run | 7-12 min | 18-24 min | 7-37 min | 3.4-7.6 min |
- Tabular Q is the most reliable near-optimal learner where the state space is small. MaskablePPO is the best
  all-round method. A2C completes cases but on worse paths. DQN with these settings and gamma 1 wanders and does not
  learn good policies in 100,000 steps.
- **Prepared, not started:** DQN check at w = 0.5 (24 runs): (a) gamma 0.99, which keeps the exact optimum at w = 0.5 on
  all three graphs; (b) gamma 1 with final epsilon 0.01.

## E1.6 State abstraction (masked PPO, w = 0.5)
Source: `E1_6_abstraction_results.md` (8 AB_ runs, 14 Nov). The observation is (enabled, included-and-pending) per
event instead of (included, executed, pending).
| Graph | Observation | Accepted, final 20% | Steps per case | Cost / duration | 90% reached at |
| --- | --- | --- | --- | --- | --- |
| Mined 09 | full | 100% | 54.8-55.9 | 2,918-3,026 / 3,698-3,752 | 3,918-4,075 |
| Mined 09 | abstract | 100% | 54.4-56.0 | 2,884-2,967 / 3,648-3,756 | 3,952-4,111 |
| Chain 40 (duration 1) | full | 77-98% | 7.9-13.2 | 0 / 8-13 | 62,555-96,449 |
| Chain 40 (duration 1) | abstract | 90-99% | 6.3-13.5 | 0 / 6-13 | 55,972-84,583 |
- No effect on Mined 09; a small, not clear-cut gain on chain 40 (seeds overlap).
- **Exactness check** (16 Nov, no training, all reachable markings, exact best remaining objective):
  - **Exact on Expense and Mined 05:** 17 to 5 and 200 to 31 states.
  - **LoanApp:** 283 to 94 states, with 8 harmful merges at every w, 3 touching an optimal route. "Ran before,
    pending again" and "never ran" look alike, but a condition is already met in the first. The best shared action
    loses up to 4-10% of the optimum. A policy on the abstract view still reaches the optimum from the initial marking.
  - **Proposed refinement** (not built): an "executed before" bit for pending events; exact on all three with 116
    states on LoanApp.
- **Visited states:** Mined 09 is folded about 12 to 1 (about 950 abstract against 11,000-13,000 full); chain 40 by only
  3-7%. So the chain 40 gain does not come from fewer states.
- **Prepared, not started** (`~/sweeps_gaps.sh`): the abstraction on Expense, LoanApp, Mined 05 at three weights
  (36 runs), and on chain 60/80 with trace starts (4 runs).

## E1.7 Factored actions
Not run yet.

## E1.8 Safe-RL variants (new reward)
Source: `E1_8_safe_rl_results.md`.
| Graph | Measure | Shield | Mask | Penalty (-10) | Lagrangian |
| --- | --- | --- | --- | --- | --- |
| Expense, w = 0 / 0.5 / 1 | compliant accepted | 100% | 100% | 70-100% | 68-99% |
| Expense | episodes with a violation | 0 | 0 | 0.2-30% | 0.6-32% |
| LoanApp, all w | compliant accepted | 100% | 100% | 0% (loophole) | 0% (loophole, lambda 140-144) |
| Mined 05, all w | compliant accepted | 100% | 100% | 0% (loophole) | 0% (loophole, lambda 141-144) |
| Mined 09, w = 0.5 | accepted | 0% | 100% | 0-3% | 0-3% |
| LoanApp spread | cost w = 1 / duration w = 0 | 1,177-1,278 / 476-503 | 1,099-1,167 / 418-452 | - | - |
| Mined 09 | cost, duration at w = 0.5 | - | 2,918-3,026, 3,698-3,752 | - | - |
- Shield and mask never execute a forbidden event. Only the mask works on Mined 09. Penalty and Lagrangian keep a
  one-step loophole on LoanApp and Mined 05. Our Lagrangian is the reward-penalty form.
- **Prepared, not started:** a fifth variant, a fixed penalty of 150 from the start (12 runs, w = 0.5).
