# A1 and A3 switch runs, 26 Oct - 3 Nov 2026

Setup: special-course branch (22dbcaf), WSL, run_local.py --fast-io, 100,352 steps per run, thesis
settings (300-step limit, step penalty -1.5, entropy 0.1, gamma 0.99 = SB3 default), seeds 1-4.
Window = episodes ending in the final 20% of training. "Real" acceptance = no included event
pending; "fake" = accepting with events pending (A3).
Scripts: analysis/a1_a3_analysis.py (expense | loanapp | synth), analysis/expense_path_returns.py.

Runs: Expense Report base seeds 1-4 (seed 1 from 21 Oct) and fixA1 seeds 1-4; LoanApp base
(`LoanApp_roles`, 22 Oct) and fixA1 seeds 1-4; Synth20/40 A3 only seeds 1-4, compared with E1.2
(her code) and E1.4 PPO with A2 + A3. 100% acceptance in every Expense and LoanApp run.

## 1. A1 on the Expense Report: D disappears, but so does the cheap path

P1 = FillOut>Approve>PayOut (cost 50, duration 10,500). P2 = FillOut>Withdraw (710, 2,700).
D = FillOut>Approve>Withdraw (735, 9,900), valid but dominated. Share of accepting episodes,
mean over 4 seeds (range):

| alpha, eps | Base: P1 | P2 | D | fixA1: P1 | P2 | D |
| --- | --- | --- | --- | --- | --- | --- |
| 0, 0 | 46.4 (41-49) | 6.2 (1-17) | 43.6 (39-46) | 2.9 (0-11) | 91.2 (79-98) | 0.9 (0-4) |
| 1, 0 | 42.5 (42-43) | 2.6 (0-6) | 46.4 (42-54) | 3.2 (0-13) | 93.0 (82-100) | 0.0 |
| 0, 1 | 2.5 | 92.2 | 2.9 | 3.0 | 87.0 | 0.6 |
| 0.5, 0.5 | 7.6 | 81.6 | 7.5 | 0.2 | 97.2 | 0.0 |
| 2, 0.5 | 3.9 | 87.5 | 3.1 | 3.5 | 91.2 | 0.0 |
| 0.5, 2 | 1.8 | 87.7 | 1.5 | 3.6 | 87.6 | 0.1 |

Median cost and duration with fixA1: (710, 2,700) for every pair and seed.

Why (mean reward per step of each path, episodes with no blocked step, all 4 seeds):

| Variant, pair | P1 return (discounted) | P2 return (discounted) | D return (discounted) |
| --- | --- | --- | --- |
| Base (0,0) | 101.00 (98.99) | 99.50 (98.50) | 101.00 (98.99) |
| Base (1,0) | 100.95 (98.95) | 99.49 (98.49) | 100.95 (98.95) |
| fixA1 (1,0) | 102.43 (100.39) | 101.99 (100.96) | 101.45 (99.44) |
| fixA1 (2,0.5) | 101.63 (99.60) | 100.78 (99.77) | 99.71 (97.72) |

- Base: P1 and D get exactly the same reward (both end with a flat +100), so the agent cannot tell
  them apart and splits about 50/50, at every weight pair that favours 3-step paths. Confirms A1.
- fixA1: the Withdraw cost (700, the graph maximum, so penalty = alpha) is now charged on the
  final step, and D is gone (0-0.9%). The fix works as designed.
- But the cost-focused agent now takes P2 (710) instead of P1 (50). Comparing the two paths at
  weights (alpha, 0), step by step: both earn the same progress bonus (+4 in total: P1 resolves
  Approve and PayOut, P2 excludes both), so progress is not the cause. P1 is better on cost by
  alpha x (710 - 50)/700 = 0.94 x alpha. P1 is worse by one extra step penalty
  (0.5) and because its +100 arrives one step later (about 1.0 after discounting with 0.99).
  Exactly: discounted P1 - P2 = -1.50 + 0.93 x alpha (checks: -0.57 at alpha 1, matching the table).
  So the cost-focused agent prefers the cheap path only when alpha > 1.6. With gamma = 1 the
  condition would be alpha > 0.53 (P1 ahead by 0.44 at alpha 1, a small margin).
- So the Expense Report front collapses to one point (710, 2,700) with fixA1, while the base
  version reached P1 (cost 50) in about 45% of episodes, but only by luck (tied with D).

## 2. A1 on the Loan Application: works as intended

| Metric | Base (22 Oct) | fixA1 |
| --- | --- | --- |
| Pareto points per seed (excluding (0,0)) | 25.75 +/- 0.50 (26, 25, 26, 26) | 26.75 +/- 0.96 (26, 27, 26, 28) |
| Min-cost / min-duration points | (1092, 1632) / (3120, 408), all seeds | same, all seeds |
| Acceptance, final 20% | 99.9-100% | 100% |
| Mean cost at (1,0) | 1437.4 +/- 21.7 | 1272.8 +/- 90.1 (-11%) |
| Mean duration at (0,1) | 644.5 +/- 16.3 | 502.8 +/- 31.6 (-22%) |
| Expert share, Assess loan risk, (1,0) -> (0,1) | 48.6-51.6% -> 48.4-49.8% | 2.1-8.2% -> 91.1-98.6% |
| Case ends with Assess loan risk | 99.9% | 99.9% |
| Blocked steps (share of all steps) | 13.29 +/- 0.68% | 13.23 +/- 0.70% |
| Fake accepts, whole run (A3 not on) | 17 | 15 |

- Assess loan risk ends almost every case, so in her version its role was never priced and picked
  at random (about 50%). With fixA1 it follows the objective like the other events: Junior when
  cost-focused, Expert when duration-focused (final-step Expert share 2-14% at (1,0) and (2,0.5),
  91-99% at (0,1) and (0.5,2)). At balanced (0.5,0.5) it stays about 50%, as expected.
- This confirms the E1.1 finding that the thesis' "role-indifferent" result for Assess loan risk
  came from A1, not from its cost-duration profile.
- Unlike the Expense Report, the choice here is between roles for the same final step, so no path
  length difference (and no discount effect) is involved.
- Caveat (M1): 99.9% of accepted cases still end at Assess loan risk without any loan decision,
  so these gains are measured on a model in which the decision step is skipped.
- Note: the blocked-step share is not the same measure as the 1.23% illegal ratio in E1.1.

## 3. A3 alone on Synth20 and Synth40 (weights 0,0)

| Graph, variant | Real accept, final 20% (per seed) | Fake accept | Real accepts, whole run | Legal steps per episode, final 20% |
| --- | --- | --- | --- | --- |
| Synth20, E1.2 her code | 78.2, 98.5, 99.5, 99.7% | 0.3-21.8% | 532-5,906 | 5.6-27.4 |
| Synth20, A3 only (new) | 1.5, 10.0, 1.5, 98.5% | 0% | 6-1,197 | 18.7-266.8 |
| Synth20, E1.4 PPO A2 + A3 | 99.8, 98.5, 92.6, 99.6% | 0% | 840-3,748 | 7.4-29.9 |
| Synth40, E1.2 her code | 0% | 100% (all seeds) | 0 | exactly 100.0 |
| Synth40, A3 only (new) | 0% | 0% | 0, 0, 1, 0 | 147-213 |
| Synth40, E1.4 PPO A2 + A3 | 0% | 0% | 0, 0, 1, 0 | 229-251 |

- Synth40: with A3 fixed the 100% "success" of her code disappears completely: one real
  completion in 4 runs (seed 3, step 4,240, the same with and without A2). Same as E1.4.
- Synth20: A3 alone breaks learning in 3 of 4 seeds (1.5-10% real completion, about 250 legal
  steps per episode, almost every episode runs to the 300-step limit), while A3 + A2 succeeds in
  all 4 seeds. The first real completion is at the same step in both (1,123; 27; 8,745; 2,594),
  so both variants share the same early behaviour. The only code difference between them is
  how an episode cut off at the step limit is reported (A2), so the A2 fix is what makes learning
  succeed here. Seed 4 found the goal often enough early on
  to learn anyway.
- Consequence: A3 should only be used together with A2. Without the fake +100, most early
  episodes end at the step limit, and reporting those as terminal (her A2 behaviour) teaches the
  value function wrong targets. The mechanism is not analysed further here.
- Her code's Synth20 success (E1.2) was partly helped by the fake +100 (seed 1: 21.8% fake).

## Summary for Hugo
1. A1 fix confirmed on both graphs: the last event's cost and role now count. LoanApp improves
   (cost -11% at (1,0), duration -22% at (0,1), Assess loan risk roles now follow the objective,
   front 26.75 vs 25.75 points).
2. On the Expense Report the fix exposes a second problem: the cheap path (3 steps) pays one
   extra step penalty (0.5) and gets its +100 one step later (about 1.0 after discounting), about
   1.5 reward units in total, while its whole cost advantage is worth only 0.94 x alpha (costs are
   divided by the largest event cost, 700). So the cost-focused agent prefers the cheap path only
   for alpha above about 1.6 (about 0.5 with gamma = 1). The reward scale (bonus size, cost
   normalisation, step penalty, gamma) needs a decision.
3. A3 must be paired with A2; alone it makes Synth20 fail in 3 of 4 seeds.
4. Synth40 remains unsolved by PPO with any of the fixes (as in E1.4).
