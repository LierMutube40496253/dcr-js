# Chain 60 and 80 with partway starts and a step price (run 11 Nov 2026, 12 runs, all OK, prefix PS_)

Setup:
- **Code and tools:** 43512bb, WSL, run_local.py.
- **Training:** masked PPO, w = 0.5, 300,000 steps (301,056 taken), entropy 0.1. Baseline --shaping-fix --gamma 1.0
  --fix-false-accept --truncation-fix --fix-dead-end, plus --default-duration 1: every step costs 0.5.
- **Trace runs:** seeds 1-4, with the shortened demonstrations: chain 60 has 55 events and a frontier step of 3
  (18 stages); chain 80 has 77 events and a step of 4 (19 stages).
- **None runs (controls):** seeds 1-2.

Sweep 16:46-18:26; the chain 80 control was skipped for disk space and run 18:29-18:48. Runs took 18-39 min each.
Checked with check_ps6080.py: 12 of 12 OK. Script: `analysis/e1_4b_chain6080.py`.

## Result in short
**Nothing learned from the initial marking, on either chain, with or without trace starts.**
- **Acceptance:** 0% in every 10% window of every run. Not one accepted case from the initial marking in any run,
  and no dead ends.
- **Frontier:** it never got past the first stage. It moved back and forth between one event left and 4 (chain 60)
  or 5 (chain 80) events left, 19-33 times per run.
- **Last frontier position:** j = 51 on chain 60 (all seeds); j = 72 or 76 on chain 80. j = 0 was never reached.

## Initial-marking episodes
| Run | Final 20% accepted, per seed | Accepted cases, whole run | Initial episodes per 10% window | Policy entropy, first / last window |
| --- | --- | --- | --- | --- |
| Chain 60, none (2 seeds) | 0, 0 | 0 | 100 | 3.01 / 2.29 |
| Chain 60, trace (4 seeds) | 0, 0, 0, 0 | 0 | 19-38 | 3.44 / 2.83 |
| Chain 80, none (2 seeds) | 0, 0 | 0 | 100 | 3.06 / 1.28 |
| Chain 80, trace (4 seeds) | 0, 0, 0, 0 | 0 | 19-32 | 3.70 / 3.12 |

## Frontier
| Run | Moves (of which forward) | Last j | Lowest j | First move at |
| --- | --- | --- | --- | --- |
| Chain 60, seed 1 | 19 (9) | 51 | 51 | 35,761 |
| Chain 60, seed 2 | 21 (10) | 51 | 51 | 47,788 |
| Chain 60, seed 3 | 27 (13) | 51 | 51 | 39,356 |
| Chain 60, seed 4 | 23 (11) | 51 | 51 | 38,182 |
| Chain 80, seed 1 | 28 (14) | 76 | 72 | 42,058 |
| Chain 80, seed 2 | 22 (11) | 76 | 72 | 63,986 |
| Chain 80, seed 3 | 31 (15) | 72 | 72 | 52,246 |
| Chain 80, seed 4 | 33 (16) | 72 | 72 | 52,570 |
Chain 60 starts at j = 54 (1 event left) and moves to 51 (4 left). Chain 80 starts at 76 (1 left) and moves to
72 (5 left). Every move forward is a return to the start value after success at the lower j fell to 15% or less.

## Partway episodes by start point (seed 1, whole run)
| Chain | Events left | Episodes | Accepted | Legal steps per accepted case |
| --- | --- | --- | --- | --- |
| 60 | 1 (prefix 54) | 435 | 75.9% | 1.4 |
| 60 | 2 | 130 | 69.2% | 10.7 |
| 60 | 3 | 253 | 46.2% | 12.1 |
| 60 | 4 (prefix 51) | 530 | 30.9% | 11.3 |
| 80 | 1 (prefix 76) | 592 | 63.0% | 1.3 |
| 80 | 2 | 44 | 36.4% | 2.3 |
| 80 | 3 | 74 | 5.4% | 4.0 |
| 80 | 4 | 132 | 1.5% | 17.0 |
| 80 | 5 (prefix 72) | 280 | 0.0% | - |

## What this shows
1. **On these chains, even the last few events of the demonstration are hard.** With 4-5 events left the agent
   succeeds 0-31% of the time and needs about 11 steps where the demonstration needs 4. On chain 40 the whole
   5-event demonstration was learned stage by stage. Here a stage of 3-4 events is too large a jump, so the frontier
   bounces between the first two positions.
2. **There are very few episodes.** A failing episode runs the full 300 steps, so a trace run sees only about
   1,700 episodes in 300,000 steps (about 400-600 at each frontier position). On chain 40 the masked trace runs had
   1,500-5,000 episodes in 100,000 steps.
3. **Without partway starts nothing happens at all.** No accepted case in 600,000 steps over two seeds per chain.
   Masked random walks also never finish on chains 60-100 (E1.3). The step price that solved chain 40 does not help
   when a route is never found.

## Options for a next attempt (not run)
- **A frontier step of 1 instead of 3-4,** as on chain 40. That means 54 and 76 stages, so far more steps.
- **A shorter time limit for partway episodes** (`--partway-timelimit-factor`, already implemented; RFCL shrinks the
  limit the same way). A failed episode would stop after about 2-3 times the events left instead of 300 steps, giving
  roughly 10-20 times more episodes for the same budget.
- **A better demonstration.** The shortened traces (55 and 77 events) are not proved shortest and pass through
  markings with many pending events.

Caveat: 4 seeds for trace, 2 for none. These are training episodes with actions sampled from the policy.

## Second try (14-15 Nov 2026, 4 runs, all OK, prefix PT_)
Same settings, with two changes: frontier step 1 instead of 3-4, and a time limit for partway episodes of
3 x (events left) + 10. Factor 3 was chosen because accepted partway cases in the first try needed about 1.4 steps
with 1 event left and 11-12 with 2-4 left. Seeds 1-2 per chain, 300,000 steps.
- **Code:** b9e0b3f.
- **Run history:** seed 1 of chain 60 ran on 14 Nov. The other 3 runs were cut off by the laptop turning off and
  rerun on 15 Nov, 21:56-22:26.
- **Wall time:** 19-30 min per run.
- **Check:** `check_after_al.py`, 12 of 12 OK (with the 8 E1.6 runs).

**Result: still no accepted case from the initial marking** in any of the 4 runs.
| Run | Frontier moves (forward) | Lowest j | Last j | Initial episodes accepted |
| --- | --- | --- | --- | --- |
| Chain 60, seed 1 | 69 (33) | 51 (4 events left) | 51 | 0 of 892 |
| Chain 60, seed 2 | 68 (33) | 52 (3 left) | 52 | 0 |
| Chain 80, seed 1 | 75 (37) | 74 (3 left) | 75 | 0 of 921 |
| Chain 80, seed 2 | 68 (33) | 74 (3 left) | 74 | 0 |

Partway episodes by start point, seed 1, whole run:
| Chain | Events left | Episodes | Accepted | Mean steps | Steps per accepted case |
| --- | --- | --- | --- | --- | --- |
| 60 | 1 | 1,205 | 77.7% | 4.2 | 1.6 |
| 60 | 2 | 801 | 78.9% | 7.5 | 5.2 |
| 60 | 3 | 1,093 | 77.8% | 10.2 | 7.7 |
| 60 | 4 | 511 | 0.4% | 22.0 (limit 22) | 18.0 |
| 80 | 1 | 1,813 | 80.5% | 3.5 | 1.2 |
| 80 | 2 | 1,255 | 87.5% | 4.0 | 2.3 |
| 80 | 3 | 700 | 0.0% | 19.0 (limit 19) | - |

**What changed.**
- **Step 1 helps:** the frontier now moves in single events, and the agent masters the last 3 events on chain 60
  and the last 2 on chain 80 (78-88% success).
- **But then it hits a wall:** one more event drops success to 0-0.4%. Almost every attempt then runs into the time
  limit, and success falls back below 15%, so the frontier bounces at the wall (68-75 moves, half of them forward).

**Why it is so hard there** (from replaying the demonstrations, `node-adapter/scripts/demo_tail.ts`):
- **Many choices:** near the end of these traces 37-50 events are enabled in each marking, against about 17 on chain 40.
- **Chain 60:** from 4 events left, the next two demonstration events leave the number of included pending events
  unchanged (2). The progress term gives no signal for picking them, so the agent must find two specific events in a
  row among about 37 without a hint.
- **Chain 80:** the next event at 3 left does reduce pending (2 to 1), so this explains only part of the wall there.
  Not tested further.

**Where the budget went:** the 20% of episodes that start at the initial marking still run the full 300 steps and
never succeed. With partway episodes now short, they took 89-92% of all steps; partway episodes got only about a tenth.

Options (not run):
- **Budget:** reduce the share of initial-marking episodes during training (for example 5%, or every n-th episode
  for evaluation only).
- **Choosing the hard events:** add a hint the progress term lacks. One is a potential that also counts the
  demonstration's events still to execute, which is demonstration-specific. Another is exploration that prefers
  rarely chosen events.
- **A better demonstration:** a demonstration with fewer enabled alternatives near its end, if one exists.
