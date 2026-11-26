# E1.4b Partway starts on the synthetic chains (run 5 Nov 2026, 32 runs, all OK, prefix PS_)

Setup: special-course branch, code 428a890, WSL, run_local.py, seeds 1-4, 100,352 steps, w = 0.5,
entropy 0.1, 300-step limit. Baseline: --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix
--fix-dead-end. Sweep time 15:16-17:37 (2 h 21 min, three runs at a time); 7-22 min per run.
Checked with check_5nov_ps.py: 32 of 32 finished with the intended switches.
Scripts: analysis/e1_4b_partway.py, analysis/e1_4b_decay_check.py.

Modes: none; random (legal random prefix of up to 20 events); trace (one demonstration, frontier j,
start at j + geometric offset; moves back at 80% success over 20 episodes at j, forward at 15%).
Demonstrations: the shortest traces from E1.3, 5 events on both chains:
chain 40 `1 2 3 4 5`, chain 20 `1 17 2 11 12`. So trace mode has only 4 stages on these graphs.

How to read the numbers:
- All acceptance figures are episodes from the initial marking, and accepted means 0 pending.
- 20% of episodes start at the initial marking by rule. A trace-mode episode with prefix length 0
  also starts there, so once j = 0 about 60% do (0.2 + 0.8 x 0.5). They are real initial starts.
- These are rates during training, with actions sampled from the policy. There is no separate
  evaluation of the final policy.
- Early trace bins on chain 40 are small: about 6-13 initial episodes per run per bin in the first
  30% of training.

## Result in short
1. **Trace mode solves chain 40.** Masked: 92-98% in the final 20%, against 0-29% with no partway
   starts. PPO: 58-80%, against 0-1.5%.
2. **Random prefixes do nothing:** 1 accepted case in 8 runs (559 initial episodes). The papers
   predicted this.
3. **There is a problem with the new baseline on chain 20.** Masked acceptance reaches 99.9%, then
   falls to 34-60% by the end of training, with or without partway starts. It looks like the
   reward gives no reason to finish while the entropy bonus still pushes the policy to spread out.
   This is not tested yet and it affects the chain 60/80 plan (see the section below).

## Acceptance, final 20% of training
| Graph | Agent | Mode | Accepted %, seeds 1-4 | Initial episodes in window | Accepted, whole run |
| --- | --- | --- | --- | --- | --- |
| Chain 40 | PPO | none | 0, 0, 1.5, 0 | 67-68 | 0, 0, 2, 0 |
| Chain 40 | PPO | random | 0, 0, 0, 0 | 7-19 | 0, 0, 0, 0 |
| Chain 40 | PPO | trace | 74.7, 79.7, 57.8, 65.9 | 45-133 | 72, 129, 30, 64 |
| Chain 40 | Masked | none | 1.5, 0, 29.0, 2.9 | 67-93 | 11, 2, 39, 2 |
| Chain 40 | Masked | random | 0, 0, 0, 0 | 7-19 | 0, 0, 1, 0 |
| Chain 40 | Masked | trace | 97.3, 97.9, 92.3, 98.5 | 494-1,155 | 2,593, 2,836, 473, 2,321 |
| Chain 20 | Masked | none | 81.5, 88.7, 34.1, 85.6 | 85-248 | 2,510, 3,453, 2,100, 3,240 |
| Chain 20 | Masked | trace | 21.3, 73.3, 87.6, 20.0 | 45-153 | 1,276, 1,893, 1,939, 1,233 |

No false finishes and no dead ends in any run, so D1 never fired here. Illegal moves: 0 in all masked
runs; 25,000-41,000 attempted and blocked per unmasked run, a quarter to two fifths of its steps.

## Acceptance over training (%, mean of 4 seeds, per 10% of training)
| Run | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chain 40, masked, trace | 0.0 | 8.0 | 7.6 | 37.0 | 58.0 | 77.0 | 75.5 | 83.6 | 93.3 | 97.4 |
| Chain 40, masked, none | 0.0 | 1.5 | 0.0 | 3.3 | 2.1 | 1.4 | 4.1 | 3.8 | 6.8 | 9.6 |
| Chain 40, masked, random | 0 | 0 | 0 | 0 | 0 | 3.1 | 0 | 0 | 0 | 0 |
| Chain 40, PPO, trace | 0.0 | 0.0 | 0.0 | 5.1 | 5.4 | 11.5 | 4.4 | 30.6 | 53.2 | 74.2 |
| Chain 40, PPO, none | 0.7 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.7 |
| Chain 40, PPO, random | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Chain 20, masked, none | 27.1 | 65.4 | 92.6 | 99.4 | 99.8 | 99.9 | 99.1 | 88.3 | 79.8 | 60.5 |
| Chain 20, masked, trace | 23.8 | 58.2 | 92.2 | 98.1 | 99.6 | 99.2 | 93.1 | 76.0 | 58.4 | 34.4 |

The masked none mean on chain 40 comes mostly from seed 3 (35% in the last bin; the others 0-3%).
With the old reward (E1.4) the same agent had 6 completions in 4 runs; here it has 54, 39 of them in
seed 3. So the new reward may help a little without partway starts, but only one seed shows it.

## When j reached 0
| Graph, agent | Seed 1 | Seed 2 | Seed 3 | Seed 4 |
| --- | --- | --- | --- | --- |
| Chain 40, masked | 39,010 | 36,338 | 85,341 (2 moves forward) | 52,417 |
| Chain 40, PPO | 95,754 | 84,041 | not reached, ends at j = 1 (1 forward) | 95,052 (1 forward) |
| Chain 20, masked | 24,525 | 25,188 | 31,949 | 26,584, back to j = 1 at 95,145 |

- Chain 40, masked: the first accepted case from the initial marking came before j = 0, at 17,484-
  43,396. Over the last 50 initial episodes, 90% was reached 4,300-8,600 steps after j = 0 (43,943-90,799).
- Chain 40, PPO: 50% was reached only at 83,324-97,548 and 90% never. It was still rising at the end,
  so this budget stops it early. Masking reaches j = 0 sooner in every seed.
- Chain 20: trace mode gives no speed-up. 90% at 25,705-33,862 with trace, 21,688-30,953 without.
- Steps per stage on chain 40, masked, without moves forward: 1,805-26,736. The first stages take
  longest.

## Cost and duration of accepted cases
0 and 0 in every accepted case in every run. The chains have no costs or durations, so these runs test
learning only and say nothing about the trade-off. Legal steps per accepted case, final 20%, chain
40: masked trace 5.8-7.2, PPO trace 5.7-8.0 (minimum 5).

## Did the agent find traces other than the demonstration?
- **Chain 40: no.** In trace mode, all 8,518 accepted cases contain `1 2 3 4 5` in that order: 3,757
  exactly (44%), the rest with extra events in between, mostly a repeated event. No run on chain 40
  found another trace of length 5. This is not caused by the demonstration: all 56 accepted cases
  without partway starts also contain it. The one exception is the single random-mode case: 283
  events, not containing all five.
- **Chain 20: yes.** All four length-5 orders appear in all 8 runs (`1 17 2 11 12`, `1 2 17 11 12`,
  `1 2 11 17 12`, `1 2 11 12 17`), and the exact demonstration is only 5% of accepted cases with
  trace mode (343 of 6,341) and 2% without. None shorter than 5.
- So on chain 20 the demonstration does not tie the agent to one route. Chain 40 cannot tell us
  this, since its other routes seem to be rare or very long. We have not shown that `1 2 3 4 5` is
  the only short one.

## The late fall in acceptance
Mean of 4 seeds, per 10% of training, from the run logs:

| Chain 20, masked, new reward, none | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Accepted % | 27.1 | 65.4 | 92.6 | 99.4 | 99.8 | 99.9 | 99.1 | 88.3 | 79.8 | 60.5 |
| Legal steps per accepted case | 115 | 112 | 73 | 28 | 12 | 15 | 25 | 59 | 66 | 94 |
| Policy entropy | 2.54 | 2.44 | 2.30 | 2.02 | 1.50 | 1.50 | 1.67 | 2.09 | 2.21 | 2.33 |
| Explained variance | 0.10 | 0.14 | 0.23 | 0.37 | 0.67 | 0.91 | 0.98 | 0.98 | 0.99 | 0.99 |

| Chain 20, masked, old reward (E1.4) | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Accepted % | 13.8 | 43.7 | 78.1 | 96.9 | 99.7 | 99.9 | 100 | 100 | 99.9 | 100 |
| Legal steps per accepted case | 63 | 64 | 59 | 26 | 11 | 8 | 7 | 6 | 6 | 6 |
| Policy entropy | 2.55 | 2.54 | 2.43 | 2.20 | 1.61 | 1.15 | 0.80 | 0.57 | 0.48 | 0.49 |

The policy learns the task and then partly unlearns it, in all 8 chain 20 runs, with and without
trace starts. Last-bin acceptance per seed: 71, 77, 26, 67 without; 18, 50, 63, 6 with.

**Likely explanation (not tested):** a chain has no costs and the new reward has no step penalty, and
with gamma = 1 a case finished in 5 steps and one finished in 250 are worth the same +100. Once the
value estimate is accurate (explained variance 0.99), advantages are close to 0 and the entropy bonus
(0.1) is the main thing left in the policy update, so the policy spreads out again until it no longer
finishes within 300 steps. The E1.4 runs have the same entropy bonus and do not fall, but they differ
in step penalty, gamma and reward together, so this comparison does not isolate one cause.

**Update, tested in `E1_4b_fall_test_results.md`:** gamma 0.99 removes the fall on chain 20 (99.9-100% in
every seed); entropy 0.01 only slows it (one seed falls to 10.5%). So the root is that a long finish is worth
as much as a short one; the entropy bonus only sets how fast the policy drifts.

What this changes:
- **The 4-5 Nov reward check.** It found no wandering on Synth20 without the step penalty, but those
  runs were unmasked and still learning at 100,000 steps (99.2% and rising, entropy 2.29), so they
  had not reached this point. "Equal on Synth20" holds for PPO at this budget, not for masked. Graphs
  with costs or durations have some pressure to finish, and masked Mined 09 stayed at 99.7%, so the
  decision may still be right for them; this needs checking on graphs with zero-cost stretches.
- **Chain 40, 97% may be a snapshot.** Entropy is 1.5-2.3 in the last bin and explained variance 0.94,
  close to where chain 20 began to fall. Seed 1 may have started: entropy 1.51 to 2.10 and 97.8% to 96.7% in the
  last bin, which is too little to conclude from.
- **Chain 60/80.** See below.

## Findings and next steps
1. Partway starts from a demonstration work on chain 40 and work better with masking. They need a known
   trace. On chain 40 that trace is the BFS shortest path, so this does not show the agent finding
   a solution on its own.
2. Random prefixes are not worth continuing on these graphs.
3. Before chain 60/80: test the late fall on chain 20 first (masked, none, 4 seeds, about 30 min):
   `--ent-coef 0.01` keeps the objective; `--gamma 0.99` adds a preference for shorter cases. Changing
   the entropy coefficient for this baseline is a change from the thesis settings, and should be noted.
4. Chain 60/80 at 100,000 steps will most likely not reach j = 0. Chain 40 took 36,000-85,000 steps for
   4 stages of one event each; chain 60 and 80 have 18-19 stages of 3-4 events each. So they probably
   need several hundred thousand steps (an extrapolation), well past the point where chain 20 starts
   to fall.
