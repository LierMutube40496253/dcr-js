# E1.2 Scaling baseline (Sofía's unmasked, shielded PPO), 22-23 Oct 2026

Setup: special-course branch, WSL, run_local.py, weights (0,0), seeds 1-4, 100,352 steps per run,
thesis settings (300-step limit, step penalty -1.5, entropy 0.1). 28/28 runs OK.
Graphs: our reconstruction of her synthetic chain-plus-noise graphs (20-100 events, seed 1,
noise 2.0; relation counts match her scaling_rl_results.json) and mined graphs 11 and 09.
Window: episodes ending in the final 20% of training.
"Real" acceptance = accepting with no included event pending. "Fake" = flagged accepting while
events are still pending: the engine's internal 100-legal-step limit (issue A3).
Script: analysis/e1_2_real_vs_fake.py.

| Graph | Events | Real accept, final 20% (4 seeds) | Fake accept, final 20% | Real accepts in whole run | Illegal %, last 10% | Legal steps per episode (final 20%) | Thesis (her 20k-step diagnostic) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Synth20 | 20 | 78-100% (mean 94%) | 0.3-22% | 532-5,906 per run | 3.5-17% | 5.6-27 | 100% |
| Synth40 | 40 | 0% | 100% in all 4 seeds | 0 | 16-39% | exactly 100.0 | 100% |
| Synth60 | 60 | 0% | 28-73% (mean 57%) | 0 | 61-70% | 81-95 | 7.7% |
| Synth80 | 80 | 0% | 16-38% (mean 27%) | 0 | 72-77% | 73-76 | 0% |
| Synth100 | 100 | 0% | 4-15% (mean 12%) | 0 | 77-82% | 53-66 | 0% |
| Mined11 | 42 | 100% | 0% | about 73,000-81,000 | 2-6% | 1.0 | 99.98% |
| Mined09 | 113 | 0% | 0% | 0 | 98-99% | 4-5 | 0% (50k-step diagnostic) |

## Findings

1. On the synthetic chains, her agent only truly completes cases at 20 events. From 40 events on,
   every "accepting" episode in our runs is fake: the agent learned to make exactly 100 legal moves
   (mean 100.0 at 40 events), which triggers the engine's limit and pays +100. This is reward
   hacking of issue A3.
2. Her own diagnostic numbers fit the same mechanism (scaling_rl_results.json, final 20%):
   - 40 events: mean episode length 235.9 steps with 56.9% illegal = about 102 legal steps.
   - 60 events: 298.9 steps, 71.5% illegal = about 85 legal steps; only a few episodes reach 100.
   - 80 and 100 events: 300 steps (the limit) with 86.6-89.5% illegal = 32-40 legal steps, never 100.
   So her reported "works at 40, collapses between 40 and 60" very likely measures whether the agent
   can make 100 legal moves within 300 steps, not whether it completes cases. Her per-episode
   logs are not available to confirm this directly.
3. Mined graph 11 (42 activities) works, but it is trivial: any single legal first action
   completes the case (L_min = 1; mean legal steps 1.0). It is not evidence of scaling to 42
   actions on a real multi-step task.
4. Mined graph 09 (113 activities, 51-step minimum): 0% acceptance, 98.5% of actions blocked,
   4-5 legal moves per 300-step episode. Same as the thesis. No fake acceptances (never 100 legal moves).
5. Revised baseline: on non-trivial graphs, her agent is shown to work up to about 20 events
   (Synth20; graph 05 with 14 events and a 6-step minimum in the thesis), and fails from 40.
   The limit masking has to move is therefore between 20 and 40 events, not 42-60.

## Consequences
- A3 must be fixed before E1.4 (masking): with every step legal, a masked agent reaches 100 legal
  steps even faster and would show fake success everywhere.
- The thesis claim about the scaling ceiling (abstract, 9.5, 10.4) and the proposal's "approx 42
  pairs" need revising; this goes to Hugo.
- Every later scaling result should report real and fake acceptance separately.
