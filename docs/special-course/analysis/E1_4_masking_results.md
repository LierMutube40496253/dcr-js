# E1.4 Masking vs no masking, both with fixes A2 + A3 (24-25 Oct 2026)

Setup: special-course branch (b37e17f), WSL, run_local.py, weights (0,0), seeds 1-4,
100,352 steps per run, thesis settings (300-step limit, step penalty -1.5, entropy 0.1).
Both sweeps with --fix-false-accept (A3) and --truncation-fix (A2). Sweep A: PPO (her agent).
Sweep B: MaskablePPO with the engine's enabled set as mask. 56/56 runs OK, 0 dead ends.
Window: episodes ending in the final 20% of training. Fake acceptances: 0 in every run (A3 fix works).
Script: analysis/e1_4_masked_vs_unmasked.py.

| Graph | Events | L_min | Real completion, final 20%: PPO + fixes | Real completion: masked + fixes | Legal steps per completed episode (final 20%): PPO | Masked | First real completion (step): PPO | Masked |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Synth20 | 20 | 5 | 92.6-99.8% | 99.8-100% | 6.8-25.7 | 5.4-7.2 | 27-8,745 | 911-5,847 |
| Synth40 | 40 | 5 | 0% (1 completion in all 4 runs) | 0-1.5% (6 completions in all 4 runs) | - | 9 | 4,240 (1 seed) | 33,607 / 72,605 (2 seeds) |
| Synth60 | 60 | unknown | 0% | 0% | - | - | never | never |
| Synth80 | 80 | unknown | 0% | 0% | - | - | never | never |
| Synth100 | 100 | unknown | 0% | 0% | - | - | never | never |
| Mined11 | 42 | 1 | 100% | 100% | 1.0-1.1 | 1.0-1.5 | 1-11 | 1-7 |
| Mined09 | 113 | 51 | 0% (never, in any run) | 100% in every episode | - | mean 57.9-61.2, best 53-54 | never | 70-91 |

Completed episodes per run: Synth20 PPO 1,111-3,932 vs masked 8,861-9,592; Mined09 masked 1,601-1,630.

## Findings
1. Masking solves graph 09, the realistic 113-activity graph: from 0% (no completed case in any
   run) to 100% of episodes, from the very first episode on. The agent also learns better routes
   than random: legal steps per case fall from about 82 (E1.3 random walk) to 58-61 by the end,
   with the best cases at 53-54, against a minimum of 51.
2. On Synth20 both work; masking makes learning more efficient (about 3-8x more completed cases
   in the same budget) and the cases shorter (5.4-7.2 steps vs 6.8-25.7, minimum 5).
3. On the synthetic chains from 40 events on, masking does not move the limit: 6 completions in
   4 masked runs at 40 events, none from 60. As E1.3 predicted (masked random walks finish 0.17%
   at 40 events and 0% from 60), the obstacle there is finding the way to an accepting marking at
   all, not wasted actions.
4. Graph 11 is trivial for both (one step finishes a case).
5. With A3 fixed, no fake completions appear anywhere; the E1.2 "successes" from 40 events on
   disappear, confirming the E1.2 analysis.

## Next
- Synthetic chains: masking alone is not enough. Candidates: starting episodes partway through
  (shared with Study 2, E2.3), reward shaping towards acceptance, longer training. Decide with Hugo.
- D1 (dead ends terminated instead of truncated): decided, implement before the next runs.
