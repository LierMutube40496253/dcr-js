# E1.6 Observation abstraction (run 14 Nov 2026, 8 runs, all OK, prefix AB_)

Setup:
- **Code:** b9e0b3f (branch e16-chain-retry, merged into special-course), WSL, run_local.py.
- **Training:** masked PPO, new reward with gamma 1, w = 0.5, seeds 1-4, 100,352 steps, entropy 0.1. Baseline
  --shaping-fix --fix-false-accept --truncation-fix --fix-dead-end.
- **Switch:** --obs-abstraction enabled_pending. The agent sees 2 bits per event, (enabled, included-and-pending),
  instead of 3, (included, executed, pending). So markings with the same enabled set and the same included-pending
  set are one state for the agent; which events were executed is no longer visible.
- **Comparison:** the same settings with the full observation. Mined 09 against the masked E1.8 runs (SV_Mined09_masked);
  chain 40 (--default-duration 1, no partway starts) against the PD_ runs.

Checked with check_after_al.py: 8 of 8 OK. Script: `analysis/e1_6_abstraction.py`. These are training episodes with
actions sampled from the policy. The final 20% means episodes ending after 80% of the steps.

## Results
| Graph | Observation | Accepted, final 20% (seeds 1-4) | Steps per accepted case | Cost | Duration | First accepted case (step) | 90% over the last 50 episodes reached at |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Mined 09 | full (SV_) | 100, 100, 100, 100 | 54.8-55.9 (shortest 52-53) | 2,918-3,026 | 3,698-3,752 | 70-91 | 3,918-4,075 |
| Mined 09 | abstract (AB_) | 100, 100, 100, 100 | 54.4-56.0 (shortest 52-53) | 2,884-2,967 | 3,648-3,756 | 71-114 | 3,952-4,111 |
| Chain 40 | full (PD_) | 87.9, 76.7, 93.0, 98.2 | 7.9-13.2 (shortest 5) | 0 | 8-13 | 24,910-44,106 | 62,555-96,449 |
| Chain 40 | abstract (AB_) | 97.6, 90.0, 98.6, 95.4 | 6.3-13.5 (shortest 5) | 0 | 6-13 | 6,607-25,810 | 55,972-84,583 |

Accepted % per 10% window (mean of 4 seeds):
| Run | 10 | 20 | 30 | 40 | 50 | 60 | 70 | 80 | 90 | 100 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Chain 40, full | 0.0 | 0.0 | 2.1 | 15.4 | 35.0 | 50.6 | 66.7 | 76.9 | 84.2 | 91.6 |
| Chain 40, abstract | 0.7 | 1.4 | 6.9 | 21.5 | 37.3 | 57.9 | 70.2 | 86.5 | 93.7 | 96.2 |
Mined 09 is at 100% in every window in both versions.

Policy entropy, first / last window:
- **Mined 09:** 0.76 / 0.34 with the full observation, 0.78 / 0.31 abstract.
- **Chain 40:** 2.96 / 2.07 full, 2.97 / 1.86 abstract.

## What this shows
1. **On Mined 09 the abstraction changes nothing that matters.** Acceptance is 100% from about step 4,000 on in both.
   The cases are as long, and cost and duration fall in overlapping ranges, the abstract one slightly cheaper (2,884-2,967
   against 2,918-3,026). Masking already made this graph easy (E1.4), so there was little left to gain.
2. **On chain 40 the abstraction helps a little.** The final level is 90-99% against 77-98%, the first accepted case
   comes earlier in every seed, and 90% is reached 6,000-12,000 steps sooner. The seeds overlap, so with 4 seeds this
   is a modest, not a clear, improvement.
3. **No harm from dropping the executed bits** on these graphs. The policy needs whether an event can fire and whether
   it is still owed, not its history. Executed bits matter only where a condition depends on whether an event has
   happened once. Through the mask, that is reflected in the current enabled set, but not in future ones: the exactness
   check below finds a graph (LoanApp) where this matters.

Caveats:
- 4 seeds, 100,000 steps, one weight.
- Wall-clock times are not compared: the AB_ runs (7-9 min) and the references ran under different machine loads.
- This is one abstraction. State counts: see below.

## Exactness check (16 Nov 2026, no training)
Question: does the abstract view merge markings whose best futures differ? Script
`node-adapter/scripts/abstraction_check.ts` (results in `analysis/E1_6_exact/`).
- **Method:** it enumerates every marking reachable in an episode. An episode ends at the first accepting marking, so
  accepting markings are not expanded. For each w it computes the exact best remaining objective J(m): the cheapest
  sum of w x cost / maxCost + (1 - w) x duration / maxDuration to acceptance, as in the E1.5 exact search, with the
  best role per event.
- **Groups:** markings are grouped by the abstract view (enabled set, included-pending set). Markings of a group have
  the same actions and the same potential (-2 x pending). So with gamma 1, differences in J are differences in the
  agent's value.
- **What is counted:** groups whose J differs, and harmful groups, where no single action is optimal for every marking
  in the group. A group is on an optimal route if it holds a marking m with (best cost from the start to m) + J(m) =
  J(start).
- **Check:** J at the initial marking equals the E1.5 exact optimum for all 9 graph-weight pairs (test q).

| Graph | Reachable markings | Abstract states | Groups with 2+ markings (+ accepting only) | Groups with different J (on an optimal route) | Harmful groups (markings in them) | Largest loss of the best shared action | Best policy on the abstract view, from the start |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Expense | 17 | 5 | 3 (+1) | 0 | 0 | 0 | optimal |
| LoanApp (roles) | 283 | 94 | 55 (+2) | 8 (3) at every w | 8 (60) at every w | 0.088 / 0.195 / 0.106 at w = 0 / 0.5 / 1 (4-10% of J(start)) | optimal (gap 0) |
| Mined 05 | 200 | 31 | 17 (+7) | 0 | 0 | 0 | optimal |

**Expense and Mined 05: the abstraction is exact.** Every group shares its best future and an optimal action, at all
three weights.

**LoanApp: 8 harmful groups, 3 of them touch an optimal route.** In every one, two markings differ only in the executed
bit of an event that is pending again: "ran before, pending again" against "never ran, pending". Example at w = 0.5:
- **The group:** 6 markings with the same view: enabled are Check application form completeness, Appraise property,
  Check credit history and AML check; pending are Appraise property, AML check and Assess loan risk.
- **The two futures:** where AML check ran before, J = 1.32; where it never ran, J = 2.03.
- **Why:** re-running Check application form completeness makes AML check pending again (a response), but its earlier
  execution still satisfies the condition of Assess loan risk. Later Design loan offer excludes AML check, so the owed
  repeat never has to be done. A marking where AML check never ran must run it first.
- **Cost:** no single action is optimal for all 6 markings; the best shared one loses 0.195 (8% of J(start)).
- **Other groups:** the same happens with Appraise property and Check credit history.

**What it means for learning:**
- **The optimum from the initial marking is unaffected.** On LoanApp, the policy "best shared action per abstract
  state" still reaches the exact optimum from the start at every w. Optimal routes that avoid the ambiguous markings
  exist, because the order of the three checks is free.
- **What is lost:** optimal behaviour in the markings off those routes: after a detour, with partway starts, or with
  exploration.
- **Earlier runs:** the abstraction was trained only on Mined 09 and chain 40, which are too large to check exactly.

## State counts (16 Nov 2026)
Reachable markings: from the exactness check above. Mined 09 and chain 40 are too large to enumerate: chain 40 has more
than 1,000,000 reachable markings; Mined 09 ran out of memory at 6 GB. For those, the states visited during training
were counted by replaying the logged actions of every episode from the initial marking
(`node-adapter/scripts/visited_states.ts`, results in `analysis/E1_6_exact/visited_*.json`). The replayed count of
included pending events matched the logged one at every step of all 16 runs.

| Graph | Reachable, full / abstract | Visited in training, full / abstract (4 seeds) | Visited in the final 20%, full / abstract |
| --- | --- | --- | --- |
| Expense | 17 / 5 | - | - |
| LoanApp | 283 / 94 | - | - |
| Mined 05 | 200 / 31 | - | - |
| Mined 09, full observation (SV_) | too many | 11,035-12,927 / 899-1,042 | 1,876-2,377 / 352-575 |
| Mined 09, abstract observation (AB_) | too many | 10,905-12,230 / 942-990 | 1,514-2,391 / 368-552 |
| Chain 40, full observation (PD_) | > 1,000,000 | 39,687-46,082 / 38,220-43,422 | 4,282-8,677 / 4,216-8,489 |
| Chain 40, abstract observation (AB_) | > 1,000,000 | 38,038-46,507 / 36,532-43,494 | 3,779-8,328 / 3,696-8,093 |

Visited counts are given in both views for every run, whichever view the agent saw.
- **Mined 09:** the abstract view folds the visited markings about 12 to 1. The agent with the abstract observation
  does not visit fewer markings.
- **Chain 40:** the abstraction saves only 3-7%: almost every visited marking has its own enabled and pending sets. So
  the small gain on chain 40 does not come from fewer states. A more likely cause is the input: the executed bits
  dropped from the observation are 40 inputs that carry no signal. Not tested.

## Refinement (proposal, not built)
Step 1 found harmful merges on LoanApp, so here is a refinement that splits the groups by their futures, with what it
would cost. It is tested only as a view in the exactness check (`--variant`); dcr_env.py is unchanged.
- **Proposal, `pending_executed`:** add one bit per event, "included, pending, and executed before". It separates
  exactly the markings that differ above.
  - On LoanApp it removes all 8 harmful groups at every w with 116 states instead of 94.
  - 116 is also the number of groups after splitting every abstract group by its J at the three weights. So no
    smaller split by future exists here.
  - On Expense and Mined 05 it adds no state (5 and 31).
  - In dcr_env.py it would be a third bit per event, set only while an event is pending, behind its own switch value
    (for example enabled_pending_executed).
- **Alternatives checked:**
  - **`condition_executed`** (the executed bit of every included condition source) gives the same 116 states on LoanApp.
    It adds a bit to more events in general.
  - **Exact by construction:** the full marking without the executed bits of events that are not condition sources
    (DCR reads the executed bit only through conditions). It hardly reduces anything: 9 of 17, 283 of 283 and 164 of
    200 states.
- **Limit:** pending_executed is exact on these three graphs, not in general. A condition source that is executed, not
  pending, and later re-included could still be merged wrongly. The exactness check would show that on a new graph.

## Prepared runs (not started)
In `~/sweeps_gaps.sh`, together with the E1.5 DQN check and the E1.8 fifth variant:
- **AB_ on Expense, LoanApp, Mined 05:** masked PPO with --obs-abstraction enabled_pending, w = 0, 0.5, 1, seeds 1-4,
  100,000 steps (36 runs). Compare with SV_*_masked, gap to the exact optimum. LoanApp is the graph where the check
  predicts a possible effect.
- **PA_ chain 60 / 80:** the PT_ settings plus the abstraction, seeds 1-2, 300,000 steps (4 runs).
