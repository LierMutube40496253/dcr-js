# Expense Report, new reward, w >= 0.8: accepted cases on neither the cheap nor the fast path (11 Nov 2026)

Data: `short_path_bias_episodes.zip` (episodes ending in the final 20% of training, PPO with shield, new reward,
gamma 1, 4 seeds, 100,352 steps).
- **P1, cheap:** FillOut > Approve > PayOut, cost 50, duration 10,500.
- **P2, fast:** FillOut > Withdraw, cost 710, duration 2,700.
- **D, dominated:** FillOut > Approve > Withdraw, cost 735, duration 9,900.

| w | Accepted cases | P1 | P2 | D | Other | Other cases ending with PayOut | Distinct other traces |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.8 | 22,617 | 67.9% | 0.6% | 0.3% | 31.2% (7,046) | 99.3% | 185 |
| 0.9 | 23,163 | 75.5% | 0.6% | 0.1% | 23.8% (5,512) | 99.3% | 185 |
| 1.0 | 22,415 | 70.4% | 0.3% | 0.1% | 29.3% (6,557) | 99.7% | 277 |

P1 share per seed: 51.5-80.6% at w = 0.8, 61.6-94.0% at w = 0.9, 67.4-77.0% at w = 1.0.

**Almost all other cases are the cheap path with extra, repeated activities.** They end with PayOut after Approve,
with a FillOut, Approve or Reject done again in between. The median length is 4 steps, the longest 15-21. The
most common, as a share of accepted cases at that w:
| Trace | Cost | Duration | w = 0.8 | w = 0.9 | w = 1.0 |
| --- | --- | --- | --- | --- | --- |
| FillOut > Approve > FillOut > PayOut | 60 | 12,000 | 15.5% | 7.2% | 5.1% |
| FillOut > FillOut > Approve > PayOut | 60 | 12,000 | 4.0% | 6.3% | 6.1% |
| FillOut > Approve > Approve > PayOut | 75 | 17,700 | 2.1% | 0.9% | 4.9% |
| FillOut > Approve > Reject > PayOut | 80 | 17,700 | 1.1% | 1.7% | 0.8% |
| FillOut > Approve > FillOut > Approve > PayOut | 85 | 19,200 | 0.8% | 1.2% | 2.3% |
| three FillOuts and Approve, then PayOut (5 steps) | 70 | 13,500 | 0.9% | 0.9% | 1.0% |

Mean over all other cases: cost 74-81 (P1: 50), duration 14,361-17,476 (P1: 10,500). A few end with Withdraw (18-49
cases per w).

**Why.** With the new reward a repeated activity costs only its own price: there is no step penalty and no repetition
penalty. Near w = 1 that price is tiny: an extra FillOut costs 10/700 = 0.014 at w = 1 and 0.025 at w = 0.8 (cost
plus duration term). Against a completion bonus of 100, a detour is almost free, so the sampled policy (entropy
0.1) keeps taking them. This is the same weak-price effect as the late fall on the synthetic chain. Here it costs
some efficiency but not acceptance: 100% of cases are accepted, and the most likely next action still leads to P1.

Caveats:
- These are training episodes with actions sampled from the policy. A greedy (deterministic) run of the final
  policy may take P1 more often; that was not measured.
- Sofía's reward with the A1 fix has a step penalty and a repetition penalty, so it does not show these detours,
  but at these weights it chooses the fast path P2 instead (`A1_A3_switch_results.md`).
