# E1.1 Loan Application reproduction, 22 Oct 2026

Setup: special-course branch (a4e9243), WSL Ubuntu 24.04, run_local.py, LoanApp_junior_senior.xml,
unlimited Expert, seeds 1-4, 6 weight pairs, 100,352 steps each, thesis settings. 24/24 runs OK,
2 h 48 min. Window = accepting episodes ending in the final 20% of training; (0,0) excluded from
the front. Two independent checks: Claude Code with her seed_metrics.py helpers, and
analysis/loanapp_check.py.

| Metric | Thesis | Ours |
| --- | --- | --- |
| Pareto points per seed | 26.25 +/- 0.5 | 26.0 +/- 0.8 (Claude Code: 27, 25, 26, 26; my check: 26, 25, 26, 26) |
| Min-cost point | (1092, 1632) | (1092, 1632) in all 4 seeds |
| Min-duration point | (3120, 408) | (3120, 408) in all 4 seeds |
| Balanced point | (2044.9, 1036.5) | same, all 4 seeds |
| Acceptance, final 20% | 100% | 100% in all 24 runs |
| Illegal ratio, all configs | 1.13 +/- 0.34% (table) / 1.67 +/- 0.89% (text) | 1.23 +/- 0.33% |
| Mean cost at (1,0) | 1503.1 +/- 65.0 | 1436.6 +/- 26.6 |
| Mean duration at (0,1) | 657.3 +/- 48.1 | 641.0 +/- 16.3 |

Role patterns (Expert share, cost-focused -> duration-focused, 4 seeds):
- AML check: 1.6-4.9% -> 94.6-98.3%. Appraise property: 1.2-3.8% -> 92.4-98.2%.
  High sensitivity, as in thesis 6.2.3.
- Assess loan risk: 48.6-51.8% -> 48.4-49.7%. Role-indifferent, as in the thesis.

New finding: Assess loan risk ends 78,107 of the 78,188 accepting episodes in the window
(99.9%). Because the accepting step gets a flat +100 (issue A1), the agent never sees the
cost or duration of its role choice for that event, so it picks Junior or Expert at random
(about 50/50). The thesis (9.3.1) attributes the 50% to its cost-duration profile being close
to an indifference threshold; the logs point to A1 instead.

Also noted:
- A3 false acceptances (accepting after 100 legal steps with events pending): 17 over all 24
  runs, 6 of them in the final-20% window (out of 78,188). Negligible for the results.
- Converged traces stop after Assess loan risk (Check form, Appraise, Credit history, AML,
  Assess risk); Approve/Reject/offer events almost never occur. The graph lets a case finish
  without a decision, so "no decision" is the cheapest and fastest valid ending. Worth asking
  Hugo whether that is intended.
