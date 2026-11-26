# E1.3 State-space statistics (no training)

Engine: Sofía's `executionEngine.ts` (`isEnabledS`, `executeS`, `isAcceptingS`), enabled-event rule as in `RLDCREnvironment.getValidActions`. Script: `node-adapter/scripts/state_space_stats.ts`. BFS cap: 2,000,000 markings or 10 min; when capped, the enabled statistics cover only the markings explored (the shallow part of the space). L_min = shortest accepting trace with at least one step (✓ = equal to the thesis, Ch. 8). Walks: 10,000 per graph, uniform over enabled events, stop at acceptance or 300 steps (seed 1). With unlimited Expert, role never affects legality, so P(random action legal) equals the mean enabled share along the walks. Synthetic_chain_* graphs are **our reconstruction** of thesis §8.3.2 (her generator, seed 1, noise 2.0; our own XML exporter, no costs), not her exact files.

| Graph | Events | Roles | Actions | Reachable markings | Enabled mean / median / max | Enabled share | L_min | Walk enabled share = P(random action legal) | Walks accepting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Expense_Report_Diaz | 5 | 0 | 5 | 17 | 1.71 / 0 / 5 | 0.341 | 2 | 0.718 | 100.00 % |
| Loan_Application_Diaz | 7 | 0 | 7 | 58 | 3.91 / 4 / 6 | 0.559 | 3 | 0.525 | 100.00 % |
| LoanApp_junior_senior | 12 | 2 | 24 | 358 | 3.60 / 4 / 6 | 0.300 | 5 | 0.364 | 100.00 % |
| Mined_01_ArtificialNoNoise | 8 | 0 | 8 | 136 | 3.97 / 4 / 7 | 0.496 | 1 ✓ | 0.875 | 100.00 % |
| Mined_03_BPI2020RFP | 19 | 0 | 19 | 109,987 | 3.43 / 3 / 15 | 0.180 | 1 ✓ | 0.105 | 100.00 % |
| Mined_04_BPI2013Incidents | 4 | 0 | 4 | 16 | 2.88 / 3 / 4 | 0.719 | 1 ✓ | 0.750 | 100.00 % |
| Mined_05_SyntheticReviewLarge | 14 | 0 | 14 | 324 | 2.74 / 3 / 7 | 0.196 | 6 ✓ | 0.212 | 100.00 % |
| Mined_09_LargeBankTransaction | 113 | 0 | 113 | >= 2,000,000 (capped) | 3.50 / 3 / 8 | 0.031 | 51 ✓ | 0.026 | 100.00 % |
| Mined_11_BPI2019 | 42 | 0 | 42 | >= 2,000,000 (capped) | 14.05 / 14 / 27 | 0.335 | 1 ✓ | 0.265 | 100.00 % |
| Synthetic_chain_20 | 20 | 0 | 20 | >= 2,000,000 (capped) | 13.76 / 14 / 17 | 0.688 | 5 | 0.672 | 8.84 % |
| Synthetic_chain_40 | 40 | 0 | 40 | >= 2,000,000 (capped) | 17.17 / 17 / 24 | 0.429 | 5 | 0.511 | 0.17 % |
| Synthetic_chain_60 | 60 | 0 | 60 | >= 2,000,000 (capped) | 19.91 / 20 / 29 | 0.332 | not found (BFS depth 21) | 0.424 | 0.00 % |
| Synthetic_chain_80 | 80 | 0 | 80 | >= 2,000,000 (capped) | 20.49 / 21 / 31 | 0.256 | not found (BFS depth 18) | 0.393 | 0.00 % |
| Synthetic_chain_100 | 100 | 0 | 100 | >= 2,000,000 (capped) | 21.52 / 22 / 30 | 0.215 | not found (BFS depth 20) | 0.258 | 0.00 % |

Full columns (accepting and dead-end markings, BFS depth, L_min traces, walk lengths, run times) are in `E1_3_state_counts.csv`; the Expense Report marking list is in `E1_3_expense_markings.txt`.
