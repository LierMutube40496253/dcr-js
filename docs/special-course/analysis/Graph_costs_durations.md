# Costs and durations per graph (6 Nov 2026)

Read through the engine's own parser (`xmlToDCR`, the one the adapter uses), so "has a value" means what
training sees. Script: `node-adapter/scripts/graph_costs_durations.ts`.

**Where the graphs are:** the graphs we train on are in `app/public/examples/diagrams/`, not `test_models/`.
`test_models/Mined DCR Models/` holds the original mined files, listed separately below.

**Result in short:** every graph is all or nothing. Either all its events have both a cost and a duration,
or none has either. No graph has an event with only a cost or only a duration. Only two graphs state a 0:
Loan_Application_Diaz and Synthetic_review_roles. So `--default-duration` only changes the graphs with no
values at all, which among those we train on means the synthetic chains.

## Graphs we use
| Graph | File | Events | Both | Cost only | Duration only | Neither | Cost range | Duration range | Stated 0 | Where the values come from |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Expense | Expense_Report_Diaz.xml | 5 | 5 | 0 | 0 | 0 | 10-700 | 1,200-7,200 | none | Diaz et al. (thesis Ch. 5) |
| Loan | Loan_Application_Diaz.xml | 7 | 7 | 0 | 0 | 0 | 0-250 | 0-480 | "request loan": cost 0 and duration 0 | Not traced; named after Diaz et al. |
| LoanApp | LoanApp_junior_senior.xml | 12 | 12 | 0 | 0 | 0 | 1-767 | 14-478 | none | Durations: log means. Costs: by hand (thesis Ch. 5). Roles: Junior cost x0.7, duration x2; Expert cost x2, duration x0.5 |
| Mined 01 | Mined_01_ArtificialNoNoise.xml | 8 | 8 | 0 | 0 | 0 | 8-88 | 21-115 | none | Seeded random |
| Mined 03 | Mined_03_BPI2020RFP.xml | 19 | 19 | 0 | 0 | 0 | 8-98 | 8-115 | none | Seeded random |
| Mined 04 | Mined_04_BPI2013Incidents.xml | 4 | 4 | 0 | 0 | 0 | 8-84 | 21-115 | none | Seeded random |
| Mined 05 | Mined_05_SyntheticReviewLarge.xml | 14 | 14 | 0 | 0 | 0 | 8-88 | 8-115 | none | Seeded random |
| Mined 09 | Mined_09_LargeBankTransaction.xml | 113 | 113 | 0 | 0 | 0 | 6-100 | 5-120 | none | Seeded random |
| Mined 11 | Mined_11_BPI2019.xml | 42 | 42 | 0 | 0 | 0 | 6-98 | 8-118 | none | Seeded random |
| Mined 02, 06, 07, 08, 10 | not in the repo | - | - | - | - | - | - | - | - | Not selected for the thesis |
| Chain 20 | synthetic/Synthetic_chain_20.xml | 20 | 0 | 0 | 0 | 20 | none | none | none | Generated, no values |
| Chain 40 | synthetic/Synthetic_chain_40.xml | 40 | 0 | 0 | 0 | 40 | none | none | none | Generated, no values |
| Chain 60 | synthetic/Synthetic_chain_60.xml | 60 | 0 | 0 | 0 | 60 | none | none | none | Generated, no values |
| Chain 80 | synthetic/Synthetic_chain_80.xml | 80 | 0 | 0 | 0 | 80 | none | none | none | Generated, no values |
| Chain 100 | synthetic/Synthetic_chain_100.xml | 100 | 0 | 0 | 0 | 100 | none | none | none | Generated, no values |

"Seeded random": uniform, cost in [5, 100], duration in [5, 120], seed 1 (thesis Ch. 8;
`thesis_text/coordination_notes/CONTEXT_safe_rl_external_validation.md`). **So the Mined durations are not
real data**, even though the graphs were mined from real logs. The observed ranges fit those bounds.

## Other graphs in the diagrams folder
| File | Events | Both | Neither | Cost range | Duration range | Stated 0 |
| --- | --- | --- | --- | --- | --- | --- |
| Mined_05_SyntheticReviewLarge_inverse.xml | 14 | 14 | 0 | 9-97 | 9-115 | none |
| Mined_05_SyntheticReviewLarge_linear.xml | 14 | 14 | 0 | 8-96 | 9-115 | none |
| Mined_05_SyntheticReviewLarge_policyrandom.xml | 14 | 14 | 0 | 8-98 | 9-115 | none |
| Synthetic_review_roles.xml | 14 | 14 | 0 | 0-80 | 5-90 | Cost 0: get review 2, get review 3, get review X, accept, reject |
| Synthetic_event_logs_review_example_large.xml | 14 | 0 | 14 | none | none | none |
| Sepsis Cases - Event Log.xml | 16 | 0 | 16 | none | none | none |
| BPI Challenge 2017 - Offer log.xml | 8 | 0 | 8 | none | none | none |

The three Mined_05 variants are from the thesis's comparison of cost assignment policies.

## Original mined files, test_models/Mined DCR Models
These are in another format (`dcr:definitions`, `dcr:event`). The engine's parser reads 0 events from them, so
the adapter cannot load them directly. Counts below are from the raw XML. None mentions a cost or a duration.

| File | Events | Same size as |
| --- | --- | --- |
| log-0-percent-noise.xml | 8 | Mined 01 |
| RequestForPayment.xml | 19 | Mined 03 |
| BPI_Challenge_2013_incidents.xml | 4 | Mined 04 |
| review_example_large.xml | 14 | Mined 05 |
| Large Bank Transaction Process.xml | 113 | Mined 09 |
| BPI_Challenge_2012.xml | 24 | no Mined_ file |
| Hospital Billing - Event Log.xml | 18 | no Mined_ file |
| BPI Challenge 2017 - Offer log.xml | 8 | no Mined_ file (a copy is in the diagrams folder) |
| Sepsis - Event Log.xml | 16 | no Mined_ file (a copy is in the diagrams folder) |

The match to Mined numbers is by name and event count; I did not compare relations. BPI 2019 (Mined 11) has
no file here. The other files in `test_models/` (00-08) are small examples and are not included.

## Event logs behind the Mined graphs (report only, nothing downloaded)
**In the repo: no.** No `.xes`, `.xes.gz`, `.mxml` or log CSV exists in the working tree, in the git history or
elsewhere in the SpecialCourse folder. `.gitignore` lists two temporary `Event Log (n).xes` names, but those
files are not there.

**Referenced: yes, one place.** Thesis Ch. 8 (footnote) points to the benchmark repository of the thesis the
graphs come from (Kölbel and Blomsterberg, Tobias, s205358):
`https://github.com/s205358/dcr-js/tree/s205358/bench`. It says the models are under `datasets/models` and that
the repository has a script to download the raw logs. I did not open this link. Sofía's notes say her
supervisor shared 11 graphs. Log names, from `minizinc_ground_truth/run_tobias_sweep.py`:

| Graph | Source named in the repo |
| --- | --- |
| 01 | Data-Driven Process Discover - Artificial Event Log - 0 Noise |
| 03 | BPI Challenge 2020 - Request For Payment |
| 04 | BPI Challenge 2013 - Incidents |
| 05 | Synthetic Event Logs - Review Example Large |
| 09 | Large Bank Transaction Process - All Without Noise |
| 11 | BPI Challenge 2019 |

**Timestamps: cannot be confirmed from the repo**, since no Mined log is here and the XML files carry none.
- The only log with evidence in the repo is LoanApp's, not a Mined one: `scripts/generate_generalisation_xmls.py`
  reads `start_timestamp` and `end_timestamp` from `LoanApp_junior_senior.csv`, and the file itself is not here.
- From my general knowledge, not checked here: XES logs normally carry a `time:timestamp` per event, but the BPI
  logs often record only one per event. That gives the time between events, which includes waiting, not how long
  an activity took. To check once the logs are available: whether each has both start and end times.

## What this means for `--default-duration`
- It fills only missing durations. A stated 0 stays 0, so "request loan" is unchanged.
- It changes the chains only, among the graphs we train on. Test k confirms this.
- **On a chain, X does not change the reward.** Durations are divided by the largest in the graph, so every
  event scores X / X = 1. X = 1 and X = 7 gave identical rewards in test k; only the reported case duration differs.
- **So on a chain it acts as a step penalty of (1 - w):** 0.5 per step at w = 0.5, 1 at w = 0, and **nothing at
  w = 1**, where the duration weight is 0. The late fall would not be expected to change at w = 1.
- With some durations stated and others not, X does matter, since it is then measured against the stated values.
  No graph we use is in that position today.
