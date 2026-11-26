# Reproducing the Study 1 experiments (E1.1-E1.8)

How every run of the special course was made, what its run ids start with, and which script turns its logs into the
result file. Branch `special-course`; every switch is off by default, so with no switch the code is Sofía's (test a).

## Folders in this package
| Folder | Contents |
| --- | --- |
| `docs/special-course/analysis/` | The analysis scripts (`*.py`) and result files (`*.md`), copied from the working folder `SpecialCourse/analysis/` (outside the repository). The result files were written from the scripts' console output. |
| `docs/special-course/analysis/data/` | Small input and output files: the two shortened demonstration traces for chains 60/80, `E1_5_exact/` (exact optima, and the gamma 0.99 optima) and `E1_6_exact/` (exactness check, refinement variants, visited-state counts). 117 KB in all; see "Data files" below. |
| `docs/special-course/sweeps/` | The Ubuntu (WSL) sweep scripts `sweeps_*.sh`, which start the runs, and `check_*.py`, which check that every run finished with the intended switches. They were run from the home folder, so their paths are those of the original machine (`/mnt/c/Users/.../SpecialCourse/...`). Set `ROOT`/`DCR_ROOT`, `PY`, `D` and `A` at the top for another machine. |
| `docs/special-course/` | `TESTS.md` (tests a-s), `CODE_ISSUES_AND_CHANGES.md` (every switch), `METHOD_NOTES.md`, `SESSION_LOG.md`. |

Not in the repository: the run logs, about 27 GB of logs, 9 GB of TensorBoard files and 0.2 GB of models (ignored by
git; see "Where the logs are").

## Data files (`docs/special-course/analysis/data/`)
| File | What it is | Made by | Read by |
| --- | --- | --- | --- |
| `E1_4b_trace_Synthetic_chain_60_short.json`, `..._80_short.json` | the shortened demonstrations (55 and 77 events) for trace starts on chains 60/80 | E1.4b (shortened from the E1.3 traces) | `--partway-trace-file` (PS_, PT_, PA_ runs) |
| `E1_5_exact/<graph>.json` (also `_k1`, `_noroles`, chain 20 `_defDur1`) | exact optimum per w and the supported Pareto points | `node-adapter/scripts/exact_optimum.ts` | `e1_5_algorithms.py` (looks next to itself, then in `data/E1_5_exact/`); test o |
| `E1_5_exact/<graph>_gamma0p99.json` | best policy with gamma 0.99 against the gamma-1 optimum | `node-adapter/scripts/discounted_optimum.ts` | `E1_5_algorithms_results.md` (DQN check) |
| `E1_6_exact/<graph>.json`, `<graph>_<variant>.json` | exactness check of the abstract view; refinement variants pending_executed, condition_executed, full_relevant | `node-adapter/scripts/abstraction_check.ts [--variant V]` | `E1_6_abstraction_results.md` |
| `E1_6_exact/visited_Mined09.json`, `visited_Synth40.json` | distinct full and abstract states visited per run (AB_ against SV_ / PD_) | `node-adapter/scripts/visited_states.ts` | `E1_6_abstraction_results.md` |

The sweep scripts read the demonstration traces from `$A` (the working analysis folder). Point `A` to
`docs/special-course/analysis/data` to use the copies in the repository.

## Environment
- **Python:** 3.12 in `dcr-gymnasium-agent/python/.venv` (Windows) or `.venv-linux` (WSL Ubuntu 24.04); `requirements.txt`.
- **Node and the adapter:** Node 24, adapter bundle `node-adapter/dist/server.mjs` (rebuild with `npm run bundle` in
  `node-adapter/`).
- **Running:** every command below is run from `dcr-gymnasium-agent/python`, with
  `D=../../app/public/examples/diagrams`.
- **One command, many runs:** `scripts/run_local.py` starts the adapter, trains, and writes the run files, once per seed
  and weight pair.
  - **Run ids:** `<base>_<switch tags>_s<seed>_a<alpha>_b<eps>_k<k|unlim>`, dots written as `p`.
  - **Checking a command:** `--print-ids` prints the ids a command would give without running anything.
- **Defaults** (the thesis settings): 100,000 steps (100,352 taken by PPO), entropy 0.1, 300-step limit, step penalty
  -1.5, unlimited Expert budget, the 6 thesis weight pairs.
- **WSL:** add `--fast-io ~/dcr_io/<job>` and a free `--port`.
- **Baseline of the later experiments** ("new reward", from E1.4b on):
  `B="--shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix --fix-dead-end"`. Weights `--pairs "0,1;0.5,0.5;1,0"`
  are w = 0, 0.5, 1 (cost weight w, duration weight 1 - w).

## Where the logs are
All in `dcr-gymnasium-agent/python/` of the checkout that ran (with `--fast-io` they are copied there after each run):
| File | Contents |
| --- | --- |
| `scripts/logs/run_<id>.log` | adapter and trainer output, settings at the top |
| `scripts/logs/train_trace_exp_<id>_<time>.csv` | one row per step; all statistics are computed from these |
| `scripts/logs/partway_frontier_exp_<id>_<time>.csv` | frontier position over time (partway starts only) |
| `scripts/logs/lagrange_exp_<id>_<time>.csv` | multiplier after each rollout (`--lagrange` only) |
| `scripts/logs/sweep_<job>.out` | sweep output: one `[OK] <id> ... duration ...` line per finished run (wall-clock) |
| `dcr_tensorboard/exp_<id>_<time>/` | TensorBoard (policy entropy etc.) |
| `models/<algo>_exp_<id>_<time>.zip` (`.json` for tabular Q) | saved model |

Analysis scripts take that `scripts/logs` folder as their first argument. Some older ones (`expense_vs_table63.py`,
`e1_4_masked_vs_unmasked.py`, `reward_check_*.py`) have it written in a `LOG = ...` line at the top instead: edit
that line. Statistics use the episodes that end in the final 20% of training unless a result file says otherwise.

## Experiments
### E1.1 Reproduction of the thesis (her code, no switch)
- **Expense Report:**
  - Command: `python scripts/run_local.py --graph $D/Expense_Report_Diaz.xml --base ExpenseReport_Diaz --seeds 1,2,3,4`
  - Run ids: `ExpenseReport_Diaz_s*`.
  - Analysis: `analysis/expense_vs_table63.py`, result `E1_1_expense_report_results.md`.
- **Loan Application:**
  - Command: `python scripts/run_local.py --graph $D/LoanApp_junior_senior.xml --base LoanApp_roles --seeds 1,2,3,4`
  - Run ids: `LoanApp_roles_s*`.
  - Analysis: `analysis/loanapp_check.py` (also `loanapp_final_event.py`), result `E1_1_loanapp_results.md`.
- **Sweeps:** the later seeds were run by `sweeps/sweeps_26oct.sh` (and `sweeps_26oct_rerun.sh`).

### E1.2 Scaling baseline (her PPO, weights (0,0))
- **Commands:**
  - Synthetic chains, N = 20, 40, 60, 80, 100:
    `python scripts/run_local.py --graph $D/synthetic/Synthetic_chain_<N>.xml --base E1_2_Synth<N> --pairs 0,0 --seeds 1,2,3,4`
  - Mined graphs: the same with `$D/Mined_11_BPI2019.xml --base E1_2_Mined11` and
    `$D/Mined_09_LargeBankTransaction.xml --base E1_2_Mined09`.
- **Run ids:** `E1_2_*`.
- **A3-only variant:** add `--fix-false-accept`; ids `E1_2_Synth{20,40}_fixA3_*` (in `sweeps_26oct.sh`).
- **Analysis:** `analysis/e1_2_real_vs_fake.py`, result `E1_2_scaling_results.md`; the A3 runs are in
  `A1_A3_switch_results.md` (`a1_a3_analysis.py synth`).

### E1.3 State spaces (no training)
- **Command:** `npx tsx scripts/state_space_stats.ts --out <results.json> <graph.xml> ...` (from `node-adapter/`).
- **Result:** `E1_3_state_counts.md` (and `.csv`).

### E1.4 Masking (fixes A2 + A3, weights (0,0), her reward)
- **Commands:**
  - PPO: `python scripts/run_local.py --graph <graph> --base E1_4_<Graph> --pairs 0,0 --seeds 1,2,3,4 --fix-false-accept --truncation-fix`
  - Masked: the same with `--algo maskable_ppo`.
  - Graphs as in E1.2.
- **Run ids:** `E1_4_<Graph>_fixA2A3_*` (PPO) and `E1_4_<Graph>_masked_fixA2A3_*`.
- **Analysis:** `analysis/e1_4_masked_vs_unmasked.py`, result `E1_4_masking_results.md`.

### Reward fixes and the new reward (A1, A3, SHAPING_FIX; between E1.4 and E1.4b)
- **A1 and A3 runs:**
  - Sweep: `sweeps_26oct.sh`, e.g. `--fix-final-step`; ids `ExpenseReport_Diaz_fixA1_*`, `LoanApp_roles_fixA1_*`.
  - Analysis: `a1_a3_analysis.py expense|loanapp|synth` and `expense_path_returns.py`, result `A1_A3_switch_results.md`.
- **Reward check, Expense:**
  - Sweep: `sweeps_3nov.sh`. Command: `--weights-sweep --seeds 1,2,3,4 --fix-false-accept --truncation-fix`, plus
    `--shaping-fix --gamma 1.0`, or `--shaping-fix --no-progress --gamma 1.0`, or `--fix-final-step`.
  - Ids: `ExpenseReport_Diaz_fixA2A3_shapeFix_g1p0_*`, `..._shapeFixNoProg_g1p0_*`, `ExpenseReport_Diaz_fixA1A2A3_*`.
  - Analysis: `reward_check_expense.py`, result `Reward_check_expense_results.md`.
- **Reward check, Loan Application:**
  - Sweep: `sweeps_4nov_loanapp.sh`, the same switches on LoanApp; ids `LoanApp_roles_fixA2A3_shapeFix_g1p0_*`,
    `LoanApp_roles_fixA1A2A3_*`.
  - Analysis: `reward_check_loan.py`, result `Reward_check_loan_results.md`.
- **Reward check, larger graphs:**
  - Sweep: `sweeps_4nov_rw.sh` (Mined 05, chains 20/40, Mined 09); prefix `RW_`.
  - Analysis: `reward_check_larger.py synth|m05|m09`, result `Reward_check_larger_graphs_results.md`.
- **Other result files:** `Late_fall_check_results.md` (`late_fall_check.py`, existing logs only),
  `Expense_off_path_traces.md`, `Graph_costs_durations.md` (`node-adapter/scripts/graph_costs_durations.ts`).
- **Export for sharing:** `export_short_path_bias.py`.

### E1.4b Partway starts, the late fall and the step price (new reward, baseline B)
Each run below uses baseline B plus the switches shown.

| Runs | Sweep | Switches beyond B | Prefix | Analysis script | Result |
| --- | --- | --- | --- | --- | --- |
| Partway starts, chain 40 (w = 0, 0.5, 1) and 20 (w = 0.5), masked and PPO | `sweeps_5nov_ps.sh` | `--partway-starts none\|random\|trace`, `--algo maskable_ppo` or not | `PS_` | `e1_4b_partway.py`, `e1_4b_decay_check.py` | `E1_4b_partway_results.md` |
| Late fall, chain 20: entropy 0.01 / gamma 0.99 | `sweeps_fall20.sh` | `--algo maskable_ppo --ent-coef 0.01` or `--gamma 0.99` | `FT_` | `e1_4b_decay_check.py <logs> "fall test"` | `E1_4b_fall_test_results.md` |
| Default duration (step price), chain 20 | `sweeps_defdur20.sh` | `--algo maskable_ppo --default-duration 1` | `FD_` | `e1_4b_decay_check.py <logs> "duration test"` | `E1_4b_default_duration_results.md` |
| Chain 40 with the step price | `sweeps_pd40.sh` | `--default-duration 1`, masked none / masked trace / PPO trace | `PD_` | `e1_4b_decay_check.py <logs> "chain 40 rerun"`, `e1_4b_partway.py` | `E1_4b_PD_rerun_results.md` |
| Chains 60/80, first try (300,000 steps) | `sweeps_ps6080.sh` (+ `sweeps_ps6080_s80none.sh`) | `--algo maskable_ppo --default-duration 1 --partway-starts trace --partway-trace-file data/E1_4b_trace_Synthetic_chain_{60,80}_short.json --partway-step 3\|4`, or none | `PS_Synth60/80` | `e1_4b_chain6080.py` | `E1_4b_chain6080_results.md` |
| Chains 60/80, second try | `sweeps_after_al.sh` (+ `sweeps_after_al_restart.sh`) | as above with `--partway-step 1 --partway-timelimit-factor 3` | `PT_` | `e1_4b_chain6080.py <logs> "retry"` | `E1_4b_chain6080_results.md` (second section) |

Example (PT_, chain 60, seed 1):
`python scripts/run_local.py --graph $D/synthetic/Synthetic_chain_60.xml --base PT_Synth60 --pairs 0.5,0.5 --seeds 1 --steps 300000 --algo maskable_ppo $B --default-duration 1 --partway-starts trace --partway-trace-file ../../docs/special-course/analysis/data/E1_4b_trace_Synthetic_chain_60_short.json --partway-step 1 --partway-timelimit-factor 3`

### E1.5 Other algorithms (masked, baseline B)
- **Runs:**
  - Sweep: `sweeps_al.sh` (+ `sweeps_al_restart.sh`); check `check_al.py`. Prefix `AL_`.
  - Command: `--algo maskable_a2c | maskable_dqn | tabular_q` on Expense, LoanApp, Mined 05 with
    `--pairs "0,1;0.5,0.5;1,0" --seeds 1,2,3,4`, and chain 20 with `--pairs 0.5,0.5 --default-duration 1` (A2C, DQN).
  - Example: `python scripts/run_local.py --graph $D/LoanApp_junior_senior.xml --base AL_LoanApp --pairs "0,1;0.5,0.5;1,0" --seeds 1,2,3,4 --algo maskable_dqn $B`
  - Reference, not rerun: `SV_*_masked` (E1.8) and `FD_Synth20`.
- **Exact optimum:** from `node-adapter/`, run
  `npx tsx scripts/exact_optimum.ts <graph.xml> ../docs/special-course/analysis/data/E1_5_exact/<graph>.json` (chain 20: `--default-duration 1`).
- **Analysis:** `e1_5_algorithms.py <logs>` reads `E1_5_exact/` next to itself, or `data/E1_5_exact/` in the repository. Result `E1_5_algorithms_results.md`.
- **DQN check:**
  - Sweep: `sweeps_gaps.sh`, prefix `DC_`, w = 0.5. Check `check_gaps.py`.
  - Variants: (a) `--algo maskable_dqn --gamma 0.99`; (b) `--algo maskable_dqn --gamma 1.0 --dqn-final-eps 0.01`.
  - Discounted optimum: `node-adapter/scripts/discounted_optimum.ts`.
  - Analysis: run `e1_5_algorithms.py` with `DC` added to its run-name pattern.

### E1.6 State abstraction (masked PPO, baseline B)
- **Runs:**
  - Sweep: `sweeps_after_al.sh`; check `check_after_al.py`. Prefix `AB_`.
  - Command: `--algo maskable_ppo --obs-abstraction enabled_pending` on Mined 09, and on chain 40 with
    `--default-duration 1`; w = 0.5.
  - Analysis: `e1_6_abstraction.py <logs>` (against `SV_Mined09_masked` and `PD_Synth40_masked` none). Result
    `E1_6_abstraction_results.md`.
- **Exactness check** (no training): from `node-adapter/`, run
  `npx tsx scripts/abstraction_check.ts <graph.xml> <out.json> [--variant pending_executed|condition_executed|full_relevant]`.
- **Visited states:** `npx tsx scripts/visited_states.ts <graph.xml> <out.json> <train_trace csv> ...`.
  Both results are in `E1_6_abstraction_results.md` (sections "Exactness check", "State counts").
- **More runs** (`sweeps_gaps.sh`):
  - `AB_Expense/LoanApp/Mined05` at three weights.
  - `PA_Synth60/80`: the PT_ settings plus `--obs-abstraction enabled_pending`.
  - Analysis: extend `e1_6_abstraction.py` (pairs with `SV_*_masked`) and run `e1_4b_chain6080.py` with the PA_ stem.

### E1.7 Factored actions
Not run.

### E1.8 Safe-RL variants (baseline B)
- **Runs:**
  - Sweep: `sweeps_e18.sh`; check `check_e18.py`. Prefix `SV_`.
  - Graphs: Expense, LoanApp, Mined 05 at w = 0, 0.5, 1; Mined 09 at w = 0.5.
- **Variant switches:**
  - shield: none (PPO);
  - mask: `--algo maskable_ppo`;
  - penalty: `--shield-off --violation-fix`;
  - Lagrangian: `--shield-off --violation-fix --lagrange`.
- **Example:** `python scripts/run_local.py --graph $D/LoanApp_junior_senior.xml --base SV_LoanApp --pairs "0,1;0.5,0.5;1,0" --seeds 1,2,3,4 $B --shield-off --violation-fix --lagrange`
- **Analysis:** `e1_8_safe_rl.py <logs>`, result `E1_8_safe_rl_results.md`.
- **Fifth variant, fixed penalty 150:**
  - Sweep: `sweeps_gaps.sh`. Switches: `--shield-off --violation-fix --violation-price 150` (tag `vp150`).
  - Analysis: add `vp150` to the run-name pattern of `e1_8_safe_rl.py`.

## Greedy evaluation of the saved models (all experiments)
- **What:** one deterministic episode per saved model from the initial marking, at most 300 steps (PPO and
  MaskablePPO `deterministic=True`, masked DQN and tabular Q masked argmax), against the final 20% of training of
  the same run. No training; the models are not changed.
- **Command** (from `dcr-gymnasium-agent/python`, after the sweeps have finished):
  `python scripts/eval_greedy.py --out-dir ../../../analysis/eval_greedy`
  - Default prefixes `SV,AL,AB,PD,PS,PT,PA,DC`; `--prefixes`, `--match` (comma-separated parts of run ids) and
    `--limit` choose fewer models; `--check-only` only rebuilds and checks the settings, starting no adapter.
  - Each model's switches are rebuilt from its run id and checked against its run log (adapter start-up lines
    and trainer header); a model that fails a check is listed as not played.
- **Needs:** `models/` (the saved models), and `scripts/logs/` for the run logs and train trace CSVs.
- **Result:** `greedy_<prefix>.csv` (one row per model: accepted, compliant, steps, blocked attempts,
  violations, cost, duration, objective, gap to `E1_5_exact` where it has the graph and weight, the trace, and
  the final-20% training columns) and `greedy_<prefix>.md` (one line per graph, variant and weight over seeds).
- **Test:** test s (`TESTS.md`).

## Summary of Study 1
`analysis/Study1_results_overview.md` collects the main numbers of every experiment, with links to the result files.
