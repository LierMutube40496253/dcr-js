#!/bin/bash
# Four sweeps in parallel, each its own port and fast-io dir. Usage: bash sweeps_26oct.sh
source ~/.nvm/nvm.sh
cd /mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python
PY=.venv-linux/bin/python
D=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams
L=scripts/logs
( $PY scripts/run_local.py --graph $D/Expense_Report_Diaz.xml --base ExpenseReport_Diaz --seeds 2,3,4 \
    --port 5021 --fast-io ~/dcr_io/a > $L/sweep_A1_a_expense_base.out 2>&1 ) &
( $PY scripts/run_local.py --graph $D/Expense_Report_Diaz.xml --base ExpenseReport_Diaz --seeds 1,2,3,4 \
    --fix-final-step --port 5022 --fast-io ~/dcr_io/b > $L/sweep_A1_b_expense_fixA1.out 2>&1 ) &
( $PY scripts/run_local.py --graph $D/LoanApp_junior_senior.xml --base LoanApp_roles --seeds 1,2,3,4 \
    --fix-final-step --port 5023 --fast-io ~/dcr_io/c > $L/sweep_A1_c_loanapp_fixA1.out 2>&1 ) &
( for n in 20 40; do $PY scripts/run_local.py --graph $D/synthetic/Synthetic_chain_$n.xml --base E1_2_Synth$n \
    --seeds 1,2,3,4 --pairs "0,0" --fix-false-accept --port 5024 --fast-io ~/dcr_io/d; done \
    > $L/sweep_A3_d_synth20_40_fixA3.out 2>&1 ) &
wait
echo ALL_DONE
