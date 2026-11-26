#!/bin/bash
# Rerun of the runs lost when C: filled up on 26 Oct (18:33-18:56). Same settings as sweeps_26oct.sh.
source ~/.nvm/nvm.sh
cd /mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python
PY=.venv-linux/bin/python
D=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams
L=scripts/logs
ALL="0,0;1,0;0,1;0.5,0.5;2,0.5;0.5,2"
free=$(df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9)
if [ "$free" -lt 10 ]; then echo "Only ${free} GB free on C:, free at least 10 GB first"; exit 1; fi
rm -rf ~/dcr_io/a ~/dcr_io/b ~/dcr_io/c ~/dcr_io/d   # copies of runs already verified on C:
EXP="--graph $D/Expense_Report_Diaz.xml --base ExpenseReport_Diaz"
LOAN="--graph $D/LoanApp_junior_senior.xml --base LoanApp_roles"
( $PY scripts/run_local.py $EXP --seeds 3 --pairs "1,0;0,1;0.5,0.5;2,0.5;0.5,2" --port 5021 --fast-io ~/dcr_io/a
  $PY scripts/run_local.py $EXP --seeds 4 --pairs "$ALL" --port 5021 --fast-io ~/dcr_io/a
) > $L/sweep_A1_a_expense_base_rerun.out 2>&1 &
( $PY scripts/run_local.py $EXP --seeds 2,3,4 --pairs "$ALL" --fix-final-step --port 5022 --fast-io ~/dcr_io/b
) > $L/sweep_A1_b_expense_fixA1_rerun.out 2>&1 &
( $PY scripts/run_local.py $LOAN --seeds 2 --pairs "0,1;0.5,0.5;2,0.5;0.5,2" --fix-final-step --port 5023 --fast-io ~/dcr_io/c
  $PY scripts/run_local.py $LOAN --seeds 3,4 --pairs "$ALL" --fix-final-step --port 5023 --fast-io ~/dcr_io/c
) > $L/sweep_A1_c_loanapp_fixA1_rerun.out 2>&1 &
echo "Started 3 sweeps (45 runs); progress in $L/sweep_A1_*_rerun.out"
wait
echo ALL_DONE
