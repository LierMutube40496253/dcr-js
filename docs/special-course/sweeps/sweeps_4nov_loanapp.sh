#!/bin/bash
# 4 Nov: LoanApp_junior_senior, --weights-sweep (11 pairs), seeds 1-4, A2 + A3 on, 100,000 steps.
#   (a) SHAPING_FIX, gamma 1       -> LoanApp_roles_fixA2A3_shapeFix_g1p0_s<seed>_<pair>_kunlim
#   (b) FIX_FINAL_STEP, gamma 0.99 -> LoanApp_roles_fixA1A2A3_s<seed>_<pair>_kunlim
# Two sweeps in parallel, 44 runs each, so two runs at a time.
source ~/.nvm/nvm.sh
cd /mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python
PY=.venv-linux/bin/python
D=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams
L=scripts/logs
free=$(df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9)
if [ "$free" -lt 20 ]; then echo "Only ${free} GB free on C:, free at least 20 GB first"; exit 1; fi
echo "${free} GB free on C:"
COMMON="--graph $D/LoanApp_junior_senior.xml --base LoanApp_roles --weights-sweep --seeds 1,2,3,4 --steps 100000 --fix-false-accept --truncation-fix"
$PY scripts/run_local.py $COMMON --shaping-fix --gamma 1.0 --port 5021 --fast-io ~/dcr_io/loan_a \
  > $L/sweep_4nov_a_loanapp_shapeFix_g1.out 2>&1 &
$PY scripts/run_local.py $COMMON --fix-final-step --port 5022 --fast-io ~/dcr_io/loan_b \
  > $L/sweep_4nov_b_loanapp_fixA1.out 2>&1 &
echo "Started 2 sweeps (88 runs); progress in $L/sweep_4nov_*.out"
wait
echo ALL_DONE
