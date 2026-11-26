#!/bin/bash
# 3 Nov: Expense Report, --weights-sweep (11 pairs), seeds 1-4, A2 + A3 on, 100,000 steps.
#   (a) SHAPING_FIX, gamma 1              -> ExpenseReport_Diaz_fixA2A3_shapeFix_g1p0_s<seed>_<pair>_kunlim
#   (b) SHAPING_FIX without progress, g 1 -> ExpenseReport_Diaz_fixA2A3_shapeFixNoProg_g1p0_...
#   (c) FIX_FINAL_STEP, gamma 0.99        -> ExpenseReport_Diaz_fixA1A2A3_...
# Three sweeps in parallel, 44 runs each.
source ~/.nvm/nvm.sh
cd /mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python
PY=.venv-linux/bin/python
D=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams
L=scripts/logs
free=$(df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9)
if [ "$free" -lt 10 ]; then echo "Only ${free} GB free on C:, free at least 10 GB first"; exit 1; fi
echo "${free} GB free on C:"
rm -rf ~/dcr_io/a ~/dcr_io/b ~/dcr_io/c ~/dcr_io/d   # copies of the 26 Oct runs, already on C:
COMMON="--graph $D/Expense_Report_Diaz.xml --base ExpenseReport_Diaz --weights-sweep --seeds 1,2,3,4 --steps 100000 --fix-false-accept --truncation-fix"
$PY scripts/run_local.py $COMMON --shaping-fix --gamma 1.0 --port 5021 --fast-io ~/dcr_io/sh_a \
  > $L/sweep_3nov_a_shapeFix_g1.out 2>&1 &
$PY scripts/run_local.py $COMMON --shaping-fix --no-progress --gamma 1.0 --port 5022 --fast-io ~/dcr_io/sh_b \
  > $L/sweep_3nov_b_shapeFixNoProg_g1.out 2>&1 &
$PY scripts/run_local.py $COMMON --fix-final-step --port 5023 --fast-io ~/dcr_io/sh_c \
  > $L/sweep_3nov_c_fixA1.out 2>&1 &
echo "Started 3 sweeps (132 runs); progress in $L/sweep_3nov_*.out"
wait
echo ALL_DONE
