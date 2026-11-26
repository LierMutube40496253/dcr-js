#!/bin/bash
# E1.8 safe-RL variants: how forbidden events are handled, everything else fixed.
#   shield  : her post-posed shield (blocked, -10, marking unchanged), PPO
#   mask    : MaskablePPO with the adapter's mask
#   penalty : shield off, violation priced like a legal step minus 10 (VIOLATION_FIX), PPO
#   lagrange: as penalty, but the price is a Lagrange multiplier (lambda_0 1, lr 3), PPO
# Graphs: Expense, LoanApp_junior_senior, Mined_05 at w = 0, 0.5, 1; Mined_09 at w = 0.5. Seeds 1-4,
# 100,000 steps, baseline --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix --fix-dead-end.
# 160 runs, ids SV_. One job per graph and variant (16 jobs), at most three at a time.
# --smoke: seed 1, 2,000 steps, w = 0.5 only, prefix SVSMOKE_ (16 runs); it may run beside another sweep
# and can test another checkout: DCR_ROOT=/mnt/c/.../dcr-js-wt-e18 ~/sweeps_e18.sh --smoke
if [ "$1" = "--smoke" ]; then
  RUN_PREFIX=SVSMOKE STEPS=2000 SEEDS=1 W3="--pairs 0.5,0.5" SMOKE=1
else
  RUN_PREFIX=SV STEPS=100000 SEEDS=1,2,3,4 W3="--pairs 0,1;0.5,0.5;1,0" SMOKE=0
fi
ROOT=${DCR_ROOT:-/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js}
source ~/.nvm/nvm.sh
cd "$ROOT/dcr-gymnasium-agent/python"
export STEPS SEEDS RUN_PREFIX
export PY=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python/.venv-linux/bin/python
export D=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams
export L=scripts/logs
export MIN_FREE_GB=20

free_gb() { df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9; }
export -f free_gb

if [ "$SMOKE" = 0 ] && pgrep -f train_agent.py >/dev/null; then echo "Another training run is still going; start this when it has finished"; exit 1; fi
if ! grep -q -- '--violation-fix' scripts/run_local.py; then echo "run_local.py in $ROOT has no --violation-fix"; exit 1; fi
free=$(free_gb)
if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "Only ${free} GB free on C:, free at least ${MIN_FREE_GB} GB first"; exit 1; fi
echo "${free} GB free on C:; code in $ROOT"
if ls $L/run_${RUN_PREFIX}_* >/dev/null 2>&1; then echo "Runs ${RUN_PREFIX}_ already exist in $L; not overwriting them"; exit 1; fi

# job name | graph | run-id prefix | weights | variant switches
run_job() {
  local name graph base weights switches free
  IFS='|' read -r name graph base weights switches <<< "$1"
  free=$(free_gb)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "SKIPPED $name: only ${free} GB free on C:"; return 1; fi
  $PY scripts/run_local.py --graph "$D/$graph" --base "$base" $weights --seeds $SEEDS --steps $STEPS \
    --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix --fix-dead-end $switches \
    --port $((5071 + SLOT)) --fast-io ~/dcr_io/${RUN_PREFIX,,}/$name > $L/sweep_${RUN_PREFIX,,}_$name.out 2>&1
  echo "job $name finished with exit code $? at $(date +%H:%M:%S)"
}
export -f run_job

SHIELD=""
MASK="--algo maskable_ppo"
PEN="--shield-off --violation-fix"
LAG="--shield-off --violation-fix --lagrange --lagrange-init 1 --lagrange-lr 3"
EXP=Expense_Report_Diaz.xml
LOAN=LoanApp_junior_senior.xml
M05=Mined_05_SyntheticReviewLarge.xml
M09=Mined_09_LargeBankTransaction.xml
P=$RUN_PREFIX

echo "Starting 16 jobs at $(date +%H:%M:%S), at most 3 at a time; progress in $L/sweep_${RUN_PREFIX,,}_*.out"
printf '%s\n' \
  "exp_shield|$EXP|${P}_Expense|$W3|$SHIELD" \
  "exp_mask|$EXP|${P}_Expense|$W3|$MASK" \
  "exp_penalty|$EXP|${P}_Expense|$W3|$PEN" \
  "exp_lagrange|$EXP|${P}_Expense|$W3|$LAG" \
  "loan_shield|$LOAN|${P}_LoanApp|$W3|$SHIELD" \
  "loan_mask|$LOAN|${P}_LoanApp|$W3|$MASK" \
  "loan_penalty|$LOAN|${P}_LoanApp|$W3|$PEN" \
  "loan_lagrange|$LOAN|${P}_LoanApp|$W3|$LAG" \
  "m05_shield|$M05|${P}_Mined05|$W3|$SHIELD" \
  "m05_mask|$M05|${P}_Mined05|$W3|$MASK" \
  "m05_penalty|$M05|${P}_Mined05|$W3|$PEN" \
  "m05_lagrange|$M05|${P}_Mined05|$W3|$LAG" \
  "m09_shield|$M09|${P}_Mined09|--pairs 0.5,0.5|$SHIELD" \
  "m09_mask|$M09|${P}_Mined09|--pairs 0.5,0.5|$MASK" \
  "m09_penalty|$M09|${P}_Mined09|--pairs 0.5,0.5|$PEN" \
  "m09_lagrange|$M09|${P}_Mined09|--pairs 0.5,0.5|$LAG" \
  | xargs -d '\n' -n 1 -P 3 --process-slot-var=SLOT bash -c 'run_job "$1"' _
echo ALL_DONE
