#!/bin/bash
# E1.5 other algorithms, all masked, same reward and budget as E1.8: masked A2C (MaskablePPO with A2C settings),
# masked DQN, tabular Q-learning. Expense, LoanApp_junior_senior, Mined_05 at w = 0, 0.5, 1 (all three
# algorithms); Synthetic_chain_20 at w = 0.5 with --default-duration 1 (A2C and DQN; too many markings for a
# table). Seeds 1-4, 100,000 steps, baseline --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix
# --fix-dead-end. Reference MaskablePPO runs are not repeated: SV_*_masked (E1.8) and FD_Synth20 (6 Nov).
# 116 runs, ids AL_. One job per graph and algorithm (11 jobs), at most three at a time. Each job deletes its
# WSL working folder when it ends (run_local.py has copied the run log and TensorBoard files into the repo).
# --smoke: seed 1, 2,000 steps, w = 0.5 only, prefix ALSMOKE_ (11 runs); DCR_ROOT=<checkout> tests another tree.
if [ "$1" = "--smoke" ]; then
  RUN_PREFIX=ALSMOKE STEPS=2000 SEEDS=1 W3="--pairs 0.5,0.5"
else
  RUN_PREFIX=AL STEPS=100000 SEEDS=1,2,3,4 W3="--pairs 0,1;0.5,0.5;1,0"
fi
ROOT=${DCR_ROOT:-/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js}
source ~/.nvm/nvm.sh
cd "$ROOT/dcr-gymnasium-agent/python"
export STEPS SEEDS RUN_PREFIX
export PY=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python/.venv-linux/bin/python
export D=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams
export L=scripts/logs
export MIN_FREE_GB=10

free_gb() { df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9; }
export -f free_gb

if [ "$RUN_PREFIX" = AL ] && pgrep -f train_agent.py >/dev/null; then echo "Another training run is still going; start this when it has finished"; exit 1; fi
if ! grep -q -- 'maskable_dqn' scripts/run_local.py; then echo "run_local.py in $ROOT has no E1.5 algorithms"; exit 1; fi
free=$(free_gb)
if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "Only ${free} GB free on C:, free at least ${MIN_FREE_GB} GB first"; exit 1; fi
echo "${free} GB free on C:; code in $ROOT"
if ls $L/run_${RUN_PREFIX}_* >/dev/null 2>&1; then echo "Runs ${RUN_PREFIX}_ already exist in $L; not overwriting them"; exit 1; fi

# job name | graph | run-id prefix | weights | switches
run_job() {
  local name graph base weights switches free
  IFS='|' read -r name graph base weights switches <<< "$1"
  free=$(free_gb)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "SKIPPED $name: only ${free} GB free on C:"; return 1; fi
  $PY scripts/run_local.py --graph "$D/$graph" --base "$base" $weights --seeds $SEEDS --steps $STEPS \
    --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix --fix-dead-end $switches \
    --port $((5081 + SLOT)) --fast-io ~/dcr_io/${RUN_PREFIX,,}/$name > $L/sweep_${RUN_PREFIX,,}_$name.out 2>&1
  local code=$?
  rm -rf ~/dcr_io/${RUN_PREFIX,,}/$name
  echo "job $name finished with exit code $code at $(date +%H:%M:%S)"
}
export -f run_job

A2C="--algo maskable_a2c"
DQN="--algo maskable_dqn"
TAB="--algo tabular_q"
EXP=Expense_Report_Diaz.xml
LOAN=LoanApp_junior_senior.xml
M05=Mined_05_SyntheticReviewLarge.xml
S20="synthetic/Synthetic_chain_20.xml"
P=$RUN_PREFIX

echo "Starting 11 jobs at $(date +%H:%M:%S), at most 3 at a time; progress in $L/sweep_${RUN_PREFIX,,}_*.out"
printf '%s\n' \
  "exp_a2c|$EXP|${P}_Expense|$W3|$A2C" \
  "loan_a2c|$LOAN|${P}_LoanApp|$W3|$A2C" \
  "m05_a2c|$M05|${P}_Mined05|$W3|$A2C" \
  "exp_dqn|$EXP|${P}_Expense|$W3|$DQN" \
  "loan_dqn|$LOAN|${P}_LoanApp|$W3|$DQN" \
  "m05_dqn|$M05|${P}_Mined05|$W3|$DQN" \
  "exp_tab|$EXP|${P}_Expense|$W3|$TAB" \
  "loan_tab|$LOAN|${P}_LoanApp|$W3|$TAB" \
  "m05_tab|$M05|${P}_Mined05|$W3|$TAB" \
  "s20_a2c|$S20|${P}_Synth20|--pairs 0.5,0.5|$A2C --default-duration 1" \
  "s20_dqn|$S20|${P}_Synth20|--pairs 0.5,0.5|$DQN --default-duration 1" \
  | xargs -d '\n' -n 1 -P 3 --process-slot-var=SLOT bash -c 'run_job "$1"' _
echo ALL_DONE
