#!/bin/bash
# Restart of ~/sweeps_al.sh (E1.5): runs only the AL_ runs that have no [OK] line yet, same settings.
# Before each run it removes that run's leftovers (a run cut off mid-way), and it appends to the job's
# existing sweep_al_<job>.out, so ~/check_al.py sees the old and the new runs together.
# Safe to start again after another interruption. --list: only print the runs that would run.
LIST=0; [ "$1" = "--list" ] && LIST=1
source ~/.nvm/nvm.sh
cd /mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python
export PY=.venv-linux/bin/python
export D=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams
export L=scripts/logs
export MIN_FREE_GB=10 LIST

free_gb() { df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9; }
export -f free_gb

if [ $LIST = 0 ]; then
  if pgrep -f train_agent.py >/dev/null; then echo "Another training run is still going; start this when it has finished"; exit 1; fi
  free=$(free_gb)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "Only ${free} GB free on C:, free at least ${MIN_FREE_GB} GB first"; exit 1; fi
  echo "${free} GB free on C:"
fi

# job name | graph | run-id stem (without _s<seed>...) | weights (a:b,...) | switches
run_job() {
  local name graph stem weights switches s pair a b wt id out io
  IFS='|' read -r name graph stem weights switches <<< "$1"
  out=$L/sweep_al_$name.out
  io=~/dcr_io/al/$name
  for s in 1 2 3 4; do
    for pair in ${weights//,/ }; do
      a=${pair%:*}; b=${pair#*:}
      wt=$(printf 'a%s_b%s' "$(printf '%.1f' $a | tr . p)" "$(printf '%.1f' $b | tr . p)")
      id="${stem}_s${s}_${wt}_kunlim"
      if [ -f "$out" ] && grep -q "^\[OK\] $id " "$out"; then continue; fi
      if [ $LIST = 1 ]; then echo "  would run $id"; continue; fi
      if [ "$(free_gb)" -lt "$MIN_FREE_GB" ]; then echo "SKIPPED $id: only $(free_gb) GB free on C:"; continue; fi
      rm -f $L/run_$id.log $L/train_trace_exp_${id}_*.csv models/*_exp_${id}_*
      rm -rf dcr_tensorboard/exp_${id}_* $io/run_$id.log $io/dcr_tensorboard/exp_${id}_*
      $PY scripts/run_local.py --graph "$D/$graph" --base "$(echo $stem | cut -d_ -f1-2)" --pairs "$a,$b" --seeds $s --steps 100000 \
        --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix --fix-dead-end $switches \
        --port $((5081 + SLOT)) --fast-io $io >> $out 2>&1
      echo "$id finished with exit code $? at $(date +%H:%M:%S)"
    done
  done
  [ $LIST = 1 ] || rm -rf $io
}
export -f run_job

W3="0:1,0.5:0.5,1:0"
EXP=Expense_Report_Diaz.xml; LOAN=LoanApp_junior_senior.xml; M05=Mined_05_SyntheticReviewLarge.xml; S20=synthetic/Synthetic_chain_20.xml
T=fixA2A3D1_shapeFix_g1p0
[ $LIST = 0 ] && echo "Starting at $(date +%H:%M:%S), at most 3 jobs at a time; progress in $L/sweep_al_*.out"
printf '%s\n' \
  "exp_dqn|$EXP|AL_Expense_maskedDQN_$T|$W3|--algo maskable_dqn" \
  "loan_dqn|$LOAN|AL_LoanApp_maskedDQN_$T|$W3|--algo maskable_dqn" \
  "m05_dqn|$M05|AL_Mined05_maskedDQN_$T|$W3|--algo maskable_dqn" \
  "exp_tab|$EXP|AL_Expense_tabQ_$T|$W3|--algo tabular_q" \
  "loan_tab|$LOAN|AL_LoanApp_tabQ_$T|$W3|--algo tabular_q" \
  "m05_tab|$M05|AL_Mined05_tabQ_$T|$W3|--algo tabular_q" \
  "s20_a2c|$S20|AL_Synth20_maskedA2C_${T}_defDur1|0.5:0.5|--algo maskable_a2c --default-duration 1" \
  "s20_dqn|$S20|AL_Synth20_maskedDQN_${T}_defDur1|0.5:0.5|--algo maskable_dqn --default-duration 1" \
  | xargs -d '\n' -n 1 -P $([ $LIST = 1 ] && echo 1 || echo 3) --process-slot-var=SLOT bash -c 'run_job "$1"' _
[ $LIST = 0 ] && echo ALL_DONE
