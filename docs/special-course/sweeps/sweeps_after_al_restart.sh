#!/bin/bash
# Restart of the chain 60/80 part of ~/sweeps_after_al.sh (cut off on 14 Nov): runs only the PT_ runs without an
# [OK] line, from the main checkout (E1.6 and the retry settings are merged into special-course). Same settings:
# masked PPO, w = 0.5, --default-duration 1, trace starts with the shortened demonstrations, --partway-step 1,
# --partway-timelimit-factor 3, 300,000 steps. Clears a run's leftovers before starting it and appends to the
# job's sweep_after_al_<job>.out, so ~/check_after_al.py sees all 12 runs. Safe to start again. --list: only print.
LIST=0; [ "$1" = "--list" ] && LIST=1
source ~/.nvm/nvm.sh
cd /mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python
export PY=.venv-linux/bin/python
export D=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams/synthetic
export A=/mnt/c/Users/lierm/Desktop/SpecialCourse/analysis
export L=scripts/logs LIST MIN_FREE_GB=10
free_gb() { df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9; }
export -f free_gb

if [ $LIST = 0 ]; then
  if pgrep -f 'src/agents/train_agent' >/dev/null; then echo "Another training run is still going; start this when it has finished"; exit 1; fi
  if ! grep -q -- '--obs-abstraction' scripts/run_local.py; then echo "run_local.py has no E1.6 switch; merge first"; exit 1; fi
  free=$(free_gb)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "Only ${free} GB free on C:"; exit 1; fi
  echo "${free} GB free on C:; starting at $(date +%H:%M:%S)"
fi

# job name | chain | seed
run_job() {
  local name n s id out io
  IFS='|' read -r name n s <<< "$1"
  id="PT_Synth${n}_masked_fixA2A3D1_shapeFix_g1p0_defDur1_psTraceTL3_s${s}_a0p5_b0p5_kunlim"
  out=$L/sweep_after_al_$name.out
  io=~/dcr_io/after_al/$name
  if [ -f "$out" ] && grep -q "^\[OK\] $id " "$out"; then return 0; fi
  if [ $LIST = 1 ]; then echo "  would run $id"; return 0; fi
  rm -f $L/run_$id.log $L/train_trace_exp_${id}_*.csv $L/partway_frontier_exp_${id}_*.csv models/*_exp_${id}_*
  rm -rf dcr_tensorboard/exp_${id}_* $io
  $PY scripts/run_local.py --graph "$D/Synthetic_chain_$n.xml" --base PT_Synth$n --pairs 0.5,0.5 --seeds $s --steps 300000 \
    --algo maskable_ppo --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix --fix-dead-end --default-duration 1 \
    --partway-starts trace --partway-trace-file $A/E1_4b_trace_Synthetic_chain_${n}_short.json --partway-step 1 \
    --partway-timelimit-factor 3 --port $((5101 + SLOT)) --fast-io $io >> $out 2>&1
  local code=$?
  rm -rf $io
  echo "job $name finished with exit code $code at $(date +%H:%M:%S)"
}
export -f run_job

printf '%s\n' "pt_c60_s1|60|1" "pt_c60_s2|60|2" "pt_c80_s1|80|1" "pt_c80_s2|80|2" \
  | xargs -d '\n' -n 1 -P 3 --process-slot-var=SLOT bash -c 'run_job "$1"' _
[ $LIST = 0 ] && echo ALL_DONE
