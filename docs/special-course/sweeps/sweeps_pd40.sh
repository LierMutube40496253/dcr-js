#!/bin/bash
# E1.4b rerun with a step price: Synthetic_chain_40, w = 0.5, seeds 1-4, 100,000 steps, baseline
# --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix --fix-dead-end, plus --default-duration 1.
# Three versions: masked none, masked trace, unmasked (PPO) trace; demonstration = the E1.3 shortest trace
# (5 events), as in the PS_ runs. 12 runs, ids PD_Synth40_. One job per version, all three at once.
# --smoke: seed 1, 2,000 steps, prefix PDSMOKE_.
if [ "$1" = "--smoke" ]; then
  RUN_PREFIX=PDSMOKE STEPS=2000 SEEDS=1
else
  RUN_PREFIX=PD STEPS=100000 SEEDS=1,2,3,4
fi
source ~/.nvm/nvm.sh
cd /mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python
export STEPS SEEDS RUN_PREFIX
export PY=.venv-linux/bin/python
export G=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams/synthetic/Synthetic_chain_40.xml
export L=scripts/logs
export MIN_FREE_GB=20

free_gb() { df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9; }
export -f free_gb

if pgrep -f train_agent.py >/dev/null; then echo "Another training run is still going; start this when it has finished"; exit 1; fi
if ! grep -q -- '--default-duration' scripts/run_local.py; then echo "run_local.py has no --default-duration"; exit 1; fi
free=$(free_gb)
if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "Only ${free} GB free on C:, free at least ${MIN_FREE_GB} GB first"; exit 1; fi
echo "${free} GB free on C:"
if ls $L/run_${RUN_PREFIX}_Synth40_* >/dev/null 2>&1; then echo "Runs ${RUN_PREFIX}_Synth40 already exist in $L; not overwriting them"; exit 1; fi

# job name | version switches
run_job() {
  local name switches free
  IFS='|' read -r name switches <<< "$1"
  free=$(free_gb)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "SKIPPED $name: only ${free} GB free on C:"; return 1; fi
  $PY scripts/run_local.py --graph "$G" --base "${RUN_PREFIX}_Synth40" --pairs 0.5,0.5 --seeds $SEEDS --steps $STEPS \
    --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix --fix-dead-end --default-duration 1 $switches \
    --port $((5061 + SLOT)) --fast-io ~/dcr_io/pd40/$name > $L/sweep_pd40_$name.out 2>&1
  echo "job $name finished with exit code $? at $(date +%H:%M:%S)"
}
export -f run_job

echo "Starting 3 jobs ($( [ "$SEEDS" = 1 ] && echo 3 || echo 12 ) runs) at $(date +%H:%M:%S); progress in $L/sweep_pd40_*.out"
printf '%s\n' \
  "none_mask|--algo maskable_ppo --partway-starts none" \
  "trace_mask|--algo maskable_ppo --partway-starts trace" \
  "trace_ppo|--partway-starts trace" \
  | xargs -d '\n' -n 1 -P 3 --process-slot-var=SLOT bash -c 'run_job "$1"' _
echo ALL_DONE
