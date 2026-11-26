#!/bin/bash
# Test of a default duration on the late fall: Synthetic_chain_20, masked, no partway starts, w = 0.5, seeds 1-4,
# 100,000 steps, gamma 1, entropy 0.1, baseline flags, --default-duration 1. 4 runs, ids FD_Synth20_.
# Control, not rerun: PS_Synth20_masked_fixA2A3D1_shapeFix_g1p0_s{1-4}_a0p5_b0p5_kunlim.
# --smoke: seed 1, 6,000 steps, prefix FDSMOKE_, plus the control settings to compare with the PS_ run.
source ~/.nvm/nvm.sh
cd /mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python
export PY=.venv-linux/bin/python
export G=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams/synthetic/Synthetic_chain_20.xml
export L=scripts/logs
export MIN_FREE_GB=20

if [ "$1" = "--smoke" ]; then
  export PREFIX=FDSMOKE STEPS=6000 SEEDS=1
  JOBS="defdur|Synth20|--default-duration 1
ctrl|Synth20_ctrl|"
else
  export PREFIX=FD STEPS=100000 SEEDS=1,2,3,4
  JOBS="defdur|Synth20|--default-duration 1"
fi

free_gb() { df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9; }
export -f free_gb

if pgrep -f train_agent.py >/dev/null; then echo "Another training run is still going; start this when it has finished"; exit 1; fi
if ! grep -q -- '--default-duration' scripts/run_local.py; then echo "run_local.py has no --default-duration"; exit 1; fi
free=$(free_gb)
if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "Only ${free} GB free on C:, free at least ${MIN_FREE_GB} GB first"; exit 1; fi
echo "${free} GB free on C:"
if ls $L/run_${PREFIX}_Synth20_* >/dev/null 2>&1; then echo "Runs ${PREFIX}_Synth20 already exist in $L; not overwriting them"; exit 1; fi

# job name | base | extra switches
run_job() {
  local name base extra
  IFS='|' read -r name base extra <<< "$1"
  $PY scripts/run_local.py --graph "$G" --base "${PREFIX}_$base" --pairs 0.5,0.5 --seeds $SEEDS --steps $STEPS \
    --algo maskable_ppo --shaping-fix --gamma 1.0 --ent-coef 0.1 --fix-false-accept --truncation-fix --fix-dead-end \
    --partway-starts none $extra \
    --port $((5051 + SLOT)) --fast-io ~/dcr_io/${PREFIX,,}/$name > $L/sweep_${PREFIX,,}_$name.out 2>&1
  echo "job $name finished with exit code $? at $(date +%H:%M:%S)"
}
export -f run_job

echo "Starting at $(date +%H:%M:%S); progress in $L/sweep_${PREFIX,,}_*.out"
printf '%s\n' "$JOBS" | xargs -d '\n' -n 1 -P 2 --process-slot-var=SLOT bash -c 'run_job "$1"' _
echo ALL_DONE
