#!/bin/bash
# Test of the late fall in acceptance: Synthetic_chain_20, masked, no partway starts, w = 0.5, seeds 1-4,
# 100,000 steps, baseline --shaping-fix --fix-false-accept --truncation-fix --fix-dead-end.
# Two versions: entropy 0.01 (gamma 1) and gamma 0.99 (entropy 0.1). 8 runs, ids FT_Synth20_.
# Control, not rerun: PS_Synth20_masked_fixA2A3D1_shapeFix_g1p0_s{1-4}_a0p5_b0p5_kunlim (entropy 0.1, gamma 1).
# run_local.py gives no gamma tag at 0.99, so both versions carry their setting in the base name.
# --smoke: seed 1, 6,000 steps, prefix FTSMOKE_, plus the control settings to compare with the PS_ run.
source ~/.nvm/nvm.sh
cd /mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python
export PY=.venv-linux/bin/python
export G=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams/synthetic/Synthetic_chain_20.xml
export L=scripts/logs
export MIN_FREE_GB=20

if [ "$1" = "--smoke" ]; then
  export PREFIX=FTSMOKE STEPS=6000 SEEDS=1
  JOBS="ent001|ent0p01|0.01|1.0
gam099|gam0p99|0.1|0.99
ctrl|ctrl|0.1|1.0"
else
  export PREFIX=FT STEPS=100000 SEEDS=1,2,3,4
  JOBS="ent001|ent0p01|0.01|1.0
gam099|gam0p99|0.1|0.99"
fi

free_gb() { df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9; }
export -f free_gb

if pgrep -f train_agent.py >/dev/null; then echo "Another training run is still going; start this when it has finished"; exit 1; fi
free=$(free_gb)
if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "Only ${free} GB free on C:, free at least ${MIN_FREE_GB} GB first"; exit 1; fi
echo "${free} GB free on C:"
if ls $L/run_${PREFIX}_Synth20_* >/dev/null 2>&1; then echo "Runs ${PREFIX}_Synth20 already exist in $L; not overwriting them"; exit 1; fi

# job name | setting in the run id | entropy coefficient | gamma
run_job() {
  local name tag ent gamma free
  IFS='|' read -r name tag ent gamma <<< "$1"
  free=$(free_gb)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "SKIPPED $name: only ${free} GB free on C:"; return 1; fi
  $PY scripts/run_local.py --graph "$G" --base "${PREFIX}_Synth20_$tag" --pairs 0.5,0.5 --seeds $SEEDS --steps $STEPS \
    --algo maskable_ppo --shaping-fix --fix-false-accept --truncation-fix --fix-dead-end --partway-starts none \
    --ent-coef "$ent" --gamma "$gamma" \
    --port $((5041 + SLOT)) --fast-io ~/dcr_io/${PREFIX,,}/$name > $L/sweep_${PREFIX,,}_$name.out 2>&1
  echo "job $name finished with exit code $? at $(date +%H:%M:%S)"
}
export -f run_job

echo "Starting at $(date +%H:%M:%S); progress in $L/sweep_${PREFIX,,}_*.out"
printf '%s\n' "$JOBS" | xargs -d '\n' -n 1 -P 3 --process-slot-var=SLOT bash -c 'run_job "$1"' _
echo ALL_DONE
