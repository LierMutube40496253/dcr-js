#!/bin/bash
# E1.4b follow-up: Synthetic_chain_60 and _80, none vs trace (shortened traces), masked, w = 0.5,
# baseline --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix --fix-dead-end,
# plus --default-duration 1 (6 Nov: a price of 0.5 per step at w = 0.5 removes the late fall on chain 20).
# Trace lengths 55 and 77; --partway-step 3 and 4 give 18 and 19 stages. 300,000 steps per run.
# Trace: seeds 1-4; none (small control): seeds 1-2. 12 runs, ids PS_Synth60_ / PS_Synth80_.
# One job per version, at most three at a time; the trace jobs start first.
# --smoke: seed 1, 2,000 steps, prefix PSSMOKE_.
if [ "$1" = "--smoke" ]; then
  RUN_PREFIX=PSSMOKE STEPS=2000 SEEDS_TRACE=1 SEEDS_NONE=1
else
  RUN_PREFIX=PS STEPS=300000 SEEDS_TRACE=1,2,3,4 SEEDS_NONE=1,2
fi
source ~/.nvm/nvm.sh
cd /mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python
export STEPS
export PY=.venv-linux/bin/python
export D=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams/synthetic
export A=/mnt/c/Users/lierm/Desktop/SpecialCourse/analysis
export L=scripts/logs
export MIN_FREE_GB=20

free_gb() { df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9; }
export -f free_gb

if pgrep -f train_agent.py >/dev/null; then echo "Another training run is still going; start this when it has finished"; exit 1; fi
if ! grep -q -- '--partway-step' scripts/run_local.py; then echo "run_local.py has no --partway-step yet; the change has to be applied first"; exit 1; fi
if ! grep -q -- '--default-duration' scripts/run_local.py; then echo "run_local.py has no --default-duration"; exit 1; fi
for n in 60 80; do [ -f "$A/E1_4b_trace_Synthetic_chain_${n}_short.json" ] || { echo "Missing short trace for chain $n"; exit 1; }; done
free=$(free_gb)
if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "Only ${free} GB free on C:, free at least ${MIN_FREE_GB} GB first"; exit 1; fi
echo "${free} GB free on C:"
if ls $L/run_${RUN_PREFIX}_Synth60_* $L/run_${RUN_PREFIX}_Synth80_* >/dev/null 2>&1; then echo "Runs ${RUN_PREFIX}_Synth60/80 already exist in $L; not overwriting them"; exit 1; fi

# job name | graph | run-id prefix | seeds | version switches
run_job() {
  local name graph base seeds switches free
  IFS='|' read -r name graph base seeds switches <<< "$1"
  free=$(free_gb)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "SKIPPED $name: only ${free} GB free on C:"; return 1; fi
  $PY scripts/run_local.py --graph "$D/$graph" --base "$base" --pairs 0.5,0.5 --seeds $seeds --steps $STEPS \
    --algo maskable_ppo --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix --fix-dead-end \
    --default-duration 1 $switches \
    --port $((5021 + SLOT)) --fast-io ~/dcr_io/ps6080/$name > $L/sweep_ps6080_$name.out 2>&1
  echo "job $name finished with exit code $? at $(date +%H:%M:%S)"
}
export -f run_job

echo "Starting 4 jobs at $(date +%H:%M:%S), at most 3 at a time; progress in $L/sweep_ps6080_*.out"
printf '%s\n' \
  "s60_trace|Synthetic_chain_60.xml|${RUN_PREFIX}_Synth60|$SEEDS_TRACE|--partway-starts trace --partway-trace-file $A/E1_4b_trace_Synthetic_chain_60_short.json --partway-step 3" \
  "s80_trace|Synthetic_chain_80.xml|${RUN_PREFIX}_Synth80|$SEEDS_TRACE|--partway-starts trace --partway-trace-file $A/E1_4b_trace_Synthetic_chain_80_short.json --partway-step 4" \
  "s60_none|Synthetic_chain_60.xml|${RUN_PREFIX}_Synth60|$SEEDS_NONE|--partway-starts none" \
  "s80_none|Synthetic_chain_80.xml|${RUN_PREFIX}_Synth80|$SEEDS_NONE|--partway-starts none" \
  | xargs -d '\n' -n 1 -P 3 --process-slot-var=SLOT bash -c 'run_job "$1"' _
echo ALL_DONE
