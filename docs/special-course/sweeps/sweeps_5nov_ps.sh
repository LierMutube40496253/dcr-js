#!/bin/bash
# 5 Nov: E1.4b partway starts. Seeds 1-4, 100,000 steps, baseline --shaping-fix --gamma 1.0
# --fix-false-accept --truncation-fix, plus --fix-dead-end (D1). Run ids start with PS_.
#   Synthetic_chain_40: none / random / trace x masked / unmasked x w in {0, 0.5, 1}: 72 runs
#   Synthetic_chain_20: none / trace, masked, w = 0.5: 8 runs
# With --w05-only, chain 40 runs w = 0.5 only (24 runs). The synthetic chains have no costs or
# durations, so w does not change the reward.
# One job per version, each running its runs one after another; at most three jobs at a time.
source ~/.nvm/nvm.sh
cd /mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python
export PY=.venv-linux/bin/python
export D=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams/synthetic
export L=scripts/logs
export MIN_FREE_GB=20

W40="--pairs 0,1;0.5,0.5;1,0"
if [ "$1" = "--w05-only" ]; then W40="--pairs 0.5,0.5"; fi
W05="--pairs 0.5,0.5"

free_gb() { df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9; }
export -f free_gb

free=$(free_gb)
if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "Only ${free} GB free on C:, free at least ${MIN_FREE_GB} GB first"; exit 1; fi
echo "${free} GB free on C:"
if ls $L/run_PS_* >/dev/null 2>&1; then echo "Runs with prefix PS_ already exist in $L; not overwriting them"; exit 1; fi

# job name | graph | run-id prefix | weights | version switches
run_job() {
  local name graph base weights switches free
  IFS='|' read -r name graph base weights switches <<< "$1"
  free=$(free_gb)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "SKIPPED $name: only ${free} GB free on C:"; return 1; fi
  $PY scripts/run_local.py --graph "$D/$graph" --base "$base" $weights --seeds 1,2,3,4 --steps 100000 \
    --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix --fix-dead-end $switches \
    --port $((5021 + SLOT)) --fast-io ~/dcr_io/ps/$name > $L/sweep_5nov_ps_$name.out 2>&1
  echo "job $name finished with exit code $? at $(date +%H:%M:%S)"
}
export -f run_job

S40=Synthetic_chain_40.xml
S20=Synthetic_chain_20.xml
MASK="--algo maskable_ppo"

echo "Starting 8 jobs, at most 3 at a time; progress in $L/sweep_5nov_ps_*.out"
printf '%s\n' \
  "s40_none_mask|$S40|PS_Synth40|$W40|$MASK --partway-starts none" \
  "s40_none_ppo|$S40|PS_Synth40|$W40|--partway-starts none" \
  "s40_random_mask|$S40|PS_Synth40|$W40|$MASK --partway-starts random" \
  "s40_random_ppo|$S40|PS_Synth40|$W40|--partway-starts random" \
  "s40_trace_mask|$S40|PS_Synth40|$W40|$MASK --partway-starts trace" \
  "s40_trace_ppo|$S40|PS_Synth40|$W40|--partway-starts trace" \
  "s20_none_mask|$S20|PS_Synth20|$W05|$MASK --partway-starts none" \
  "s20_trace_mask|$S20|PS_Synth20|$W05|$MASK --partway-starts trace" \
  | xargs -d '\n' -n 1 -P 3 --process-slot-var=SLOT bash -c 'run_job "$1"' _
echo ALL_DONE
