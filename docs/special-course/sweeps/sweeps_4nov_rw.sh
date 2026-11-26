#!/bin/bash
# 4 Nov: reward check on larger graphs. Seeds 1-4, 100,000 steps, A2 + A3 on, 144 runs in total.
#   Mined05 (PPO, --weights-sweep, 88 runs):    fixA1 gamma 0.99; shapeFix gamma 1
#   Synth20, Synth40 (PPO, pair 0.5,0.5, 32 runs): fixA1 gamma 0.99; shapeFix gamma 1;
#                                               shapeFix without progress gamma 1; shapeFix gamma 0.999
#   Mined09 (MaskablePPO, 3 pairs, 24 runs):    fixA1 gamma 0.99; shapeFix gamma 1
# 12 jobs (one per version, each runs its seeds one after another); xargs -P 3 runs at most three
# jobs, so at most three training runs, at a time. Run ids start with RW_.
source ~/.nvm/nvm.sh
cd /mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python
export PY=.venv-linux/bin/python
export D=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams
export L=scripts/logs
export MIN_FREE_GB=20

free_gb() { df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9; }
export -f free_gb

free=$(free_gb)
if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "Only ${free} GB free on C:, free at least ${MIN_FREE_GB} GB first"; exit 1; fi
echo "${free} GB free on C:"
if ls $L/run_RW_* >/dev/null 2>&1; then echo "Runs with prefix RW_ already exist in $L; not overwriting them"; exit 1; fi

# job name | graph | run-id prefix | weights | version switches
run_job() {
  local name graph base weights switches free
  IFS='|' read -r name graph base weights switches <<< "$1"
  free=$(free_gb)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "SKIPPED $name: only ${free} GB free on C:"; return 1; fi
  $PY scripts/run_local.py --graph "$D/$graph" --base "$base" $weights --seeds 1,2,3,4 --steps 100000 \
    --fix-false-accept --truncation-fix $switches --port $((5021 + SLOT)) --fast-io ~/dcr_io/rw/$name \
    > $L/sweep_4nov_rw_$name.out 2>&1
  echo "job $name finished with exit code $? at $(date +%H:%M:%S)"
}
export -f run_job

M05=Mined_05_SyntheticReviewLarge.xml
M09=Mined_09_LargeBankTransaction.xml
S20=synthetic/Synthetic_chain_20.xml
S40=synthetic/Synthetic_chain_40.xml
SWEEP="--weights-sweep"
HALF="--pairs 0.5,0.5"
THREE="--pairs 0,1;0.5,0.5;1,0"
FINAL="--fix-final-step"
SHAPE="--shaping-fix --gamma 1.0"
NOPROG="--shaping-fix --no-progress --gamma 1.0"
SHAPE999="--shaping-fix --gamma 0.999"

echo "Starting 12 jobs (144 runs), at most 3 at a time; progress in $L/sweep_4nov_rw_*.out"
printf '%s\n' \
  "m05_a|$M05|RW_Mined05|$SWEEP|$FINAL" \
  "m05_b|$M05|RW_Mined05|$SWEEP|$SHAPE" \
  "s20_a|$S20|RW_Synth20|$HALF|$FINAL" \
  "s20_b|$S20|RW_Synth20|$HALF|$SHAPE" \
  "s20_c|$S20|RW_Synth20|$HALF|$NOPROG" \
  "s20_d|$S20|RW_Synth20|$HALF|$SHAPE999" \
  "s40_a|$S40|RW_Synth40|$HALF|$FINAL" \
  "s40_b|$S40|RW_Synth40|$HALF|$SHAPE" \
  "s40_c|$S40|RW_Synth40|$HALF|$NOPROG" \
  "s40_d|$S40|RW_Synth40|$HALF|$SHAPE999" \
  "m09_a|$M09|RW_Mined09|$THREE|--algo maskable_ppo $FINAL" \
  "m09_b|$M09|RW_Mined09|$THREE|--algo maskable_ppo $SHAPE" \
  | xargs -d '\n' -n 1 -P 3 --process-slot-var=SLOT bash -c 'run_job "$1"' _
echo ALL_DONE
