#!/bin/bash
# After the AL_ sweep: (1) E1.6 observation abstraction, (2) chain 60/80 second try. Masked PPO, new reward,
# baseline --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix --fix-dead-end, w = 0.5.
#  1. AB_: --obs-abstraction enabled_pending; Mined_09 (as SV_Mined09_masked) and Synthetic_chain_40 with
#     --default-duration 1, no partway starts (as PD_Synth40_masked none). Seeds 1-4, 100,000 steps. 8 runs.
#  2. PT_: chain 60 / 80, --default-duration 1, trace starts with the shortened demonstrations (55 / 77 events),
#     --partway-step 1, --partway-timelimit-factor 3 (partway episode limit = 3 x events left + 10).
#     Seeds 1-2, 300,000 steps. 4 runs.
# Runs from the worktree ../dcr-js-wt-e16 (branch e16-chain-retry), so the main checkout is not touched;
# its outputs go to that worktree's scripts/logs. At most three jobs at a time; part 1 starts first.
# Chain it after the AL_ sweep:  ~/sweeps_al_restart.sh && ~/sweeps_after_al.sh
# --smoke: seed 1, 2,000 steps, prefixes ABSMOKE_ / PTSMOKE_, at lowered CPU priority (nice 10; at 19 the adapter could not start within 30 s under load); may run beside a sweep.
if [ "$1" = "--smoke" ]; then
  P1=ABSMOKE P2=PTSMOKE S1=2000 S2=2000 SEEDS1=1 SEEDS2="1" SMOKE=1 NICE="nice -n 10"
else
  P1=AB P2=PT S1=100000 S2=300000 SEEDS1=1,2,3,4 SEEDS2="1 2" SMOKE=0 NICE=""
fi
ROOT=${DCR_ROOT:-/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js-wt-e16}
source ~/.nvm/nvm.sh
cd "$ROOT/dcr-gymnasium-agent/python" || { echo "no worktree at $ROOT"; exit 1; }
export NICE
export PY=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python/.venv-linux/bin/python
export D=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams
export A=/mnt/c/Users/lierm/Desktop/SpecialCourse/analysis
export L=scripts/logs
export MIN_FREE_GB=10

free_gb() { df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9; }
export -f free_gb

if [ "$SMOKE" = 0 ] && pgrep -f train_agent.py >/dev/null; then echo "Another training run is still going; start this when it has finished"; exit 1; fi
if ! grep -q -- '--obs-abstraction' scripts/run_local.py; then echo "run_local.py in $ROOT has no --obs-abstraction"; exit 1; fi
for n in 60 80; do [ -f "$A/E1_4b_trace_Synthetic_chain_${n}_short.json" ] || { echo "Missing short trace for chain $n"; exit 1; }; done
free=$(free_gb)
if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "Only ${free} GB free on C:, free at least ${MIN_FREE_GB} GB first"; exit 1; fi
echo "${free} GB free on C:; code in $ROOT"
if ls $L/run_${P1}_* $L/run_${P2}_* >/dev/null 2>&1; then echo "Runs ${P1}_ or ${P2}_ already exist in $L; not overwriting them"; exit 1; fi

# job name | graph | run-id prefix | seeds | steps | switches
run_job() {
  local name graph base seeds steps switches free
  IFS='|' read -r name graph base seeds steps switches <<< "$1"
  free=$(free_gb)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "SKIPPED $name: only ${free} GB free on C:"; return 1; fi
  $NICE $PY scripts/run_local.py --graph "$D/$graph" --base "$base" --pairs 0.5,0.5 --seeds $seeds --steps $steps \
    --algo maskable_ppo --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix --fix-dead-end $switches \
    --port $((5101 + SLOT)) --fast-io ~/dcr_io/after_al/$name > $L/sweep_after_al_$name.out 2>&1
  local code=$?
  rm -rf ~/dcr_io/after_al/$name
  echo "job $name finished with exit code $code at $(date +%H:%M:%S)"
}
export -f run_job

ABS="--obs-abstraction enabled_pending"
TR="--default-duration 1 --partway-starts trace --partway-step 1 --partway-timelimit-factor 3"
JOBS="ab_m09|Mined_09_LargeBankTransaction.xml|${P1}_Mined09|$SEEDS1|$S1|$ABS
ab_c40|synthetic/Synthetic_chain_40.xml|${P1}_Synth40|$SEEDS1|$S1|$ABS --default-duration 1 --partway-starts none"
for s in $SEEDS2; do
  JOBS="$JOBS
pt_c60_s$s|synthetic/Synthetic_chain_60.xml|${P2}_Synth60|$s|$S2|$TR --partway-trace-file $A/E1_4b_trace_Synthetic_chain_60_short.json"
done
for s in $SEEDS2; do
  JOBS="$JOBS
pt_c80_s$s|synthetic/Synthetic_chain_80.xml|${P2}_Synth80|$s|$S2|$TR --partway-trace-file $A/E1_4b_trace_Synthetic_chain_80_short.json"
done
echo "Starting $(echo "$JOBS" | wc -l) jobs at $(date +%H:%M:%S), at most 3 at a time; progress in $L/sweep_after_al_*.out"
printf '%s\n' "$JOBS" | xargs -d '\n' -n 1 -P 3 --process-slot-var=SLOT bash -c 'run_job "$1"' _
echo ALL_DONE
