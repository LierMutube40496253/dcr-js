#!/bin/bash
# Gap-closing sweep for E1.6, E1.5 and E1.8 (76 runs). Baseline as before: --shaping-fix --fix-false-accept
# --truncation-fix --fix-dead-end, entropy 0.1; gamma 1 unless stated. Longest runs first, three at a time.
#  PA_ (E1.6, 4 runs):  chain 60 / 80, masked PPO, as PT_ (--default-duration 1, trace starts with the shortened
#                       demonstrations, --partway-step 1, --partway-timelimit-factor 3, 300,000 steps, w = 0.5,
#                       seeds 1-2) plus --obs-abstraction enabled_pending.
#  DC_ (E1.5, 24 runs): masked DQN, Expense, LoanApp, Mined 05, w = 0.5, seeds 1-4, 100,000 steps:
#                       (a) --gamma 0.99 (final epsilon 0.05), (b) --gamma 1.0 --dqn-final-eps 0.01.
#  SV_..._vp150 (E1.8, 12 runs): PPO, shield off, violations priced as legal steps plus a fixed 150
#                       (--shield-off --violation-fix --violation-price 150), same three graphs, w = 0.5, seeds 1-4.
#  AB_ (E1.6, 36 runs): masked PPO with --obs-abstraction enabled_pending, same three graphs, w = 0, 0.5, 1,
#                       seeds 1-4, 100,000 steps (compare with SV_*_masked).
# Re-entrant: a run with an [OK] line in $L/sweep_gaps_*.out is skipped; a run without one has its leftovers
# deleted and is run again. So after an interruption just start the script again.
# --list: print the runs still to do. --smoke: seed 1, w = 0.5, 2,000 steps, prefix GSMOKE_, nice 10 (14 runs);
# delete its files afterwards with --clean-smoke. DCR_ROOT=<checkout> runs another tree (default: main checkout).
MODE=run
case "$1" in --list) MODE=list ;; --smoke) MODE=smoke ;; --clean-smoke) MODE=clean ;; "") ;; *) echo "unknown option $1"; exit 1 ;; esac
ROOT=${DCR_ROOT:-/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js}
cd "$ROOT/dcr-gymnasium-agent/python" || { echo "no checkout at $ROOT"; exit 1; }
if [ $MODE = clean ]; then
  rm -f scripts/logs/*GSMOKE_* models/*GSMOKE_* scripts/logs/sweep_gsmoke_*.out; rm -rf dcr_tensorboard/*GSMOKE_* ~/dcr_io/gsmoke
  echo "smoke files deleted"; exit 0
fi
if [ $MODE = smoke ]; then
  X=GSMOKE_ TAG=gsmoke S1=2000 S2=2000 SEEDS="1" SEEDS2="1" WS="0.5,0.5" NICE="nice -n 10"
else
  X="" TAG=gaps S1=100000 S2=300000 SEEDS="1 2 3 4" SEEDS2="1 2" WS="0,1 0.5,0.5 1,0" NICE=""
fi
source ~/.nvm/nvm.sh
export PY=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python/.venv-linux/bin/python
export D=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams
export A=/mnt/c/Users/lierm/Desktop/SpecialCourse/analysis
export L=scripts/logs IO=~/dcr_io/$TAG MIN_FREE_GB=10 MODE TAG NICE
export BASELINE="--shaping-fix --fix-false-accept --truncation-fix --fix-dead-end"
free_gb() { df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9; }
export -f free_gb

if [ $MODE != list ]; then
  if [ $MODE = run ] && pgrep -f 'src/agents/train_agent' >/dev/null; then echo "Another training run is still going; start this when it has finished"; exit 1; fi
  grep -q -- '--dqn-final-eps' scripts/run_local.py || { echo "run_local.py in $ROOT has no --dqn-final-eps; merge first"; exit 1; }
  for n in 60 80; do [ -f "$A/E1_4b_trace_Synthetic_chain_${n}_short.json" ] || { echo "Missing short trace for chain $n"; exit 1; }; done
  free=$(free_gb)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "Only ${free} GB free on C:, free at least ${MIN_FREE_GB} GB first"; exit 1; fi
  echo "${free} GB free on C:; code in $ROOT; starting at $(date +%H:%M:%S)"
  mkdir -p $IO
fi

# group | graph | base | seed | pair | steps | switches
run_one() {
  local group graph base seed pair steps switches id out tmp code free
  IFS='|' read -r group graph base seed pair steps switches <<< "$1"
  id=$($PY scripts/run_local.py --graph "$D/$graph" --base "$base" --pairs "$pair" --seeds "$seed" $BASELINE $switches --print-ids) \
    || { echo "could not build the run id for $1"; return 1; }
  out=$L/sweep_${TAG}_$group.out
  if [ -f "$out" ] && grep -q "^\[OK\] $id " "$out"; then return 0; fi
  if [ $MODE = list ]; then echo "  to run: $id"; return 0; fi
  free=$(free_gb)
  if [ "$free" -lt "$MIN_FREE_GB" ]; then echo "SKIPPED $id: only ${free} GB free on C:"; return 1; fi
  rm -f $L/run_$id.log $L/train_trace_exp_${id}_*.csv $L/partway_frontier_exp_${id}_*.csv $L/lagrange_exp_${id}_*.csv models/*_exp_${id}_*
  rm -rf dcr_tensorboard/exp_${id}_* $IO/$id
  tmp=$IO/$id.out
  $NICE $PY scripts/run_local.py --graph "$D/$graph" --base "$base" --pairs "$pair" --seeds "$seed" --steps "$steps" \
    $BASELINE $switches --port $((5111 + SLOT)) --fast-io $IO/$id > $tmp 2>&1
  code=$?
  flock $IO.lock -c "cat '$tmp' >> '$out'"
  rm -rf $IO/$id $tmp
  echo "$(date +%H:%M:%S) $id exit $code"
}
export -f run_one

EXP=Expense_Report_Diaz.xml LOAN=LoanApp_junior_senior.xml M05=Mined_05_SyntheticReviewLarge.xml
RUNS=()
for n in 60 80; do for s in $SEEDS2; do
  RUNS+=("pa|synthetic/Synthetic_chain_$n.xml|${X}PA_Synth$n|$s|0.5,0.5|$S2|--gamma 1.0 --algo maskable_ppo --obs-abstraction enabled_pending --default-duration 1 --partway-starts trace --partway-trace-file $A/E1_4b_trace_Synthetic_chain_${n}_short.json --partway-step 1 --partway-timelimit-factor 3")
done; done
for g in Expense:$EXP LoanApp:$LOAN Mined05:$M05; do for s in $SEEDS; do
  RUNS+=("dc_g099|${g#*:}|${X}DC_${g%%:*}|$s|0.5,0.5|$S1|--gamma 0.99 --algo maskable_dqn")
  RUNS+=("dc_eps001|${g#*:}|${X}DC_${g%%:*}|$s|0.5,0.5|$S1|--gamma 1.0 --algo maskable_dqn --dqn-final-eps 0.01")
done; done
for g in Expense:$EXP LoanApp:$LOAN Mined05:$M05; do for s in $SEEDS; do
  RUNS+=("sv_vp150|${g#*:}|${X}SV_${g%%:*}|$s|0.5,0.5|$S1|--gamma 1.0 --shield-off --violation-fix --violation-price 150")
done; done
for g in Expense:$EXP LoanApp:$LOAN Mined05:$M05; do for s in $SEEDS; do for w in $WS; do
  RUNS+=("ab|${g#*:}|${X}AB_${g%%:*}|$s|$w|$S1|--gamma 1.0 --algo maskable_ppo --obs-abstraction enabled_pending")
done; done; done

echo "${#RUNS[@]} runs in the list"
P=3; [ $MODE = list ] && P=8
printf '%s\n' "${RUNS[@]}" | xargs -d '\n' -n 1 -P $P --process-slot-var=SLOT bash -c 'run_one "$1"' _
[ $MODE != list ] && echo ALL_DONE
