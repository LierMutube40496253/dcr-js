#!/bin/bash
# The chain 80 control of ~/sweeps_ps6080.sh, skipped on 11 Nov for disk space: Synthetic_chain_80, masked,
# no partway starts, w = 0.5, seeds 1 and 2 in parallel, 300,000 steps, the same flags as the sweep.
# Writes sweep_ps6080_s80_none.out (both seeds) so ~/check_ps6080.py checks it like the other jobs.
source ~/.nvm/nvm.sh
cd /mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/dcr-gymnasium-agent/python
PY=.venv-linux/bin/python
G=/mnt/c/Users/lierm/Desktop/SpecialCourse/dcr-js/app/public/examples/diagrams/synthetic/Synthetic_chain_80.xml
L=scripts/logs
free=$(df -BG --output=avail /mnt/c | tail -1 | tr -dc 0-9)
if [ "$free" -lt 20 ]; then echo "Only ${free} GB free on C:, free at least 20 GB first"; exit 1; fi
if ls $L/run_PS_Synth80_masked_fixA2A3D1_shapeFix_g1p0_defDur1_s*_kunlim.log >/dev/null 2>&1; then
  echo "Chain 80 control runs already exist in $L; not overwriting them"; exit 1; fi
echo "${free} GB free on C:; starting seeds 1 and 2 at $(date +%H:%M:%S)"
for s in 1 2; do
  $PY scripts/run_local.py --graph "$G" --base PS_Synth80 --pairs 0.5,0.5 --seeds $s --steps 300000 \
    --algo maskable_ppo --shaping-fix --gamma 1.0 --fix-false-accept --truncation-fix --fix-dead-end \
    --default-duration 1 --partway-starts none \
    --port $((5090 + s)) --fast-io ~/dcr_io/ps6080/s80_none_s$s > $L/sweep_ps6080_s80_none_s$s.out 2>&1 &
done
wait
cat $L/sweep_ps6080_s80_none_s1.out $L/sweep_ps6080_s80_none_s2.out > $L/sweep_ps6080_s80_none.out
rm -f $L/sweep_ps6080_s80_none_s1.out $L/sweep_ps6080_s80_none_s2.out
grep -h -E '^\[(OK|FAILED|ERROR)\]' $L/sweep_ps6080_s80_none.out | sed -E 's/ \| log .*//'
echo ALL_DONE
