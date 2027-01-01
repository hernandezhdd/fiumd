#!/bin/bash
# Temperature ladder. One engine per call, same protocol for the three:
#
#   bash benchmark/run_temperature_ladder.sh fiumd       CG model, mixed batches in FiuMD
#   bash benchmark/run_temperature_ladder.sh torchmd     CG model, one batch per protein in TorchMD
#   bash benchmark/run_temperature_ladder.sh amaro       AMARO, mixed batches in FiuMD
#   bash benchmark/run_temperature_ladder.sh amaro_ref   AMARO, one batch per protein in FiuMD (its reference)
#
# Latin square of 4 runs, 8 replicas per protein: every run holds the four temperatures at once,
# one per protein. Run i uses seed i, so fiumd and torchmd start from the same initial state.
# Writes <OUT>/<engine>/temperature_ladder/run_<i>, and <OUT>/amaro/temperature_ladder/ref_<protein>_T<T> for amaro_ref.
# Relaunch it to continue: finished runs are skipped and interrupted ones resumed.
#
#   nohup conda run -n fiumd --no-capture-output bash benchmark/run_temperature_ladder.sh fiumd >> logs/ladder_fiumd.log 2>&1 &
#
# CHECK=1 makes a smoke test (1 replica, 4 steps) in results/v0.2_check.
cd "$(dirname "$0")/.."

mode=$1
case $mode in
    fiumd|torchmd)   engine=$mode
                     # 1 ns for cln and trp, 500 ps for bbl and lambda
                     params="--dt 1.0 --dts bbl:0.5,lambda:0.5 --steps 1000000 --stride 1000" ;;
    amaro|amaro_ref) engine=amaro
                     # 200 ps
                     params="--dt 2.0 --steps 100000 --stride 100" ;;
    *) echo "usage: $0 fiumd|torchmd|amaro|amaro_ref"; exit 2 ;;
esac

replicas=8
OUT=${OUT:-results/v0.2}
if [ -n "$CHECK" ]; then
    replicas=1
    OUT=${OUT}_check
    params="$params --steps 4 --stride 2"   # the last value of an argument wins
fi
outdir=$OUT/$engine/temperature_ladder
failed=0

# run <run_id> <seed> <composition> <temps>
run() {
    local dir=$outdir/$1 resume=""
    echo "=== $mode $1 | $4 === $(date +%H:%M:%S)"
    if [ -e "$dir/COMPLETED" ]; then echo "already complete"; return; fi
    # TorchMD has one checkpoint per protein (checkpoint_cln.npz, ...)
    if compgen -G "$dir/checkpoint*.npz" > /dev/null; then resume="--resume"
    elif [ -d "$dir" ]; then rm -r "$dir"; fi   # stopped before its first checkpoint
    python -u benchmark/heterogeneous_ensemble.py --engine $engine --precision float32 \
        --composition "$3" --temps "$4" --gamma 1.0 $params --save_every 100 --seed "$2" \
        --outdir "$outdir" --run_id "$1" $resume || { echo "!!! $1 failed"; failed=1; }
}

echo "# Start: $(date)"
i=0
for temps in cln:300,trp:340,bbl:380,lambda:420 \
             cln:340,trp:380,bbl:420,lambda:300 \
             cln:380,trp:420,bbl:300,lambda:340 \
             cln:420,trp:300,bbl:340,lambda:380; do
    i=$((i + 1))
    if [ $mode = amaro_ref ]; then
        for item in ${temps//,/ }; do
            run ref_${item/:/_T} $i ${item%:*}:$replicas $item
        done
    else
        run run_$i $i cln:$replicas,trp:$replicas,bbl:$replicas,lambda:$replicas $temps
    fi
done
echo "# End: $(date)"
exit $failed
