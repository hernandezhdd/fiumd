#!/bin/bash
# referencia TorchMD: una corrida por temperatura, cada una con el estado
# inicial de una corrida corta de FiuMD.
#
#   nohup conda run -n fiumd --no-capture-output bash benchmark/run_ladder_torchmd.sh >> logs/v02_a3_escalera_torchmd.log 2>&1 &
cd "$(dirname "$0")/.."
outdir=results/v0.2/sistemas_multiples
comunes="--composition cln:8,trp:8,bbl:4,lambda:4 --nnp multiprotein --precision float32
         --dt 1.0 --dts bbl:0.5,lambda:0.5 --gamma 1.0 --stride 1000 --outdir $outdir"

# Relanzable: saltea las corridas completas y continua las cortadas
correr() {
    local id=$1; shift
    local dir=$outdir/$id resume=""
    if [ -e "$dir/COMPLETED" ]; then echo "$id ya esta completa"; return 0; fi
    # TorchMD guarda un checkpoint por especie (checkpoint_cln.npz, ...)
    if compgen -G "$dir/checkpoint*.npz" > /dev/null; then resume="--resume"
    elif [ -d "$dir" ]; then rm -r "$dir"; fi
    python -u benchmark/heterogeneous_ensemble.py $comunes --run_id "$id" "$@" $resume
}

echo "# Inicio: $(date)"
for T in 300 340 380 420; do
    echo "=== escalera torchmd | T = $T === $(date +%H:%M:%S)"
    correr a3_estado_T$T --engine fiumd --temp $T --seed $T --steps 1000 --save_every 500 \
        || { echo "!!! fallo el estado inicial T = $T"; continue; }
    correr a3_escalera_torchmd_T$T --engine torchmd --temp $T --seed $T --steps 300000 --save_every 100 \
        --initial_state $outdir/a3_estado_T$T/initial_state.npz \
        || echo "!!! fallo la corrida T = $T"
done
echo "# Fin: $(date)"