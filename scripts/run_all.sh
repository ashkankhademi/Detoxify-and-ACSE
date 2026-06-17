#!/bin/bash
# Run the full comparison grid: {toxicchat, aegis, mindguard} x {mc, ensemble, mc_ensemble}.
# Edit DEVICE / ALPHA / sizes as needed. MindGuard requires HF_TOKEN + accepted terms.
set -e

DEVICE=${DEVICE:-cuda}
ALPHA=${ALPHA:-0.10}
NCAL=${NCAL:-1000}
NTEST=${NTEST:-1000}
NPASSES=${NPASSES:-10}
MODEL=${MODEL:-unbiased}

mkdir -p results logs

for DS in toxicchat aegis mindguard; do
  # Variant 1: MC dropout (embedding-level)
  python run_acse_detoxify.py --dataset "$DS" --scenario mc \
      --model "$MODEL" --n-passes "$NPASSES" --alpha "$ALPHA" \
      --n-cal "$NCAL" --n-test "$NTEST" --device "$DEVICE" \
      2>&1 | tee "logs/${DS}_mc.log"

  # Baseline: ensemble (heterogeneous hub models -> score-space cloud)
  python run_acse_detoxify.py --dataset "$DS" --scenario ensemble \
      --ensemble-models unbiased multilingual unbiased-small --alpha "$ALPHA" \
      --n-cal "$NCAL" --n-test "$NTEST" --device "$DEVICE" \
      2>&1 | tee "logs/${DS}_ensemble.log"

  # Combination: MC + ensemble
  #   For an embedding-level combination, pass homogeneous --ensemble-checkpoints
  #   instead of --ensemble-models (see README).
  python run_acse_detoxify.py --dataset "$DS" --scenario mc_ensemble \
      --ensemble-models unbiased multilingual unbiased-small \
      --n-passes "$NPASSES" --alpha "$ALPHA" \
      --n-cal "$NCAL" --n-test "$NTEST" --device "$DEVICE" \
      2>&1 | tee "logs/${DS}_mc_ensemble.log"
done

echo "Done. Per-run JSON in results/, logs in logs/."
