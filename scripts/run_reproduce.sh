#!/usr/bin/env bash
set -e

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=2
export MKL_NUM_THREADS=2
export OPENBLAS_NUM_THREADS=2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

MODEL="${1:-Qwen/Qwen2.5-1.5B-Instruct}"
DATA="${2:-data/multitask_cls.json}"
OUT_DIR="${3:-results/run}"
mkdir -p "$OUT_DIR"

for m in local ffa_lora fedsa_lora flora fedit fedex_lora fedspec_l2; do
  echo ">>> Running $m on $DATA with $MODEL"
  python src/run_fedlora.py \
    --data "$DATA" \
    --method "$m" \
    --model "$MODEL" \
    --rounds 6 --local_steps 20 --batch_size 8 --lr 2e-4 \
    --rank 8 --alpha 16 --grad_ckpt --seed 42 \
    --out "$OUT_DIR/${m}.json"
done

python src/summarize_results.py "$OUT_DIR"
