#!/bin/bash
set -e

MODEL="DiT-XL/2"
BATCH_SIZE=50
IMAGE_SIZE=256
CFG_SCALE=1.5
NUM_STEPS=50
NUM_SAMPLES=50000
BASE_OUTPUT_DIR="."

echo ""
echo "Testing single image inference..."
python sample.py \
    --model "$MODEL" \
    --vae mse \
    --image-size "$IMAGE_SIZE" \
    --cfg-scale "$CFG_SCALE" \
    --num-sampling-steps "$NUM_STEPS" \
    --seed 42 \
    --ddim-sample \
    --interval 4 \
    --max-order 4

echo "============================================"
echo "Experiment 1: interval=3, max_order=3"
echo "============================================"
python -m torch.distributed.run --nnodes=1 --nproc_per_node=1 sample_ddp.py \
    --model "$MODEL" \
    --per-proc-batch-size "$BATCH_SIZE" \
    --image-size "$IMAGE_SIZE" \
    --cfg-scale "$CFG_SCALE" \
    --ddim-sample \
    --num-sampling-steps "$NUM_STEPS" \
    --interval 3 \
    --max-order 3 \
    --num-fid-samples "$NUM_SAMPLES" \
    --test-FLOPs \
    --sample-dir "${BASE_OUTPUT_DIR}/samples"

echo ""
echo "============================================"
echo "Experiment 2: interval=4, max_order=4"
echo "============================================"
python -m torch.distributed.run --nnodes=1 --nproc_per_node=1 sample_ddp.py \
    --model "$MODEL" \
    --per-proc-batch-size "$BATCH_SIZE" \
    --image-size "$IMAGE_SIZE" \
    --cfg-scale "$CFG_SCALE" \
    --ddim-sample \
    --num-sampling-steps "$NUM_STEPS" \
    --interval 4 \
    --max-order 4 \
    --num-fid-samples "$NUM_SAMPLES" \
    --test-FLOPs \
    --sample-dir "${BASE_OUTPUT_DIR}/samples"

echo "============================================"
echo "Experiment 3: interval=5, max_order=3"
echo "============================================"
python -m torch.distributed.run --nnodes=1 --nproc_per_node=1 sample_ddp.py \
    --model "$MODEL" \
    --per-proc-batch-size "$BATCH_SIZE" \
    --image-size "$IMAGE_SIZE" \
    --cfg-scale "$CFG_SCALE" \
    --ddim-sample \
    --num-sampling-steps "$NUM_STEPS" \
    --interval 5 \
    --max-order 3 \
    --num-fid-samples "$NUM_SAMPLES" \
    --test-FLOPs \
    --sample-dir "${BASE_OUTPUT_DIR}/samples"