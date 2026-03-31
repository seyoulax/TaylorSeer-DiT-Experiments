#!/bin/bash
set -e

REFERENCE="evaluation_data/VIRTUAL_imagenet256_labeled.npz"
EVALUATOR="./guided-diffusion/evaluations/evaluator.py"

echo "============================================"
echo "Evaluating Experiment 1: interval=3, max_order=3"
echo "============================================"
python "$EVALUATOR" \
    "$REFERENCE" \
    samples/Taylor-DiT-XL-2-pretrained-size-256-vae-ema-cfg-1.5-seed-0-step-50-num-50000-3-3.npz

echo ""
echo "============================================"
echo "Evaluating Experiment 2: interval=4, max_order=4"
echo "============================================"
python "$EVALUATOR" \
    "$REFERENCE" \
    samples/Taylor-DiT-XL-2-pretrained-size-256-vae-ema-cfg-1.5-seed-0-step-50-num-50000-4-4.npz

echo ""
echo "============================================"
echo "Evaluating Experiment 3: interval=5, max_order=3"
echo "============================================"
python "$EVALUATOR" \
    "$REFERENCE" \
    samples/Taylor-DiT-XL-2-pretrained-size-256-vae-ema-cfg-1.5-seed-0-step-50-num-50000-5-3.npz