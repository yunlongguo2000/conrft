#!/bin/bash
# Run this on A800 machine
# This script starts the LEARNER (no hardware dependencies needed)

# Set environment variables
# Respect externally assigned GPUs; default to GPU 5 (healthy A800, UUID-pinned
# so index shuffles don't land us on the ERR! cards 0-4).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-GPU-0857f3c3-be80-9403-b74b-1e8e4c20459c}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.5

# HuggingFace offline mode: t5-base is already cached under ~/.cache/huggingface/hub.
# Avoids 10s+ connect timeouts on every run.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Configuration
A800_IP="localhost"  # A800's IP (learner binds to localhost)
# CHECKPOINT_PATH="/home/szl/real_world_rl/examples/experiments/task2_insert_vial/conrft"
CHECKPOINT_PATH="/home/yunlong/projects/real_world_rl/examples/experiments/task2_insert_vial/conrft"
DEMO_PATH="/home/yunlong/projects/real_world_rl/demo_data/task2_insert_vial_30_demos_2026-04-21_15-40-18.pkl"

echo "=========================================="
echo "Starting LEARNER on A800"
echo "=========================================="
echo "IP: $A800_IP"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "Demo: $DEMO_PATH"
echo "=========================================="

# Start learner (fake_env=True automatically)
# cd to project root so relative paths like "classifier_ckpt/" resolve correctly.
cd /home/yunlong/projects/real_world_rl
python examples/train_conrft_octo.py \
    --exp_name=task2_insert_vial \
    --checkpoint_path=$CHECKPOINT_PATH \
    --q_weight=1.0 \
    --bc_weight=0.1 \
    --demo_path=$DEMO_PATH \
    --pretrain_steps=5000 \
    --debug=False \
    --learner \
    --ip=$A800_IP
