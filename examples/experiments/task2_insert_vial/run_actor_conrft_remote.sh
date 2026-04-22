#!/bin/bash
# Run this on A800 machine
# This script starts the ACTOR (connects to remote env via Pyro5)

# Set environment variables
# Respect externally assigned GPUs; default to GPU 6 (healthy A800, UUID-pinned
# so index shuffles don't land us on the ERR! cards 0-4).
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-GPU-b29f124b-fee8-6095-4994-831e17d42d6b}"
export XLA_PYTHON_CLIENT_PREALLOCATE=false
export XLA_PYTHON_CLIENT_MEM_FRACTION=.2

# HuggingFace offline mode: t5-base is already cached under ~/.cache/huggingface/hub.
# Avoids 10s+ connect timeouts on every run.
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# Configuration - YOU NEED TO MODIFY THESE
A800_IP="localhost"  # A800's IP (learner is running here)
ROBOT_IP="100.64.0.3"  # ⚠️ CHANGE THIS to your robot machine IP
PYRO_PORT=9090
CHECKPOINT_PATH="/home/yunlong/projects/real_world_rl/examples/experiments/task2_insert_vial/conrft"

echo "=========================================="
echo "Starting ACTOR on A800"
echo "=========================================="
echo "Learner IP: $A800_IP"
echo "Robot IP: $ROBOT_IP"
echo "Pyro5 Port: $PYRO_PORT"
echo "Checkpoint: $CHECKPOINT_PATH"
echo "=========================================="

# Start actor with Pyro5 remote environment
# cd to project root so relative paths like "classifier_ckpt/" resolve correctly.
cd /home/yunlong/projects/real_world_rl
python examples/train_conrft_octo.py \
    --exp_name=task2_insert_vial \
    --checkpoint_path=$CHECKPOINT_PATH \
    --actor \
    --ip=$A800_IP \
    --use_pyro_env \
    --pyro_env_ip=$ROBOT_IP \
    --pyro_env_port=$PYRO_PORT
