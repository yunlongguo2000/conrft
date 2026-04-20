export XLA_PYTHON_CLIENT_PREALLOCATE=false && \
# export XLA_PYTHON_CLIENT_MEM_FRACTION=.9 && \
python ../../train_conrft_octo_client.py "$@" \
    --exp_name=pick_reagent_bottle \
    --actor \
    --server_ip=100.116.167.17 \
    --server_port=50003 \
    --checkpoint_path=/home/suchenyu/conrft/examples/experiments/pick_reagent_bottle/ckpt/ckpt_dopamine_demo4_15_uniform \
