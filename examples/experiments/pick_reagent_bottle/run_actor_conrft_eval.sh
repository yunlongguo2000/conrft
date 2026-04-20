export XLA_PYTHON_CLIENT_PREALLOCATE=false && \
export XLA_PYTHON_CLIENT_MEM_FRACTION=.9 && \
python ../../train_conrft_octo_only_actor.py "$@" \
    --exp_name=insert_test_tube_random \
    --ip 211.86.155.68 \
    --actor \
    --checkpoint_path=/home/suchenyu/conrft/examples/experiments/insert_test_tube_random/ckpt_eval \
    --eval_checkpoint_step=36000 \
    --eval_n_trajs=20 