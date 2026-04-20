export XLA_PYTHON_CLIENT_PREALLOCATE=false && \
export XLA_PYTHON_CLIENT_MEM_FRACTION=.9 && \
python ../../train_conrft_octo_client.py "$@" \
    --exp_name=pick_reagent_bottle \
    --checkpoint_path=/home/suchenyu/conrft/examples/experiments/pick_reagent_bottle/ckpt_dopamine_grp_pen_demo4_15_uniform \
    --q_weight=0.1 \
    --bc_weight=1.0 \
    --demo_path=/home/suchenyu/conrft/examples/experiments/pick_reagent_bottle/demo_data/pick_reagent_bottle_30_demos_2026-04-15_02-25-44.pkl \
    --pretrain_steps=20000 \
    --debug=False \
    --learner \
