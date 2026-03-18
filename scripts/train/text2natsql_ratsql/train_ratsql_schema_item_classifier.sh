set -e

# train RAT-SQL schema item classifier
# batch_size=2, gradient_accumulation=8 -> effective batch=16
# fp16 + gradient checkpointing for 8GB VRAM
python -u ratsql_schema_item_classifier.py \
    --batch_size 2 \
    --gradient_descent_step 8 \
    --device "0" \
    --learning_rate 3e-6 \
    --rat_learning_rate 3e-5 \
    --gamma 2.0 \
    --alpha 0.75 \
    --epochs 128 \
    --patience 16 \
    --seed 42 \
    --save_path "./models/text2natsql_ratsql_schema_item_classifier" \
    --tensorboard_save_path "./tensorboard_log/text2natsql_ratsql_schema_item_classifier" \
    --train_filepath "./data/preprocessed_data/preprocessed_train_spider_natsql.json" \
    --dev_filepath "./data/preprocessed_data/preprocessed_dev_natsql.json" \
    --model_name_or_path "roberta-large" \
    --use_contents \
    --add_fk_info \
    --num_rat_layers 8 \
    --num_rat_heads 8 \
    --use_fp16 \
    --gradient_checkpointing \
    --coverage_weight 0.5 \
    --topk_table_num 6 \
    --topk_column_num 8 \
    --mode "train"
