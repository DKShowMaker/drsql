set -e

# generate text2natsql training dataset with noise_rate 0.2
python text2sql_data_generator.py \
    --input_dataset_path "./data/preprocessed_data/preprocessed_train_spider_natsql.json" \
    --output_dataset_path "./data/preprocessed_data/resdsql_train_spider_natsql_ratsql.json" \
    --topk_table_num 6 \
    --topk_column_num 8 \
    --mode "train" \
    --noise_rate 0.2 \
    --use_contents \
    --output_skeleton \
    --target_type "natsql"

# predict probability for each schema item in the eval set using RAT-SQL ranker
python ratsql_schema_item_classifier.py \
    --batch_size 4 \
    --device "0" \
    --seed 42 \
    --save_path "./models/text2natsql_ratsql_schema_item_classifier" \
    --dev_filepath "./data/preprocessed_data/preprocessed_dev_natsql.json" \
    --output_filepath "./data/preprocessed_data/dev_with_probs_natsql_ratsql.json" \
    --align_output_path "./data/preprocessed_data/dev_align_scores_natsql_ratsql.json" \
    --use_contents \
    --add_fk_info \
    --num_rat_layers 8 \
    --num_rat_heads 8 \
    --mode "eval"

# generate text2natsql development dataset
python text2sql_data_generator.py \
    --input_dataset_path "./data/preprocessed_data/dev_with_probs_natsql_ratsql.json" \
    --output_dataset_path "./data/preprocessed_data/resdsql_dev_natsql_ratsql.json" \
    --topk_table_num 6 \
    --topk_column_num 8 \
    --mode "eval" \
    --use_contents \
    --output_skeleton \
    --target_type "natsql" \
    --align_data_path "./data/preprocessed_data/dev_align_scores_natsql_ratsql.json"
