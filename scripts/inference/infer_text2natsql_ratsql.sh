set -e

device="0"
tables_for_natsql="./data/preprocessed_data/test_tables_for_natsql.json"

if [ $1 = "large" ]
then
    text2natsql_model_save_path="./models/text2natsql-t5-large-ratsql/best_checkpoint"
    text2natsql_model_bs=8
elif [ $1 = "3b" ]
then
    text2natsql_model_save_path="./models/text2natsql-t5-3b-ratsql/best_checkpoint"
    text2natsql_model_bs=6
else
    echo "The first arg must in [large, 3b]."
    exit
fi

model_name="resdsql_ratsql_$1_natsql"

if [ $2 = "spider" ]
then
    table_path="./data/spider/tables.json"
    input_dataset_path="./data/spider/dev.json"
    db_path="./database"
    output="./predictions/Spider-dev/$model_name/pred.sql"
elif [ $2 = "spider-realistic" ]
then
    table_path="./data/spider/tables.json"
    input_dataset_path="./data/spider-realistic/spider-realistic.json"
    db_path="./database"
    output="./predictions/spider-realistic/$model_name/pred.sql"
elif [ $2 = "spider-syn" ]
then
    table_path="./data/spider/tables.json"
    input_dataset_path="./data/spider-syn/dev_syn.json"
    db_path="./database"
    output="./predictions/spider-syn/$model_name/pred.sql"
elif [ $2 = "spider-dk" ]
then
    table_path="./data/spider-dk/tables.json"
    input_dataset_path="./data/spider-dk/Spider-DK.json"
    db_path="./database"
    output="./predictions/spider-dk/$model_name/pred.sql"
else
    echo "The second arg must in [spider, spider-realistic, spider-syn, spider-dk]."
    exit
fi

# prepare table file for natsql
python NatSQL/table_transform.py \
    --in_file $table_path \
    --out_file $tables_for_natsql \
    --correct_col_type \
    --remove_start_table  \
    --analyse_same_column \
    --table_transform \
    --correct_primary_keys \
    --use_extra_col_types \
    --db_path $db_path

# preprocess test set
python preprocessing.py \
    --mode "test" \
    --table_path $table_path \
    --input_dataset_path $input_dataset_path \
    --output_dataset_path "./data/preprocessed_data/preprocessed_test_natsql_ratsql.json" \
    --db_path $db_path \
    --target_type "natsql"

# predict probability for each schema item using RAT-SQL ranker
python ratsql_schema_item_classifier.py \
    --batch_size 4 \
    --device $device \
    --seed 42 \
    --save_path "./models/text2natsql_ratsql_schema_item_classifier" \
    --dev_filepath "./data/preprocessed_data/preprocessed_test_natsql_ratsql.json" \
    --output_filepath "./data/preprocessed_data/test_with_probs_natsql_ratsql.json" \
    --align_output_path "./data/preprocessed_data/test_align_scores_natsql_ratsql.json" \
    --use_contents \
    --add_fk_info \
    --num_rat_layers 8 \
    --num_rat_heads 8 \
    --mode "test"

# generate text2natsql test set
python text2sql_data_generator.py \
    --input_dataset_path "./data/preprocessed_data/test_with_probs_natsql_ratsql.json" \
    --output_dataset_path "./data/preprocessed_data/resdsql_test_natsql_ratsql.json" \
    --topk_table_num 6 \
    --topk_column_num 8 \
    --mode "test" \
    --use_contents \
    --output_skeleton \
    --target_type "natsql" \
    --align_data_path "./data/preprocessed_data/test_align_scores_natsql_ratsql.json"

# inference using the best text2natsql ckpt
python text2sql.py \
    --batch_size $text2natsql_model_bs \
    --device $device \
    --seed 42 \
    --save_path $text2natsql_model_save_path \
    --mode "eval" \
    --dev_filepath "./data/preprocessed_data/resdsql_test_natsql_ratsql.json" \
    --original_dev_filepath $input_dataset_path \
    --db_path $db_path \
    --tables_for_natsql $tables_for_natsql \
    --num_beams 8 \
    --num_return_sequences 8 \
    --target_type "natsql" \
    --output $output
