"""
Training and inference script for the RAT-SQL schema item classifier.
Mirrors schema_item_classifier.py but uses RATSQLSchemaRanker with:
  - Differential learning rates (PLM vs RAT layers)
  - FP16 mixed precision
  - Gradient checkpointing on RoBERTa
"""

import os
import re
import json
import torch
import transformers
import argparse
import numpy as np
import torch.optim as optim

from tqdm import tqdm
from copy import deepcopy
from tokenizers import AddedToken
from utils.classifier_metric.evaluator import cls_metric, auc_metric
from torch.utils.data import DataLoader
from transformers import RobertaTokenizerFast, XLMRobertaTokenizerFast
from utils.ratsql_ranker_model import RATSQLSchemaRanker
from utils.classifier_loss import ClassifierLoss
from utils.ratsql_preprocess import build_rat_desc
from transformers.trainer_utils import set_seed
from torch.utils.tensorboard import SummaryWriter
from utils.load_dataset import ColumnAndTableClassifierDataset


def tokenize_question(question):
    """Punctuation-aware tokenization for schema linking."""
    tokens = []
    for word in question.split():
        sub_tokens = re.findall(r"\w+(?:'\w+)*|[^\w\s]", word)
        tokens.extend(sub_tokens)
    return tokens


def compute_topk_coverage(
    table_pred_probs_list, column_pred_probs_list,
    table_labels_list, column_labels_list,
    topk_table_num, topk_column_num
):
    """Compute top-k table and column coverage over dev examples."""
    table_hits = 0
    col_hits = 0
    col_total = 0
    for ex_id in range(len(table_pred_probs_list)):
        t_probs = table_pred_probs_list[ex_id]
        t_labels = table_labels_list[ex_id]
        topk_tids = np.argsort(-np.array(t_probs), kind="stable")[:topk_table_num].tolist()
        used_tids = [i for i, l in enumerate(t_labels) if l == 1]
        if all(t in topk_tids for t in used_tids):
            table_hits += 1

        c_probs_per_table = column_pred_probs_list[ex_id]
        c_labels_per_table = column_labels_list[ex_id]
        for tid in range(len(c_labels_per_table)):
            used_cids = [i for i, l in enumerate(c_labels_per_table[tid]) if l == 1]
            if len(used_cids) == 0:
                continue
            col_total += 1
            if tid < len(c_probs_per_table):
                c_probs = c_probs_per_table[tid]
                topk_cids = np.argsort(-np.array(c_probs), kind="stable")[:topk_column_num].tolist()
                if all(c in topk_cids for c in used_cids):
                    col_hits += 1

    num_examples = len(table_pred_probs_list)
    table_cov = table_hits / num_examples if num_examples > 0 else 0
    column_cov = col_hits / col_total if col_total > 0 else 0
    return table_cov, column_cov


def parse_option():
    parser = argparse.ArgumentParser(
        "command line arguments for fine-tuning RAT-SQL schema item classifier.")

    parser.add_argument('--batch_size', type=int, default=2)
    parser.add_argument('--gradient_descent_step', type=int, default=8,
                        help='effective batch = batch_size * gradient_descent_step')
    parser.add_argument('--device', type=str, default="0")
    parser.add_argument('--learning_rate', type=float, default=3e-6,
                        help='learning rate for PLM encoder.')
    parser.add_argument('--rat_learning_rate', type=float, default=3e-5,
                        help='learning rate for RAT layers + classifier heads.')
    parser.add_argument('--gamma', type=float, default=2.0)
    parser.add_argument('--alpha', type=float, default=0.75)
    parser.add_argument('--epochs', type=int, default=128)
    parser.add_argument('--patience', type=int, default=16)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--save_path', type=str,
                        default="models/ratsql_schema_item_classifier")
    parser.add_argument('--tensorboard_save_path', type=str, default=None)
    parser.add_argument('--train_filepath', type=str,
                        default="data/preprocessed_data/preprocessed_train_spider_natsql.json")
    parser.add_argument('--dev_filepath', type=str,
                        default="data/preprocessed_data/preprocessed_dev_natsql.json")
    parser.add_argument('--output_filepath', type=str,
                        default="data/preprocessed_data/dataset_with_pred_probs.json")
    parser.add_argument('--model_name_or_path', type=str, default="roberta-large")
    parser.add_argument('--use_contents', action='store_true')
    parser.add_argument('--add_fk_info', action='store_true')
    parser.add_argument('--mode', type=str, default="train")
    parser.add_argument('--num_rat_layers', type=int, default=8)
    parser.add_argument('--num_rat_heads', type=int, default=8)
    parser.add_argument('--use_fp16', action='store_true')
    parser.add_argument('--gradient_checkpointing', action='store_true')
    parser.add_argument('--topk_table_num', type=int, default=4,
                        help='top-k tables for coverage metric during training.')
    parser.add_argument('--topk_column_num', type=int, default=5,
                        help='top-k columns for coverage metric during training.')
    parser.add_argument('--coverage_weight', type=float, default=0.0,
                        help='weight for coverage in checkpoint score (0=AUC only).')
    parser.add_argument('--align_output_path', type=str, default=None,
                        help='path to save alignment scores JSON (eval/test mode).')

    opt = parser.parse_args()
    return opt


class RATSQLClassifierDataset(ColumnAndTableClassifierDataset):
    """Extends ColumnAndTableClassifierDataset to also load raw data for building RAT desc."""

    def __init__(self, dir_, use_contents=True, add_fk_info=True):
        super().__init__(dir_=dir_, use_contents=use_contents, add_fk_info=add_fk_info)
        # Also store the raw data for building RAT-SQL desc dicts
        with open(dir_, 'r', encoding='utf-8') as f:
            self.raw_dataset = json.load(f)

    def __getitem__(self, index):
        base = super().__getitem__(index)
        # Append raw data as 6th element
        return base + (self.raw_dataset[index],)


def prepare_batch_inputs_and_labels(batch, tokenizer):
    """Same as schema_item_classifier.py but also builds RAT desc dicts."""
    batch_size = len(batch)

    batch_questions = [data[0] for data in batch]
    batch_table_names = [data[1] for data in batch]
    batch_table_labels = [data[2] for data in batch]
    batch_column_infos = [data[3] for data in batch]
    batch_column_labels = [data[4] for data in batch]
    batch_raw_data = [data[5] for data in batch]

    batch_input_tokens = []
    batch_column_info_ids, batch_table_name_ids = [], []
    batch_column_number_in_each_table = []

    for batch_id in range(batch_size):
        input_tokens = [batch_questions[batch_id]]
        table_names_in_one_db = batch_table_names[batch_id]
        column_infos_in_one_db = batch_column_infos[batch_id]

        batch_column_number_in_each_table.append(
            [len(col_infos) for col_infos in column_infos_in_one_db])

        column_info_ids, table_name_ids = [], []
        for table_id, table_name in enumerate(table_names_in_one_db):
            input_tokens.append("|")
            input_tokens.append(table_name)
            table_name_ids.append(len(input_tokens) - 1)
            input_tokens.append(":")
            for column_info in column_infos_in_one_db[table_id]:
                input_tokens.append(column_info)
                column_info_ids.append(len(input_tokens) - 1)
                input_tokens.append(",")
            input_tokens = input_tokens[:-1]

        batch_input_tokens.append(input_tokens)
        batch_column_info_ids.append(column_info_ids)
        batch_table_name_ids.append(table_name_ids)

    tokenized_inputs = tokenizer(
        batch_input_tokens,
        return_tensors="pt",
        is_split_into_words=True,
        padding="max_length",
        max_length=512,
        truncation=True
    )

    # Align token ids after tokenization (same logic as schema_item_classifier.py)
    batch_aligned_question_ids = []
    batch_aligned_column_info_ids, batch_aligned_table_name_ids = [], []
    batch_aligned_table_labels, batch_aligned_column_labels = [], []

    for batch_id in range(batch_size):
        word_ids = tokenized_inputs.word_ids(batch_index=batch_id)
        aligned_question_ids, aligned_table_name_ids, aligned_column_info_ids = [], [], []
        aligned_table_labels, aligned_column_labels = [], []

        for token_id, word_id in enumerate(word_ids):
            if word_id == 0:
                aligned_question_ids.append(token_id)

        for t_id, table_name_id in enumerate(batch_table_name_ids[batch_id]):
            temp_list = []
            for token_id, word_id in enumerate(word_ids):
                if table_name_id == word_id:
                    temp_list.append(token_id)
            if len(temp_list) != 0:
                aligned_table_name_ids.append(temp_list)
                aligned_table_labels.append(batch_table_labels[batch_id][t_id])

        for c_id, column_id in enumerate(batch_column_info_ids[batch_id]):
            temp_list = []
            for token_id, word_id in enumerate(word_ids):
                if column_id == word_id:
                    temp_list.append(token_id)
            if len(temp_list) != 0:
                aligned_column_info_ids.append(temp_list)
                aligned_column_labels.append(batch_column_labels[batch_id][c_id])

        batch_aligned_question_ids.append(aligned_question_ids)
        batch_aligned_table_name_ids.append(aligned_table_name_ids)
        batch_aligned_column_info_ids.append(aligned_column_info_ids)
        batch_aligned_table_labels.append(aligned_table_labels)
        batch_aligned_column_labels.append(aligned_column_labels)

    # Update column number in each table for truncated items
    for batch_id in range(batch_size):
        if len(batch_column_number_in_each_table[batch_id]) > len(batch_aligned_table_labels[batch_id]):
            batch_column_number_in_each_table[batch_id] = \
                batch_column_number_in_each_table[batch_id][:len(batch_aligned_table_labels[batch_id])]
        if sum(batch_column_number_in_each_table[batch_id]) > len(batch_aligned_column_labels[batch_id]):
            truncated = sum(batch_column_number_in_each_table[batch_id]) - len(batch_aligned_column_labels[batch_id])
            batch_column_number_in_each_table[batch_id][-1] -= truncated

    # Build RAT-SQL desc dicts
    batch_desc = []
    for batch_id in range(batch_size):
        question_tokens = tokenize_question(batch_questions[batch_id])
        desc, _, _ = build_rat_desc(batch_raw_data[batch_id], question_tokens)
        batch_desc.append(desc)

    encoder_input_ids = tokenized_inputs["input_ids"]
    encoder_input_attention_mask = tokenized_inputs["attention_mask"]
    batch_aligned_column_labels = [torch.LongTensor(cl) for cl in batch_aligned_column_labels]
    batch_aligned_table_labels = [torch.LongTensor(tl) for tl in batch_aligned_table_labels]

    if torch.cuda.is_available():
        encoder_input_ids = encoder_input_ids.cuda()
        encoder_input_attention_mask = encoder_input_attention_mask.cuda()
        batch_aligned_column_labels = [cl.cuda() for cl in batch_aligned_column_labels]
        batch_aligned_table_labels = [tl.cuda() for tl in batch_aligned_table_labels]

    return encoder_input_ids, encoder_input_attention_mask, \
        batch_aligned_column_labels, batch_aligned_table_labels, \
        batch_aligned_question_ids, batch_aligned_column_info_ids, \
        batch_aligned_table_name_ids, batch_column_number_in_each_table, \
        batch_desc


def _train(opt):
    print(opt)
    set_seed(opt.seed)
    patience = opt.patience if opt.patience > 0 else float('inf')

    if opt.tensorboard_save_path is not None:
        writer = SummaryWriter(opt.tensorboard_save_path)
    else:
        writer = None

    os.environ["CUDA_VISIBLE_DEVICES"] = opt.device

    tokenizer_class = XLMRobertaTokenizerFast if "xlm" in opt.model_name_or_path else RobertaTokenizerFast
    tokenizer = tokenizer_class.from_pretrained(opt.model_name_or_path, add_prefix_space=True)
    tokenizer.add_tokens(AddedToken("[FK]"))

    train_dataset = RATSQLClassifierDataset(
        dir_=opt.train_filepath, use_contents=opt.use_contents, add_fk_info=opt.add_fk_info)
    train_dataloder = DataLoader(
        train_dataset, batch_size=opt.batch_size, shuffle=True, collate_fn=lambda x: x)

    dev_dataset = RATSQLClassifierDataset(
        dir_=opt.dev_filepath, use_contents=opt.use_contents, add_fk_info=opt.add_fk_info)
    dev_dataloder = DataLoader(
        dev_dataset, batch_size=opt.batch_size, shuffle=False, collate_fn=lambda x: x)

    model = RATSQLSchemaRanker(
        model_name_or_path=opt.model_name_or_path,
        vocab_size=len(tokenizer),
        mode=opt.mode,
        num_rat_layers=opt.num_rat_layers,
        num_heads=opt.num_rat_heads,
    )

    # Enable gradient checkpointing for memory efficiency
    if opt.gradient_checkpointing:
        model.plm_encoder.gradient_checkpointing_enable()

    if torch.cuda.is_available():
        model = model.cuda()

    # Differential learning rates
    plm_params = list(model.plm_encoder.parameters())
    plm_param_ids = set(id(p) for p in plm_params)
    rat_params = [p for p in model.parameters() if id(p) not in plm_param_ids]

    optimizer = optim.AdamW([
        {"params": plm_params, "lr": opt.learning_rate},
        {"params": rat_params, "lr": opt.rat_learning_rate},
    ])

    num_warmup_steps = int(0.1 * opt.epochs * len(train_dataset) / opt.batch_size)
    num_training_steps = int(opt.epochs * len(train_dataset) / opt.batch_size)
    num_checkpoint_steps = int(1.42857 * len(train_dataset) / opt.batch_size)

    scheduler = transformers.get_cosine_schedule_with_warmup(
        optimizer, num_warmup_steps=num_warmup_steps,
        num_training_steps=num_training_steps)

    scaler = torch.cuda.amp.GradScaler(enabled=opt.use_fp16)

    best_score, early_stop_step, train_step = 0, 0, 0
    encoder_loss_func = ClassifierLoss(alpha=opt.alpha, gamma=opt.gamma)

    for epoch in range(opt.epochs):
        print(f"This is epoch {epoch+1}.")
        for batch in train_dataloder:
            model.train()
            train_step += 1

            encoder_input_ids, encoder_input_attention_mask, \
                batch_column_labels, batch_table_labels, batch_aligned_question_ids, \
                batch_aligned_column_info_ids, batch_aligned_table_name_ids, \
                batch_column_number_in_each_table, batch_desc = \
                prepare_batch_inputs_and_labels(batch, tokenizer)

            with torch.cuda.amp.autocast(enabled=opt.use_fp16):
                model_outputs = model(
                    encoder_input_ids, encoder_input_attention_mask,
                    batch_aligned_question_ids, batch_aligned_column_info_ids,
                    batch_aligned_table_name_ids, batch_column_number_in_each_table,
                    batch_desc=batch_desc)

                loss = encoder_loss_func.compute_loss(
                    model_outputs["batch_table_name_cls_logits"],
                    batch_table_labels,
                    model_outputs["batch_column_info_cls_logits"],
                    batch_column_labels)

            scaler.scale(loss).backward()

            if scheduler is not None:
                scheduler.step()

            if writer is not None:
                writer.add_scalar('train loss', loss.item(), train_step)
                writer.add_scalar('train lr', optimizer.state_dict()['param_groups'][0]['lr'], train_step)

            if train_step % opt.gradient_descent_step == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()

            if train_step % num_checkpoint_steps == 0:
                print(f"At {train_step} training step, start an evaluation.")
                model.eval()

                table_labels_for_auc, column_labels_for_auc = [], []
                table_pred_probs_for_auc, column_pred_probs_for_auc = [], []
                # Per-example structured probs/labels for coverage metric
                cov_table_probs, cov_column_probs = [], []
                cov_table_labels, cov_column_labels = [], []

                for dev_batch in dev_dataloder:
                    encoder_input_ids, encoder_input_attention_mask, \
                        batch_column_labels, batch_table_labels, batch_aligned_question_ids, \
                        batch_aligned_column_info_ids, batch_aligned_table_name_ids, \
                        batch_column_number_in_each_table, batch_desc = \
                        prepare_batch_inputs_and_labels(dev_batch, tokenizer)

                    with torch.no_grad():
                        model_outputs = model(
                            encoder_input_ids, encoder_input_attention_mask,
                            batch_aligned_question_ids, batch_aligned_column_info_ids,
                            batch_aligned_table_name_ids, batch_column_number_in_each_table,
                            batch_desc=batch_desc)

                    for batch_id, table_logits in enumerate(model_outputs["batch_table_name_cls_logits"]):
                        table_pred_probs = torch.nn.functional.softmax(table_logits, dim=1)
                        table_pred_probs_for_auc.extend(table_pred_probs[:, 1].cpu().tolist())
                        table_labels_for_auc.extend(batch_table_labels[batch_id].cpu().tolist())
                        cov_table_probs.append(table_pred_probs[:, 1].cpu().tolist())
                        cov_table_labels.append(batch_table_labels[batch_id].cpu().tolist())

                    for batch_id, column_logits in enumerate(model_outputs["batch_column_info_cls_logits"]):
                        column_pred_probs = torch.nn.functional.softmax(column_logits, dim=1)
                        column_pred_probs_for_auc.extend(column_pred_probs[:, 1].cpu().tolist())
                        column_labels_for_auc.extend(batch_column_labels[batch_id].cpu().tolist())
                        # Split column probs and labels by table (using truncated counts)
                        cnet = batch_column_number_in_each_table[batch_id]
                        flat_probs = column_pred_probs[:, 1].cpu().tolist()
                        flat_labels = batch_column_labels[batch_id].cpu().tolist()
                        offset = 0
                        per_table_probs = []
                        per_table_labels = []
                        for cnt in cnet:
                            per_table_probs.append(flat_probs[offset:offset + cnt])
                            per_table_labels.append(flat_labels[offset:offset + cnt])
                            offset += cnt
                        cov_column_probs.append(per_table_probs)
                        cov_column_labels.append(per_table_labels)

                table_auc = auc_metric(table_labels_for_auc, table_pred_probs_for_auc)
                column_auc = auc_metric(column_labels_for_auc, column_pred_probs_for_auc)
                print("table AUC:", table_auc)
                print("column AUC:", column_auc)

                table_cov, column_cov = compute_topk_coverage(
                    cov_table_probs, cov_column_probs,
                    cov_table_labels, cov_column_labels,
                    opt.topk_table_num, opt.topk_column_num)
                print(f"table top-{opt.topk_table_num} coverage: {table_cov:.4f}")
                print(f"column top-{opt.topk_column_num} coverage: {column_cov:.4f}")

                if writer is not None:
                    writer.add_scalar('table AUC', table_auc, train_step / num_checkpoint_steps)
                    writer.add_scalar('column AUC', column_auc, train_step / num_checkpoint_steps)
                    writer.add_scalar('table coverage', table_cov, train_step / num_checkpoint_steps)
                    writer.add_scalar('column coverage', column_cov, train_step / num_checkpoint_steps)

                total_auc_score = table_auc + column_auc
                coverage_score = table_cov + column_cov
                combined_score = (1 - opt.coverage_weight) * total_auc_score + \
                    opt.coverage_weight * coverage_score
                print("total auc:", total_auc_score)
                print("coverage score:", coverage_score)
                print("combined score:", combined_score)
                if combined_score >= best_score:
                    best_score = combined_score
                    os.makedirs(opt.save_path, exist_ok=True)
                    torch.save(model.state_dict(), opt.save_path + "/dense_classifier.pt")
                    model.plm_encoder.config.save_pretrained(save_directory=opt.save_path)
                    tokenizer.save_pretrained(save_directory=opt.save_path)
                    early_stop_step = 0
                else:
                    early_stop_step += 1

                print("early_stop_step:", early_stop_step)

            if early_stop_step >= patience:
                break

        if early_stop_step >= patience:
            print("Classifier training process triggers early stopping.")
            break

    print("best auc score:", best_score)

def _test(opt):
    set_seed(opt.seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = opt.device

    tokenizer_class = XLMRobertaTokenizerFast if "xlm" in opt.model_name_or_path else RobertaTokenizerFast
    tokenizer = tokenizer_class.from_pretrained(opt.save_path, add_prefix_space=True)

    dataset = RATSQLClassifierDataset(
        dir_=opt.dev_filepath, use_contents=opt.use_contents, add_fk_info=opt.add_fk_info)
    dataloder = DataLoader(
        dataset, batch_size=opt.batch_size, shuffle=False, collate_fn=lambda x: x)

    model = RATSQLSchemaRanker(
        model_name_or_path=opt.save_path,
        vocab_size=len(tokenizer),
        mode=opt.mode,
        num_rat_layers=opt.num_rat_layers,
        num_heads=opt.num_rat_heads,
    )

    model.load_state_dict(torch.load(opt.save_path + "/dense_classifier.pt", map_location=torch.device('cpu')))
    if torch.cuda.is_available():
        model = model.cuda()
    model.eval()

    table_labels_for_auc, column_labels_for_auc = [], []
    table_pred_probs_for_auc, column_pred_probs_for_auc = [], []
    returned_table_pred_probs, returned_column_pred_probs = [], []
    returned_align_data = []

    for batch in tqdm(dataloder):
        encoder_input_ids, encoder_input_attention_mask, \
            batch_column_labels, batch_table_labels, batch_aligned_question_ids, \
            batch_aligned_column_info_ids, batch_aligned_table_name_ids, \
            batch_column_number_in_each_table, batch_desc = \
            prepare_batch_inputs_and_labels(batch, tokenizer)

        with torch.no_grad():
            model_outputs = model(
                encoder_input_ids, encoder_input_attention_mask,
                batch_aligned_question_ids, batch_aligned_column_info_ids,
                batch_aligned_table_name_ids, batch_column_number_in_each_table,
                batch_desc=batch_desc)

        for batch_id, table_logits in enumerate(model_outputs["batch_table_name_cls_logits"]):
            table_pred_probs = torch.nn.functional.softmax(table_logits, dim=1)
            returned_table_pred_probs.append(table_pred_probs[:, 1].cpu().tolist())
            table_pred_probs_for_auc.extend(table_pred_probs[:, 1].cpu().tolist())
            table_labels_for_auc.extend(batch_table_labels[batch_id].cpu().tolist())

        for batch_id, column_logits in enumerate(model_outputs["batch_column_info_cls_logits"]):
            column_number_in_each_table = batch_column_number_in_each_table[batch_id]
            column_pred_probs = torch.nn.functional.softmax(column_logits, dim=1)
            returned_column_pred_probs.append([
                column_pred_probs[:, 1].cpu().tolist()[
                    sum(column_number_in_each_table[:tid]):sum(column_number_in_each_table[:tid+1])]
                for tid in range(len(column_number_in_each_table))])
            column_pred_probs_for_auc.extend(column_pred_probs[:, 1].cpu().tolist())
            column_labels_for_auc.extend(batch_column_labels[batch_id].cpu().tolist())

        # Extract alignment matrices for downstream slot filling
        if opt.align_output_path is not None:
            for batch_id in range(len(batch)):
                m2c = model_outputs["batch_m2c_align_mats"][batch_id]
                m2t = model_outputs["batch_m2t_align_mats"][batch_id]
                q_len = len(batch_aligned_question_ids[batch_id])
                q_to_c = m2c[:q_len, :].sum(dim=0).cpu().tolist()
                q_to_t = m2t[:q_len, :].sum(dim=0).cpu().tolist()
                returned_align_data.append({
                    "column_align": q_to_c,
                    "table_align": q_to_t
                })

    if opt.mode == "eval":
        table_auc = auc_metric(table_labels_for_auc, table_pred_probs_for_auc)
        column_auc = auc_metric(column_labels_for_auc, column_pred_probs_for_auc)
        print("table auc:", table_auc)
        print("column auc:", column_auc)
        print("total auc:", table_auc + column_auc)

    return returned_table_pred_probs, returned_column_pred_probs, returned_align_data

if __name__ == "__main__":
    opt = parse_option()
    if opt.mode == "train":
        _train(opt)
    elif opt.mode in ["eval", "test"]:
        total_table_pred_probs, total_column_pred_probs, total_align_data = _test(opt)

        with open(opt.dev_filepath, "r") as f:
            dataset = json.load(f)

        truncated_data_info = []
        for data_id, data in enumerate(dataset):
            table_num = len(data["table_labels"])
            if table_num == len(total_table_pred_probs[data_id]):
                table_pred_probs = total_table_pred_probs[data_id]
            else:
                table_pred_probs = total_table_pred_probs[data_id] + \
                    [-1 for _ in range(table_num - len(total_table_pred_probs[data_id]))]

            truncated_table_ids = []
            column_pred_probs = []
            for table_id in range(table_num):
                if table_id >= len(total_column_pred_probs[data_id]):
                    truncated_table_ids.append(table_id)
                    column_pred_probs.append([-1 for _ in range(len(data["column_labels"][table_id]))])
                    continue
                if len(total_column_pred_probs[data_id][table_id]) == len(data["column_labels"][table_id]):
                    column_pred_probs.append(total_column_pred_probs[data_id][table_id])
                else:
                    truncated_table_ids.append(table_id)
                    truncated_column_num = len(data["column_labels"][table_id]) - \
                        len(total_column_pred_probs[data_id][table_id])
                    column_pred_probs.append(
                        total_column_pred_probs[data_id][table_id] + [-1 for _ in range(truncated_column_num)])

            data["column_pred_probs"] = column_pred_probs
            data["table_pred_probs"] = table_pred_probs

            if len(truncated_table_ids) > 0:
                truncated_data_info.append([data_id, truncated_table_ids])

        # Handle truncated tables/columns (same logic as schema_item_classifier.py)
        while len(truncated_data_info) != 0:
            truncated_dataset = []
            for truncated_data_id, truncated_table_ids in truncated_data_info:
                print(dataset[truncated_data_id]["question"])
                truncated_data = deepcopy(dataset[truncated_data_id])
                truncated_data["db_schema"] = [truncated_data["db_schema"][tid] for tid in truncated_table_ids]
                truncated_data["table_labels"] = [truncated_data["table_labels"][tid] for tid in truncated_table_ids]
                truncated_data["column_labels"] = [truncated_data["column_labels"][tid] for tid in truncated_table_ids]
                truncated_data["table_pred_probs"] = [truncated_data["table_pred_probs"][tid] for tid in truncated_table_ids]
                truncated_data["column_pred_probs"] = [truncated_data["column_pred_probs"][tid] for tid in truncated_table_ids]
                truncated_dataset.append(truncated_data)

            with open("./data/preprocessed_data/truncated_dataset.json", "w") as f:
                f.write(json.dumps(truncated_dataset, indent=2, ensure_ascii=False))

            opt.dev_filepath = "./data/preprocessed_data/truncated_dataset.json"
            total_table_pred_probs, total_column_pred_probs, trunc_align_data = _test(opt)

            for data_id, data in enumerate(truncated_dataset):
                table_num = len(data["table_labels"])
                if table_num == len(total_table_pred_probs[data_id]):
                    table_pred_probs = total_table_pred_probs[data_id]
                else:
                    table_pred_probs = total_table_pred_probs[data_id] + \
                        [-1 for _ in range(table_num - len(total_table_pred_probs[data_id]))]

                column_pred_probs = []
                for table_id in range(table_num):
                    if table_id >= len(total_column_pred_probs[data_id]):
                        column_pred_probs.append([-1 for _ in range(len(data["column_labels"][table_id]))])
                        continue
                    if len(total_column_pred_probs[data_id][table_id]) == len(data["column_labels"][table_id]):
                        column_pred_probs.append(total_column_pred_probs[data_id][table_id])
                    else:
                        truncated_column_num = len(data["column_labels"][table_id]) - \
                            len(total_column_pred_probs[data_id][table_id])
                        column_pred_probs.append(
                            total_column_pred_probs[data_id][table_id] + [-1 for _ in range(truncated_column_num)])

                truncated_data_id = truncated_data_info[data_id][0]
                truncated_table_ids = truncated_data_info[data_id][1]
                for idx, truncated_table_id in enumerate(truncated_table_ids):
                    dataset[truncated_data_id]["table_pred_probs"][truncated_table_id] = table_pred_probs[idx]
                    dataset[truncated_data_id]["column_pred_probs"][truncated_table_id] = column_pred_probs[idx]

                # Merge rerun alignment scores into the original alignment entry
                if opt.align_output_path is not None and data_id < len(trunc_align_data):
                    orig_align = total_align_data[truncated_data_id]
                    rerun_align = trunc_align_data[data_id]
                    # The rerun processes only the truncated tables; map their
                    # alignment scores back to the original flat positions.
                    rerun_tab = rerun_align.get("table_align", [])
                    rerun_col = rerun_align.get("column_align", [])
                    for idx, tid in enumerate(truncated_table_ids):
                        if idx < len(rerun_tab):
                            # Extend table_align if the original was shorter
                            while tid >= len(orig_align["table_align"]):
                                orig_align["table_align"].append(0.0)
                            orig_align["table_align"][tid] = rerun_tab[idx]
                    # Map rerun column scores back to original flat column offsets
                    rerun_col_offset = 0
                    for idx, tid in enumerate(truncated_table_ids):
                        num_cols = len(data["column_labels"][idx])
                        orig_col_offset = sum(
                            len(dataset[truncated_data_id]["column_labels"][t])
                            for t in range(tid)
                        )
                        for c in range(num_cols):
                            if rerun_col_offset + c < len(rerun_col):
                                flat_id = orig_col_offset + c
                                while flat_id >= len(orig_align["column_align"]):
                                    orig_align["column_align"].append(0.0)
                                orig_align["column_align"][flat_id] = rerun_col[rerun_col_offset + c]
                        rerun_col_offset += num_cols

            truncated_data_info = []
            for data_id, data in enumerate(dataset):
                table_num = len(data["table_labels"])
                truncated_table_ids = []
                for table_id in range(table_num):
                    if data["table_pred_probs"][table_id] == -1:
                        truncated_table_ids.append(table_id)
                    if data["table_pred_probs"][table_id] != -1 and -1 in data["column_pred_probs"][table_id]:
                        truncated_table_ids.append(table_id)
                if len(truncated_table_ids) > 0:
                    truncated_data_info.append([data_id, truncated_table_ids])

            os.remove("./data/preprocessed_data/truncated_dataset.json")

        with open(opt.output_filepath, "w") as f:
            f.write(json.dumps(dataset, indent=2, ensure_ascii=False))

        # Save alignment data if requested (includes merged scores from
        # truncation reruns for long-schema examples)
        if opt.align_output_path is not None and len(total_align_data) > 0:
            with open(opt.align_output_path, "w") as f:
                json.dump(total_align_data, f)
