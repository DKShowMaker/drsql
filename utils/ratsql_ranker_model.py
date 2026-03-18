"""
Hybrid RAT-SQL Schema Ranker: RoBERTa-large + RelationalTransformerUpdate.
Replaces RESDSQL's MyClassifier (Stage 1) with relation-aware encoding.
Output format matches MyClassifier for drop-in compatibility.
"""

import torch
import torch.nn as nn
import numpy as np

from transformers import AutoConfig, RobertaModel, XLMRobertaModel
from utils.rat_encoder import RelationalTransformerUpdate
from utils.ratsql_preprocess import build_rat_desc


class RATSQLSchemaRanker(nn.Module):
    def __init__(
        self,
        model_name_or_path,
        vocab_size,
        mode,
        num_rat_layers=8,
        num_heads=8,
        rat_dropout=0.1,
    ):
        super(RATSQLSchemaRanker, self).__init__()
        model_class = XLMRobertaModel if "xlm" in model_name_or_path else RobertaModel
        if mode in ["eval", "test"]:
            config = AutoConfig.from_pretrained(model_name_or_path)
            self.plm_encoder = model_class(config)
        elif mode == "train":
            self.plm_encoder = model_class.from_pretrained(model_name_or_path)
            self.plm_encoder.resize_token_embeddings(vocab_size)
        else:
            raise ValueError()

        hidden_size = self.plm_encoder.config.hidden_size  # 1024 for roberta-large

        # RAT-SQL relational transformer layers
        self.rat_encoder = RelationalTransformerUpdate(
            num_layers=num_rat_layers,
            num_heads=num_heads,
            hidden_size=hidden_size,
            dropout=rat_dropout,
            sc_link=True,
            cv_link=True,
        )

        # Column BiLSTM pooling (same as MyClassifier)
        self.column_info_bilstm = nn.LSTM(
            input_size=hidden_size, hidden_size=hidden_size // 2,
            num_layers=2, dropout=0, bidirectional=True)
        self.column_info_linear_after_pooling = nn.Linear(hidden_size, hidden_size)

        # Table BiLSTM pooling (same as MyClassifier)
        self.table_name_bilstm = nn.LSTM(
            input_size=hidden_size, hidden_size=hidden_size // 2,
            num_layers=2, dropout=0, bidirectional=True)
        self.table_name_linear_after_pooling = nn.Linear(hidden_size, hidden_size)

        # Table-column cross-attention (same as MyClassifier)
        self.table_column_cross_attention_layer = nn.MultiheadAttention(
            embed_dim=hidden_size, num_heads=8)

        # Classification heads
        self.table_name_cls_head_linear1 = nn.Linear(hidden_size, 256)
        self.table_name_cls_head_linear2 = nn.Linear(256, 2)
        self.column_info_cls_head_linear1 = nn.Linear(hidden_size, 256)
        self.column_info_cls_head_linear2 = nn.Linear(256, 2)

        self.leakyrelu = nn.LeakyReLU()
        self.dropout = nn.Dropout(p=0.2)

    def table_column_cross_attention(
        self, table_name_embeddings_in_one_db,
        column_info_embeddings_in_one_db, column_number_in_each_table
    ):
        table_num = table_name_embeddings_in_one_db.shape[0]
        table_name_embedding_attn_list = []
        for table_id in range(table_num):
            table_name_embedding = table_name_embeddings_in_one_db[[table_id], :]
            start = sum(column_number_in_each_table[:table_id])
            end = sum(column_number_in_each_table[:table_id + 1])
            column_info_embeddings_in_one_table = column_info_embeddings_in_one_db[start:end, :]
            table_name_embedding_attn, _ = self.table_column_cross_attention_layer(
                table_name_embedding, column_info_embeddings_in_one_table,
                column_info_embeddings_in_one_table)
            table_name_embedding_attn_list.append(table_name_embedding_attn)
        table_name_embeddings_in_one_db = table_name_embeddings_in_one_db + \
            torch.cat(table_name_embedding_attn_list, dim=0)
        table_name_embeddings_in_one_db = torch.nn.functional.normalize(
            table_name_embeddings_in_one_db, p=2.0, dim=1)
        return table_name_embeddings_in_one_db

    def _pool_and_classify(
        self, sequence_embeddings, batch_aligned_question_ids,
        aligned_column_info_ids, aligned_table_name_ids,
        column_number_in_each_table, desc
    ):
        """Process a single example: pool embeddings, run RAT, classify."""
        hidden_size = sequence_embeddings.shape[-1]

        # Pool question token embeddings (mean pool)
        question_token_embeddings = sequence_embeddings[batch_aligned_question_ids, :]
        # q_enc shape: (q_len, 1, hidden_size)
        q_enc = question_token_embeddings.unsqueeze(1)

        # Pool column embeddings via BiLSTM
        column_info_embedding_list = []
        for column_info_ids in aligned_column_info_ids:
            col_embs = sequence_embeddings[column_info_ids, :]
            _, (h_c, _) = self.column_info_bilstm(col_embs)
            col_emb = h_c[-2:, :].view(1, hidden_size)
            column_info_embedding_list.append(col_emb)
        column_info_embeddings = torch.cat(column_info_embedding_list, dim=0)
        column_info_embeddings = self.leakyrelu(
            self.column_info_linear_after_pooling(column_info_embeddings))
        # c_enc shape: (num_cols, 1, hidden_size)
        c_enc = column_info_embeddings.unsqueeze(1)

        # Pool table embeddings via BiLSTM
        table_name_embedding_list = []
        for table_name_ids in aligned_table_name_ids:
            tab_embs = sequence_embeddings[table_name_ids, :]
            _, (h_t, _) = self.table_name_bilstm(tab_embs)
            tab_emb = h_t[-2:, :].view(1, hidden_size)
            table_name_embedding_list.append(tab_emb)
        table_name_embeddings = torch.cat(table_name_embedding_list, dim=0)
        table_name_embeddings = self.leakyrelu(
            self.table_name_linear_after_pooling(table_name_embeddings))
        # t_enc shape: (num_tables, 1, hidden_size)
        t_enc = table_name_embeddings.unsqueeze(1)

        # Column boundaries: each column is a single pooled vector
        c_boundaries = list(range(len(aligned_column_info_ids) + 1))
        t_boundaries = list(range(len(aligned_table_name_ids) + 1))

        # Run RAT-SQL relational transformer
        q_enc_new, c_enc_new, t_enc_new, (m2c_align_mat, m2t_align_mat) = \
            self.rat_encoder.forward_unbatched(
                desc, q_enc, c_enc, c_boundaries, t_enc, t_boundaries)

        # Squeeze back: (1, num_items, hidden_size) -> (num_items, hidden_size)
        column_info_embeddings = c_enc_new.squeeze(0)
        table_name_embeddings = t_enc_new.squeeze(0)

        # Table-column cross-attention (same as MyClassifier)
        table_name_embeddings = self.table_column_cross_attention(
            table_name_embeddings, column_info_embeddings, column_number_in_each_table)

        # Table classification
        t_cls = self.table_name_cls_head_linear1(table_name_embeddings)
        t_cls = self.dropout(self.leakyrelu(t_cls))
        table_cls_logits = self.table_name_cls_head_linear2(t_cls)

        # Column classification
        c_cls = self.column_info_cls_head_linear1(column_info_embeddings)
        c_cls = self.dropout(self.leakyrelu(c_cls))
        column_cls_logits = self.column_info_cls_head_linear2(c_cls)

        return table_cls_logits, column_cls_logits, m2c_align_mat, m2t_align_mat

    def forward(
        self,
        encoder_input_ids,
        encoder_attention_mask,
        batch_aligned_question_ids,
        batch_aligned_column_info_ids,
        batch_aligned_table_name_ids,
        batch_column_number_in_each_table,
        batch_desc=None,
    ):
        batch_size = encoder_input_ids.shape[0]

        encoder_output = self.plm_encoder(
            input_ids=encoder_input_ids,
            attention_mask=encoder_attention_mask,
            return_dict=True
        )

        batch_table_name_cls_logits = []
        batch_column_info_cls_logits = []
        batch_m2c_align_mats = []
        batch_m2t_align_mats = []

        for batch_id in range(batch_size):
            sequence_embeddings = encoder_output["last_hidden_state"][batch_id, :, :]
            desc = batch_desc[batch_id] if batch_desc is not None else \
                {"sc_link": {"q_col_match": {}, "q_tab_match": {}},
                 "cv_link": {"num_date_match": {}, "cell_match": {}},
                 "foreign_keys": {}, "foreign_keys_tables": {},
                 "primary_keys": set(), "column_to_table": {}}

            table_cls_logits, column_cls_logits, m2c, m2t = self._pool_and_classify(
                sequence_embeddings,
                batch_aligned_question_ids[batch_id],
                batch_aligned_column_info_ids[batch_id],
                batch_aligned_table_name_ids[batch_id],
                batch_column_number_in_each_table[batch_id],
                desc)

            batch_table_name_cls_logits.append(table_cls_logits)
            batch_column_info_cls_logits.append(column_cls_logits)
            batch_m2c_align_mats.append(m2c)
            batch_m2t_align_mats.append(m2t)

        return {
            "batch_table_name_cls_logits": batch_table_name_cls_logits,
            "batch_column_info_cls_logits": batch_column_info_cls_logits,
            "batch_m2c_align_mats": batch_m2c_align_mats,
            "batch_m2t_align_mats": batch_m2t_align_mats,
        }
