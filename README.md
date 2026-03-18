# DRSQL: RAT-SQL Enhanced Schema Ranking for Text-to-SQL

DRSQL extends [RESDSQL](https://arxiv.org/abs/2302.05965) (AAAI 2023) by replacing the flat RoBERTa cross-encoder with a **RAT-SQL relational transformer encoder** for schema item classification. The T5 decoder stage is shared unchanged.

## What's Different from RESDSQL

| | RESDSQL | DRSQL |
|---|---------|-------|
| Stage 1 encoder | RoBERTa-large (flat attention) | RoBERTa-large + RAT-SQL relational transformer |
| Schema linking | Implicit (learned from data) | Explicit 51 relation types (FK, PK, table membership, n-gram matching, cell value linking) |
| Checkpoint selection | AUC only | Combined AUC + top-k coverage |
| Post-processing | String similarity slot filling | Alignment-based slot filling (with string similarity fallback) |
| Question tokenization | Whitespace `.split()` | Regex-based (punctuation-aware) |
| Top-k cutoffs | 4 tables, 5 columns | 6 tables, 8 columns |
| Target formats | SQL, NatSQL | SQL, NatSQL (both wired) |

## Architecture

```
Question + Full Schema + DB Metadata (FK, PK, cell values)
        │
        ▼
┌─────────────────────────────────────────────┐
│  RoBERTa-large                              │
│  ↓                                          │
│  BiLSTM pooling → column/table embeddings   │
│  ↓                                          │
│  RAT-SQL Relational Transformer (8 layers)  │
│  • 51 relation types                        │
│  • Schema linking + cell value linking       │
│  • FK/PK/table membership relations         │
│  ↓                                          │
│  Classification heads → table/column probs  │
│  Alignment matrices (m2c, m2t)              │
└─────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────┐
│  Top-k Selection (k₁=6 tables, k₂=8 cols)  │
│  Ranked schema → text sequence              │
│  Alignment scores → tc_original-keyed dict  │
└─────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────┐
│  T5-large (unchanged from RESDSQL)          │
│  Input: "question | table : col1, col2 ..." │
│  Output: "skeleton | natsql/sql"            │
└─────────────────────────────────────────────┘
        │
        ▼
┌─────────────────────────────────────────────┐
│  Alignment-based slot filling               │
│  Fixes wrong table.column using attention   │
│  scores from RAT encoder                    │
└─────────────────────────────────────────────┘
```

## Setup

### Prerequisites

```sh
conda create -n drsql python=3.8.5
conda activate drsql
conda install pytorch==1.11.0 torchvision==0.12.0 torchaudio==0.11.0 cudatoolkit=11.3 -c pytorch
pip install -r requirements.txt
pip install six
pip install https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-2.2.0/en_core_web_sm-2.2.0.tar.gz
python nltk_downloader.py
```

```sh
mkdir -p eval_results models tensorboard_log third_party predictions
cd third_party
git clone https://github.com/ElementAI/spider.git
git clone https://github.com/ElementAI/test-suite-sql-eval.git
mv test-suite-sql-eval test_suite
cd ..
```

### Data

Download [data](https://drive.google.com/file/d/19tsgBGAxpagULSl9r85IFKIZb4kyBGGu/view?usp=sharing) and [database](https://drive.google.com/file/d/1s4ItreFlTa8rUdzwVRmUR2Q9AHnxbNjo/view?usp=share_link) and unzip at the repo root:

```sh
unzip data.zip
unzip database.zip
```

## Training

All training follows a 4-step pipeline. Each step must complete before the next.

### DRSQL-Large + NatSQL (recommended)

```sh
# Step 1: Preprocess Spider dataset
sh scripts/train/text2natsql_ratsql/preprocess.sh

# Step 2: Train RAT-SQL schema item classifier
sh scripts/train/text2natsql_ratsql/train_ratsql_schema_item_classifier.sh

# Step 3: Generate ranked dataset for T5 (includes alignment scores)
sh scripts/train/text2natsql_ratsql/generate_text2natsql_dataset.sh

# Step 4: Fine-tune T5-large
sh scripts/train/text2natsql_ratsql/train_text2natsql_t5_large.sh
```

### DRSQL-Large (plain SQL)

```sh
sh scripts/train/text2sql_ratsql/preprocess.sh
sh scripts/train/text2sql_ratsql/train_ratsql_schema_item_classifier.sh
sh scripts/train/text2sql_ratsql/generate_text2sql_dataset.sh
sh scripts/train/text2sql_ratsql/train_text2sql_t5_large.sh
```

### Training Details

- Stage 1: batch_size=2, gradient_accumulation=8 (effective=16), FP16, gradient checkpointing
- Differential LR: 3e-6 for RoBERTa, 3e-5 for RAT layers + classifier heads
- Stage 2: batch_size=16, gradient_accumulation=2 (effective=32), Adafactor, lr=5e-5
- Fits on a single 8GB GPU (stages train independently)

## Inference

```sh
# DRSQL + NatSQL: args are <large|3b> <dataset_name>
sh scripts/inference/infer_text2natsql_ratsql.sh large spider

# DRSQL (plain SQL)
sh scripts/inference/infer_text2sql_ratsql.sh large spider
```

Dataset names: `spider`, `spider-realistic`, `spider-syn`, `spider-dk`

Predictions are saved to `predictions/<dataset>/<model>/pred.sql`.

## Original RESDSQL

All original RESDSQL scripts remain fully functional and backward compatible:

```sh
# RESDSQL inference
sh scripts/inference/infer_text2natsql.sh 3b spider
sh scripts/inference/infer_text2sql.sh 3b spider

# RESDSQL training
sh scripts/train/text2natsql/preprocess.sh
sh scripts/train/text2natsql/train_text2natsql_schema_item_classifier.sh
sh scripts/train/text2natsql/generate_text2natsql_dataset.sh
sh scripts/train/text2natsql/train_text2natsql_t5_3b.sh
```

See the original [RESDSQL paper](https://arxiv.org/abs/2302.05965) and checkpoint links in the sections below for pretrained models.

<details>
<summary>RESDSQL Evaluation Results</summary>

**On Spider:**

| Model | Dev EM | Dev EX | Test EM | Test EX |
|-------|--------|--------|---------|---------|
| RESDSQL-3B+NatSQL | **80.5%** | **84.1%** | **72.0%** | **79.9%** |
| RESDSQL-3B | 78.0% | 81.8% | - | - |
| RESDSQL-Large+NatSQL | 76.7% | 81.9% | - | - |
| RESDSQL-Large | 75.8% | 80.1% | - | - |
| RESDSQL-Base+NatSQL | 74.1% | 80.2% | - | - |
| RESDSQL-Base | 71.7% | 77.9% | - | - |

**On Spider-DK, Spider-Syn, and Spider-Realistic:**

| Model | DK EM | DK EX | Syn EM | Syn EX | Realistic EM | Realistic EX |
|-------|-------|-------|--------|--------|--------------|--------------|
| RESDSQL-3B+NatSQL| 53.3% | 66.0% | 69.1% | 76.9% | 77.4% | 81.9% |

</details>

<details>
<summary>RESDSQL Pretrained Checkpoints</summary>

**Cross-encoder checkpoints:**

| Checkpoint | Google Drive | Baidu Netdisk |
|----------|-----------|--------------|
| text2natsql_schema_item_classifier| [Link](https://drive.google.com/file/d/1UWNj1ZADfKa1G5I4gBYCJeEQO6piMg4G/view?usp=share_link) | [Link](https://pan.baidu.com/s/15eGPMSx7K8oLV4hkjnCzaw) (pwd: 18w8) |
| text2sql_schema_item_classifier | [Link](https://drive.google.com/file/d/1zHAhECq1uGPR9Rt1EDsTai1LbRx0jYIo/view?usp=share_link) | [Link](https://pan.baidu.com/s/1trSi8OBOcPo5NkZb_o-T4g) (pwd: dr62) |

**T5 checkpoints:**

| Checkpoint | Google Drive/OneDrive | Baidu Netdisk |
|-------|-------|-------|
| text2natsql-t5-3b | [OneDrive](https://1drv.ms/u/s!Ak05bBUBFYiktcdziiE79xaeKtO6qg?e=e9424n) | [Link](https://pan.baidu.com/s/1ReHso0QgX5aT-hGySUnlrQ) (pwd: 4r98) |
| text2sql-t5-3b | [Google Drive](https://drive.google.com/file/d/1M-zVeB6TKrvcIzaH8vHBIKeWqPn95i11/view?usp=sharing) | [Link](https://pan.baidu.com/s/1mZxakfes4wRSEwnRW43i5A) (pwd: sc62) |
| text2natsql-t5-large | [Google Drive](https://drive.google.com/file/d/1ZwFsH24_qKC3xwYdedPi6T_8argguWHe/view?usp=sharing) | [Link](https://pan.baidu.com/s/18H8lgnv9gfXmUo_oO_CdOA) (pwd: 7iyq) |
| text2sql-t5-large | [Google Drive](https://drive.google.com/file/d/1-xwtKwfJZSrmJrU-_Xdkx1kPuZao7r7e/view?usp=sharing) | [Link](https://pan.baidu.com/s/1Mwg0OZZ48APEq9jPvQQNtw) (pwd: q58k) |
| text2natsql-t5-base | [Google Drive](https://drive.google.com/file/d/1QyfSfHHrxfIM5X9gKUYNr_0ZRVvb1suV/view?usp=share_link) | [Link](https://pan.baidu.com/s/1XegaZFvXuZ_jf3P-9YPQCQ) (pwd: pyxf) |
| text2sql-t5-base | [Google Drive](https://drive.google.com/file/d/1lqZ81f_fSZtg6BRcRw1-Ol-RJCcKRsmH/view?usp=sharing) | [Link](https://pan.baidu.com/s/1-6H7zStq0WCJHTjDuVspoQ) (pwd: wuek) |

</details>

## Project Structure

```
├── ratsql_schema_item_classifier.py   # DRSQL Stage 1 (RAT-SQL ranker)
├── schema_item_classifier.py          # RESDSQL Stage 1 (flat RoBERTa)
├── text2sql.py                        # Stage 2 (T5 decoder, shared)
├── text2sql_data_generator.py         # Top-k selection + alignment conversion
├── preprocessing.py                   # Raw dataset preprocessing
├── evaluate_text2sql_ckpts.py         # Checkpoint evaluation
├── utils/
│   ├── ratsql_ranker_model.py         # RATSQLSchemaRanker model
│   ├── rat_transformer.py             # RAT-SQL transformer components
│   ├── rat_encoder.py                 # RelationalTransformerUpdate
│   ├── rat_schema_linking.py          # Schema/cell value linking
│   ├── ratsql_preprocess.py           # RESDSQL JSON → RAT-SQL desc bridge
│   ├── classifier_model.py            # Original RESDSQL classifier
│   ├── text2sql_decoding_utils.py     # Decoding + alignment-based slot filling
│   ├── load_dataset.py                # PyTorch Dataset classes
│   └── spider_metric/                 # Evaluation metrics
├── scripts/
│   ├── train/text2natsql_ratsql/      # DRSQL NatSQL training pipeline
│   ├── train/text2sql_ratsql/         # DRSQL plain SQL training pipeline
│   ├── train/text2natsql/             # RESDSQL NatSQL training pipeline
│   ├── train/text2sql/                # RESDSQL plain SQL training pipeline
│   ├── inference/                     # All inference scripts
│   └── evaluate_robustness/           # Robustness evaluation scripts
├── NatSQL/                            # NatSQL framework + conversion
└── third_party/                       # Spider eval scripts
```

## Acknowledgements

This work builds on [RESDSQL](https://arxiv.org/abs/2302.05965) by Haoyang Li et al. (AAAI 2023) and [RAT-SQL](https://arxiv.org/abs/1911.04942) by Bailin Wang et al. (ACL 2020).

```bibtex
@inproceedings{li2022resdsql,
  author = {Haoyang Li and Jing Zhang and Cuiping Li and Hong Chen},
  title = "RESDSQL: Decoupling Schema Linking and Skeleton Parsing for Text-to-SQL",
  booktitle = "AAAI",
  year = "2023"
}

@inproceedings{wang2020ratsql,
  author = {Bailin Wang and Richard Shin and Xiaodong Liu and Oleksandr Polozov and Matthew Richardson},
  title = "RAT-SQL: Relation-Aware Schema Encoding and Linking for Text-to-SQL Parsers",
  booktitle = "ACL",
  year = "2020"
}
```

Additional thanks to [NatSQL](https://github.com/ygan/NatSQL), [Spider](https://yale-lily.github.io/spider), [Spider-DK](https://github.com/ygan/Spider-DK), [Spider-Syn](https://github.com/ygan/Spider-Syn), [Spider-Realistic](https://doi.org/10.5281/zenodo.5205322), and [Dr.Spider](https://github.com/awslabs/diagnostic-robustness-text-to-sql).
