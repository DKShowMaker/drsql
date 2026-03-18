"""
Bridge between RESDSQL's preprocessed JSON format and the desc dict
expected by RelationalTransformerUpdate.compute_relations().

Converts fk/pk/db_schema from RESDSQL's preprocessing.py output into:
  - sc_link: question-column/table schema linking matches
  - cv_link: cell value linking matches
  - foreign_keys: {col_id: col_id} mapping
  - primary_keys: set of col_ids
  - column_to_table: {col_id: table_id}
  - foreign_keys_tables: {table_id: set of table_ids}
"""

from utils.rat_schema_linking import compute_schema_linking, compute_cell_value_linking


def build_rat_desc(data, question_tokens):
    """
    Build the desc dict from a single RESDSQL preprocessed data item.

    Args:
        data: dict from preprocessed JSON with keys:
            db_schema, fk, pk, question
        question_tokens: list of str, tokenized question words

    Returns:
        desc: dict compatible with RelationalTransformerUpdate.compute_relations()
    """
    db_schema = data["db_schema"]

    # Build flat column list and table list
    # column_tokens_list: flat list of tokenized column names (across all tables)
    # column_types_flat: flat list of column types
    # db_contents_flat: flat list of db_contents per column
    # column_to_table: {str(flat_col_id): table_id}
    column_tokens_list = []
    column_types_flat = []
    db_contents_flat = []
    column_to_table = {}
    table_tokens_list = []

    # Maps: (table_name_original, column_name_original) -> flat_col_id
    tc_to_flat_col_id = {}
    table_name_to_id = {}

    flat_col_id = 0
    for table_id, table_info in enumerate(db_schema):
        table_name_orig = table_info["table_name_original"]
        table_name_to_id[table_name_orig] = table_id

        # tokenize table name
        table_tokens_list.append(table_info.get("table_name", table_name_orig).lower().split())

        col_names = table_info["column_names_original"]
        col_types = table_info.get("column_types", ["text"] * len(col_names))
        contents = table_info.get("db_contents", [[] for _ in col_names])

        for col_idx, col_name in enumerate(col_names):
            col_name_display = table_info.get("column_names", col_names)[col_idx] \
                if "column_names" in table_info else col_name
            column_tokens_list.append(col_name_display.lower().split())
            column_types_flat.append(col_types[col_idx] if col_idx < len(col_types) else "text")
            db_contents_flat.append(contents[col_idx] if col_idx < len(contents) else [])
            column_to_table[str(flat_col_id)] = table_id
            tc_to_flat_col_id[(table_name_orig, col_name)] = flat_col_id
            flat_col_id += 1

    # Build foreign_keys: {str(source_flat_col_id): target_flat_col_id}
    # Build foreign_keys_tables: {str(table_id): set of table_ids}
    foreign_keys = {}
    foreign_keys_tables = {}
    for fk in data.get("fk", []):
        src_key = (fk["source_table_name_original"], fk["source_column_name_original"])
        tgt_key = (fk["target_table_name_original"], fk["target_column_name_original"])
        if src_key in tc_to_flat_col_id and tgt_key in tc_to_flat_col_id:
            src_col_id = tc_to_flat_col_id[src_key]
            tgt_col_id = tc_to_flat_col_id[tgt_key]
            foreign_keys[str(src_col_id)] = tgt_col_id
            foreign_keys[str(tgt_col_id)] = src_col_id

            src_table_id = table_name_to_id.get(fk["source_table_name_original"])
            tgt_table_id = table_name_to_id.get(fk["target_table_name_original"])
            if src_table_id is not None and tgt_table_id is not None:
                foreign_keys_tables.setdefault(str(src_table_id), set()).add(tgt_table_id)
                foreign_keys_tables.setdefault(str(tgt_table_id), set()).add(src_table_id)

    # Build primary_keys: set of flat_col_ids
    primary_keys = set()
    for pk in data.get("pk", []):
        pk_key = (pk["table_name_original"], pk["column_name_original"])
        if pk_key in tc_to_flat_col_id:
            primary_keys.add(tc_to_flat_col_id[pk_key])

    # Compute schema linking
    q_tokens_lower = [t.lower() for t in question_tokens]
    sc_link = compute_schema_linking(q_tokens_lower, column_tokens_list, table_tokens_list)

    # Compute cell value linking
    cv_link = compute_cell_value_linking(q_tokens_lower, column_types_flat, db_contents_flat)

    desc = {
        "sc_link": sc_link,
        "cv_link": cv_link,
        "foreign_keys": foreign_keys,
        "foreign_keys_tables": foreign_keys_tables,
        "primary_keys": primary_keys,
        "column_to_table": column_to_table,
    }

    return desc, len(column_tokens_list), len(table_tokens_list)
